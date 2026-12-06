/* esp32/fuzzy_plant.h - Zero-order Sugeno Fuzzy Inference System
 * Inputs:
 *   1. voc_norm     [0.0 .. 1.0] : Indice différentiel / intensité de COV
 *   2. delta_t_c    [-2.0 .. 5.0]: T_leaf - T_ambient (°C) (Fermeture stomatique)
 *   3. vision_score [0.0 .. 1.0] : Confiance détection jaunissement ESP32-CAM
 * Output:
 *   anomaly_pct     [0.0 .. 100.0%]: Probabilité de stress viral pré-symptomatique
 */

#ifndef FUZZY_PLANT_H
#define FUZZY_PLANT_H

#include <math.h>

typedef enum {
    PLANT_HEALTHY = 0,
    PLANT_PRE_SYMPTOMATIC_STRESS,
    PLANT_CONFIRMED_DISEASE
} PlantHealthState;

typedef struct {
    float anomaly_pct;          /* [0.0 - 100.0] % */
    PlantHealthState state;
    float da_stim_hz;           /* Dopamine stimulation [0.0 - 150.0 Hz] */
} FuzzyPlantResult;

/* Fonctions d'appartenance triangulaires/trapézoïdales */
static inline float trimf(float x, float a, float b, float c) {
    if (x <= a || x >= c) return 0.0f;
    if (x <= b) return (b > a) ? (x - a) / (b - a) : 1.0f;
    return (c > b) ? (c - x) / (c - b) : 1.0f;
}

static inline float trapmf_left(float x, float a, float b) {
    if (x <= a) return 1.0f;
    if (x >= b) return 0.0f;
    return (b - x) / (b - a);
}

static inline float trapmf_right(float x, float a, float b) {
    if (x <= a) return 0.0f;
    if (x >= b) return 1.0f;
    return (x - a) / (b - a);
}

static inline FuzzyPlantResult fuzzy_evaluate_plant(float voc_norm, float delta_t_c, float vision_score) {
    FuzzyPlantResult res;

    /* 1. Fuzzification VOC [0.0 .. 1.0] */
    float voc_L = trapmf_left(voc_norm, 0.15f, 0.35f);
    float voc_M = trimf(voc_norm, 0.25f, 0.50f, 0.75f);
    float voc_H = trapmf_right(voc_norm, 0.65f, 0.85f);

    /* 2. Fuzzification Delta-T [ -2.0°C .. +5.0°C ] */
    /* Normalement stomates ouverts : T_leaf <= T_amb (Delta-T <= 0).
       Stomates fermés (stress/virus) : Delta-T monte de +1°C à +3.5°C */
    float dt_L = trapmf_left(delta_t_c, 0.0f, 0.8f);           /* Frais / Transpiration active */
    float dt_M = trimf(delta_t_c, 0.5f, 1.8f, 3.0f);          /* Réchauffement début de stress */
    float dt_H = trapmf_right(delta_t_c, 2.5f, 4.0f);          /* Fermeture stomatique sévère */

    /* 3. Fuzzification Vision [0.0 .. 1.0] */
    float vis_L = trapmf_left(vision_score, 0.20f, 0.40f);     /* Feuille verte saine */
    float vis_M = trimf(vision_score, 0.30f, 0.55f, 0.75f);    /* Taches / Jaunissement diffus */
    float vis_H = trapmf_right(vision_score, 0.65f, 0.85f);    /* Nécrose / Mosaïque marquée */

    /* Singletons de sortie Sugeno (Crisp values %) */
    const float C_HEALTHY = 5.0f;
    const float C_SUSPECT = 35.0f;
    const float C_PRE_SYM = 65.0f;    /* Signature clé : COV + Delta-T élevés sans symptômes visuels */
    const float C_DISEASE = 95.0f;

    /* Inférence : 27 Règles de Sugeno (ET = produit ou min, produit favorise la progressivité) */
    float num = 0.0f;
    float den = 0.0f;

    float v_arr[3]   = {voc_L, voc_M, voc_H};
    float dt_arr[3]  = {dt_L, dt_M, dt_H};
    float vis_arr[3] = {vis_L, vis_M, vis_H};

    /* Table de décision [VOC][DT][VIS] */
    const float rule_cons[3][3][3] = {
        /* VOC Low */
        {
            {C_HEALTHY, C_SUSPECT, C_DISEASE},  /* DT Low  : Vis L/M/H */
            {C_SUSPECT, C_SUSPECT, C_DISEASE},  /* DT Med  : Vis L/M/H */
            {C_SUSPECT, C_PRE_SYM, C_DISEASE}   /* DT High : Vis L/M/H */
        },
        /* VOC Med */
        {
            {C_SUSPECT, C_SUSPECT, C_DISEASE},
            {C_PRE_SYM, C_PRE_SYM, C_DISEASE},
            {C_PRE_SYM, C_PRE_SYM, C_DISEASE}
        },
        /* VOC High */
        {
            {C_SUSPECT, C_PRE_SYM, C_DISEASE},
            {C_PRE_SYM, C_DISEASE, C_DISEASE},
            {C_PRE_SYM, C_DISEASE, C_DISEASE}
        }
    };

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                float w = v_arr[i] * dt_arr[j] * vis_arr[k];
                num += w * rule_cons[i][j][k];
                den += w;
            }
        }
    }

    float anomaly = (den > 1e-5f) ? (num / den) : 0.0f;
    if (anomaly < 0.0f)   anomaly = 0.0f;
    if (anomaly > 100.0f) anomaly = 100.0f;

    res.anomaly_pct = anomaly;

    /* Classification d'état */
    if (anomaly < 25.0f) {
        res.state = PLANT_HEALTHY;
    } else if (anomaly < 70.0f) {
        res.state = PLANT_PRE_SYMPTOMATIC_STRESS;
    } else {
        res.state = PLANT_CONFIRMED_DISEASE;
    }

    /* Dopamine stimulation : 0 à 150 Hz injecté dans le cerveau LIF */
    res.da_stim_hz = anomaly * 1.5f;

    return res;
}

#endif /* FUZZY_PLANT_H */