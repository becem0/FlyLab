/* Minimal Shiu et al. (2024) LIF Brain Stepper for ESP32-S3 */
#include "fly_brain_lif.h"
#include <math.h>
#include <stdlib.h>

#define V_REST   (-52.0f)
#define V_RESET  (-52.0f)
#define V_TH     (-45.0f)
#define T_RFC_MS (2.2f)
#define W_SYN    (0.275f)
#define KICK     (9.18f)
#define DELAY_K  (9)

static uint32_t rng_state = 2463534242u;
static inline float rand_uniform(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return (float)x / 4294967296.0f;
}

void fly_brain_init(FlyBrainState *st) {
    for (int i = 0; i < FLY_N_NEURONS; i++) {
        st->v[i] = V_REST;
        st->g[i] = 0.0f;
        st->refrac_ms[i] = -100.0f;
        st->rate_ewma[i] = 0.0f;
        for (int s = 0; s < FLY_DELAY_SLOTS; s++) st->ring[s][i] = 0.0f;
    }
    st->ring_pos = 0;
    st->sim_time_ms = 0.0f;
}

static void apply_poisson(FlyBrainState *st, const uint16_t *idx, int n, float rate_hz) {
    if (rate_hz <= 0.0f) return;
    float p = rate_hz * FLY_DT_MS * 0.001f;
    if (p > 0.5f) p = 0.5f;
    for (int k = 0; k < n; k++) {
        if (rand_uniform() < p) st->g[idx[k]] += KICK;
    }
}

void fly_brain_step(FlyBrainState *st, float stim_left_hz, float stim_right_hz, float stim_da_hz) {
    const float decay_g = expf(-FLY_DT_MS / 5.0f);
    const float decay_v = expf(-FLY_DT_MS / 20.0f);
    const float decay_r = expf(-FLY_DT_MS / 100.0f);
    const float scale   = W_SYN * FLY_WEIGHT_SCALE;
    const int cur = st->ring_pos;
    const int nxt = (cur + DELAY_K) % FLY_DELAY_SLOTS;

    for (int i = 0; i < FLY_N_NEURONS; i++) {
        st->g[i] += st->ring[cur][i];
        st->ring[cur][i] = 0.0f;
    }

    apply_poisson(st, FLY_VIS_LEFT_IDX,  FLY_N_VIS_LEFT,  stim_left_hz);
    apply_poisson(st, FLY_VIS_RIGHT_IDX, FLY_N_VIS_RIGHT, stim_right_hz);
    apply_poisson(st, FLY_DOPAMINE_IDX,  FLY_N_DOPAMINE,  stim_da_hz);

    const float t = st->sim_time_ms;
    for (int i = 0; i < FLY_N_NEURONS; i++) {
        st->rate_ewma[i] *= decay_r;
        float gi = st->g[i] * decay_g;
        float vi = st->v[i];
        if (t >= st->refrac_ms[i]) {
            vi = V_REST + (vi - V_REST) * decay_v + gi * (1.0f - decay_v);
        }
        if (vi >= V_TH) {
            st->v[i] = V_RESET;
            st->g[i] = 0.0f;
            st->refrac_ms[i] = t + T_RFC_MS;
            st->rate_ewma[i] += 1.0f;
            uint32_t s = FLY_INDPTR[i], e = FLY_INDPTR[i + 1];
            for (uint32_t k = s; k < e; k++) {
                st->ring[nxt][FLY_INDICES[k]] += (float)FLY_WEIGHTS_Q8[k] * scale;
            }
        } else {
            st->v[i] = vi;
            st->g[i] = gi;
        }
    }
    st->ring_pos = (cur + 1) % FLY_DELAY_SLOTS;
    st->sim_time_ms = t + FLY_DT_MS;
}

void fly_brain_read_dn_rates(const FlyBrainState *st, float *left_hz, float *right_hz) {
    const float to_hz = 1000.0f / 100.0f;
    float sum_l = 0.0f, sum_r = 0.0f;
    for (int i = 0; i < FLY_N_DN_LEFT;  i++) sum_l += st->rate_ewma[FLY_DN_LEFT_IDX[i]];
    for (int i = 0; i < FLY_N_DN_RIGHT; i++) sum_r += st->rate_ewma[FLY_DN_RIGHT_IDX[i]];
    *left_hz  = (sum_l / (float)FLY_N_DN_LEFT)  * to_hz;
    *right_hz = (sum_r / (float)FLY_N_DN_RIGHT) * to_hz;
}
