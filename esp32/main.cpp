#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include "esp_timer.h"
#include "fly_brain_lif.h"
#include "fuzzy_plant.h"

/* =========================================================================
   1. PINOUT PCB STRICTEMENT VERROUILLÉ
   ========================================================================= */
#define PIN_VBAT_ADC     1      /* Diviseur 100k / 18k -> échelle x6.555 */
#define PIN_CURR_ADC     2      /* Shunt ESC */
#define PIN_MOT1_FR      4      /* Avant-Droit (CCW) */
#define PIN_MOT2_RR      5      /* Arrière-Droit (CW) */
#define PIN_MOT3_RL      6      /* Arrière-Gauche (CCW) */
#define PIN_MOT4_FL      7      /* Avant-Gauche (CW) */
#define PIN_I2C_SDA      8      /* Bus I2C partagé */
#define PIN_I2C_SCL      9
#define PIN_LED_STATUS   15     /* LED d'état */
#define PIN_CAM_TX       17     /* UART2 vers ESP32-CAM */
#define PIN_CAM_RX       18

/* =========================================================================
   2. CONFIGURATION RESEAU & TELEMETRIE UDP
   ========================================================================= */
const char *WIFI_SSID = "FlyLab_Ground";
const char *WIFI_PASS = "drosophila2026";
IPAddress PC_IP(192, 168, 4, 2);
const uint16_t UDP_PORT = 9000;
WiFiUDP udp;

/* Paquet binaire compact envoyé à Python/server.py à 50 Hz (60 octets) */
#pragma pack(push, 1)
typedef struct {
    uint32_t timestamp_ms;
    float roll, pitch, yaw;
    float m1, m2, m3, m4;       /* Valeurs moteurs [1000..2000] */
    float dn_left_hz, dn_right_hz;
    float voc_left, voc_right;
    float delta_temp_c;
    float vision_score;
    float anomaly_pct;
    float vbat_v;
    uint8_t armed;
    uint8_t plant_state;
} TelemetryPacket;
#pragma pack(pop)

/* =========================================================================
   3. STRUCTURES DE PARTAGE INTER-COEURS (THREAD-SAFE SANS BLOCAGE)
   ========================================================================= */
typedef struct {
    float roll_setpoint;
    float pitch_setpoint;
    float yaw_rate_bias;        /* Biais généré par les neurones descendants DN */
    float throttle_base;
    bool armed;
} DroneCommand;

static portMUX_TYPE command_mux = portMUX_INITIALIZER_UNLOCKED;
static volatile DroneCommand shared_cmd = {0.0f, 0.0f, 0.0f, 1000.0f, false};

/* État mémoire SNN statique (obligatoire en BSS car ~106 KB, trop gros pour la pile) */
static FlyBrainState brain_state;

/* =========================================================================
   4. CORE 1 : CONTROLEUR RAPIDE VOL 500 HZ (2000 µs)
   ========================================================================= */
/* Registres MPU-6050 */
#define MPU_ADDR 0x68

static float roll_est = 0.0f, pitch_est = 0.0f;
static float gyro_x = 0.0f, gyro_y = 0.0f, gyro_z = 0.0f;

/* Coefficients PID */
typedef struct {
    float kp, ki, kd;
    float integ, prev_err;
} PIDController;

static PIDController pid_roll  = {1.35f, 0.04f, 0.18f, 0.0f, 0.0f};
static PIDController pid_pitch = {1.35f, 0.04f, 0.18f, 0.0f, 0.0f};
static PIDController pid_yaw   = {2.80f, 0.08f, 0.00f, 0.0f, 0.0f};

static float update_pid(PIDController *p, float target, float current, float dt) {
    float err = target - current;
    p->integ += err * dt;
    if (p->integ > 200.0f) p->integ = 200.0f;
    if (p->integ < -200.0f) p->integ = -200.0f;
    float deriv = (err - p->prev_err) / dt;
    p->prev_err = err;
    return (p->kp * err) + (p->ki * p->integ) + (p->kd * deriv);
}

/* Configuration PWM ESC via LEDC (500 Hz, 14 bits -> 1 ms = 8192, 2 ms = 16383) */
#define PWM_FREQ 500
#define PWM_RES  14
void init_motors() {
    ledcAttach(PIN_MOT1_FR, PWM_FREQ, PWM_RES);
    ledcAttach(PIN_MOT2_RR, PWM_FREQ, PWM_RES);
    ledcAttach(PIN_MOT3_RL, PWM_FREQ, PWM_RES);
    ledcAttach(PIN_MOT4_FL, PWM_FREQ, PWM_RES);
}

void write_motor_us(uint8_t pin, float us) {
    if (us < 1000.0f) us = 1000.0f;
    if (us > 2000.0f) us = 2000.0f;
    uint32_t duty = (uint32_t)((us / 2000.0f) * 16383.0f);
    ledcWrite(pin, duty);
}

void read_mpu6050_raw(float *gx, float *gy, float *gz, float *ax, float *ay, float *az) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x3B);
    Wire.endTransmission(false);
    Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)14, (uint8_t)true);

    if (Wire.available() >= 14) {
        int16_t ra_x = (Wire.read() << 8) | Wire.read();
        int16_t ra_y = (Wire.read() << 8) | Wire.read();
        int16_t ra_z = (Wire.read() << 8) | Wire.read();
        Wire.read(); Wire.read(); // Skip temp
        int16_t rg_x = (Wire.read() << 8) | Wire.read();
        int16_t rg_y = (Wire.read() << 8) | Wire.read();
        int16_t rg_z = (Wire.read() << 8) | Wire.read();

        *ax = (float)ra_x / 16384.0f;
        *ay = (float)ra_y / 16384.0f;
        *az = (float)ra_z / 16384.0f;
        *gx = (float)rg_x / 65.5f;   /* Sensibilité +/- 500 deg/s */
        *gy = (float)rg_y / 65.5f;
        *gz = (float)rg_z / 65.5f;
    }
}

/* Tâche Core 1 : 500 Hz déterministe */
void core1_flight_task(void *pvParameters) {
    const TickType_t period_ticks = pdMS_TO_TICKS(2); // 2 ms = 500 Hz
    TickType_t last_wake = xTaskGetTickCount();
    const float dt = 0.002f;

    while (1) {
        float ax, ay, az, gx, gy, gz;
        read_mpu6050_raw(&gx, &gy, &gz, &ax, &ay, &az);

        /* Filtre Complémentaire */
        float acc_roll  = atan2f(ay, az) * 57.2957795f;
        float acc_pitch = atan2f(-ax, sqrtf(ay * ay + az * az)) * 57.2957795f;
        roll_est  = 0.98f * (roll_est + gx * dt) + 0.02f * acc_roll;
        pitch_est = 0.98f * (pitch_est + gy * dt) + 0.02f * acc_pitch;
        gyro_z = gz;

        /* Lecture thread-safe des consignes */
        portENTER_CRITICAL(&command_mux);
        DroneCommand cmd = shared_cmd;
        portEXIT_CRITICAL(&command_mux);

        /* Sécurité Failsafe : basculement excessif */
        if (fabsf(roll_est) > 55.0f || fabsf(pitch_est) > 55.0f) {
            cmd.armed = false;
        }

        if (!cmd.armed || cmd.throttle_base < 1050.0f) {
            write_motor_us(PIN_MOT1_FR, 1000.0f);
            write_motor_us(PIN_MOT2_RR, 1000.0f);
            write_motor_us(PIN_MOT3_RL, 1000.0f);
            write_motor_us(PIN_MOT4_FL, 1000.0f);
            pid_roll.integ = pid_pitch.integ = pid_yaw.integ = 0.0f;
        } else {
            float out_roll  = update_pid(&pid_roll,  cmd.roll_setpoint,  roll_est, dt);
            float out_pitch = update_pid(&pid_pitch, cmd.pitch_setpoint, pitch_est, dt);
            float out_yaw   = update_pid(&pid_yaw,   cmd.yaw_rate_bias,  gyro_z,   dt);

            /* Mixage Quadricoptère standard en X */
            float m1 = cmd.throttle_base - out_pitch - out_roll + out_yaw;
            float m2 = cmd.throttle_base + out_pitch - out_roll - out_yaw;
            float m3 = cmd.throttle_base + out_pitch + out_roll + out_yaw;
            float m4 = cmd.throttle_base - out_pitch + out_roll - out_yaw;

            write_motor_us(PIN_MOT1_FR, m1);
            write_motor_us(PIN_MOT2_RR, m2);
            write_motor_us(PIN_MOT3_RL, m3);
            write_motor_us(PIN_MOT4_FL, m4);
        }

        vTaskDelayUntil(&last_wake, period_ticks);
    }
}

/* =========================================================================
   5. CORE 0 : CAPTEURS AGRO, FUZZY FIS, SNN LIF & TELEMETRIE (50 HZ)
   ========================================================================= */
void core0_neuromorphic_task(void *pvParameters) {
    fly_brain_init(&brain_state);
    TelemetryPacket telem = {0};

    float voc_l = 250.0f, voc_r = 250.0f;
    float delta_temp = 0.0f;
    float vision_score = 0.0f;
    float dn_left_hz = 0.0f, dn_right_hz = 0.0f;

    TickType_t last_wake = xTaskGetTickCount();
    const TickType_t period_50hz = pdMS_TO_TICKS(20); // 20 ms = 50 Hz

    while (1) {
        /* A. Lecture Télémétrie Batterie */
        int raw_vbat = analogRead(PIN_VBAT_ADC);
        float vbat = (raw_vbat / 4095.0f) * 3.3f * 6.5555f;

        /* B. Lecture Mock/I2C Capteurs Agro (BME688 / MLX90614) */
        // Remplacer par bme_left.readGas() et mlx.readObjectTempC()
        float voc_diff = (voc_r - voc_l) / 500.0f; // [-1.0 .. 1.0]
        float stim_l = 100.0f + ((voc_diff < 0) ? -voc_diff * 150.0f : 0.0f);
        float stim_r = 100.0f + ((voc_diff > 0) ?  voc_diff * 150.0f : 0.0f);

        /* C. Inférence Floue Sugeno */
        float voc_norm = (voc_l + voc_r) / 1000.0f;
        FuzzyPlantResult f_res = fuzzy_evaluate_plant(voc_norm, delta_temp, vision_score);

        /* D. 100 Pas du SNN LIF (100 * 0.2ms = 20.0 ms réels) */
        for (int step = 0; step < 100; step++) {
            fly_brain_step(&brain_state, stim_l, stim_r, f_res.da_stim_hz);
        }
        fly_brain_read_dn_rates(&brain_state, &dn_left_hz, &dn_right_hz);

        /* E. Conversion Asymétrie DN -> Biais de Lacet (Yaw Steering) */
        float dn_diff = (dn_right_hz - dn_left_hz); // Asymétrie motrice de la drosophile
        float yaw_bias = constrain(dn_diff * 0.45f, -30.0f, 30.0f); // deg/s

        /* F. Mise à jour de la consigne vers Core 1 */
        portENTER_CRITICAL(&command_mux);
        shared_cmd.yaw_rate_bias = yaw_bias;
        portEXIT_CRITICAL(&command_mux);

        /* G. Émission du paquet UDP vers le PC */
        telem.timestamp_ms = millis();
        telem.roll = roll_est;
        telem.pitch = pitch_est;
        telem.yaw = gyro_z;
        telem.dn_left_hz = dn_left_hz;
        telem.dn_right_hz = dn_right_hz;
        telem.voc_left = voc_l;
        telem.voc_right = voc_r;
        telem.delta_temp_c = delta_temp;
        telem.vision_score = vision_score;
        telem.anomaly_pct = f_res.anomaly_pct;
        telem.plant_state = (uint8_t)f_res.state;
        telem.vbat_v = vbat;
        telem.armed = shared_cmd.armed;

        udp.beginPacket(PC_IP, UDP_PORT);
        udp.write((const uint8_t *)&telem, sizeof(TelemetryPacket));
        udp.endPacket();

        /* H. Réception éventuelle de commandes UDP du PC (Arm/Disarm) */
        int packet_size = udp.parsePacket();
        if (packet_size >= 4) {
            uint8_t buf[4];
            udp.read(buf, 4);
            if (buf[0] == 'A') { // Arm
                portENTER_CRITICAL(&command_mux);
                shared_cmd.armed = true;
                shared_cmd.throttle_base = 1350.0f; // Stationnaire initial
                portEXIT_CRITICAL(&command_mux);
            } else if (buf[0] == 'D') { // Disarm
                portENTER_CRITICAL(&command_mux);
                shared_cmd.armed = false;
                shared_cmd.throttle_base = 1000.0f;
                portEXIT_CRITICAL(&command_mux);
            }
        }

        vTaskDelayUntil(&last_wake, period_50hz);
    }
}

/* =========================================================================
   6. SETUP & ENREGISTREMENT DES TACHES FREERTOS
   ========================================================================= */
void setup() {
    Serial.begin(115200);
    Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL, 400000); // I2C Fast Mode 400 kHz

    /* Initialisation MPU6050 */
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x6B); // Power Management 1
    Wire.write(0x00); // Réveil MPU
    Wire.endTransmission(true);

    init_motors();
    pinMode(PIN_LED_STATUS, OUTPUT);
    digitalWrite(PIN_LED_STATUS, HIGH);

    /* Point d'Accès Wi-Fi ou Station */
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);

    /* Lancement de la tâche critique de vol sur Core 1 (Priorité 24 - MAX) */
    xTaskCreatePinnedToCore(
        core1_flight_task,
        "FlightLoop",
        4096,
        NULL,
        24,
        NULL,
        1
    );

    /* Lancement de la tâche neuromorphique sur Core 0 (Priorité 5) */
    xTaskCreatePinnedToCore(
        core0_neuromorphic_task,
        "BrainFuzzyLoop",
        8192,
        NULL,
        5,
        NULL,
        0
    );
}

void loop() {
    /* La boucle loop d'Arduino reste libre */
    vTaskDelay(pdMS_TO_TICKS(1000));
}