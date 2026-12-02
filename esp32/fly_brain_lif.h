/* Minimal Shiu et al. (2024) LIF Brain Stepper for ESP32-S3 */
#ifndef FLY_BRAIN_LIF_H
#define FLY_BRAIN_LIF_H

#include <stdint.h>
#include "fly_brain_data.h"

#define FLY_DT_MS          0.2f
#define FLY_DELAY_SLOTS    10   /* ceil(1.8ms / 0.2ms) + 1 */

typedef struct {
    float v[FLY_N_NEURONS];
    float g[FLY_N_NEURONS];
    float refrac_ms[FLY_N_NEURONS];
    float rate_ewma[FLY_N_NEURONS];
    float ring[FLY_DELAY_SLOTS][FLY_N_NEURONS];
    int   ring_pos;
    float sim_time_ms;
} FlyBrainState;

void fly_brain_init(FlyBrainState *st);
void fly_brain_step(FlyBrainState *st, float stim_left_hz, float stim_right_hz, float stim_da_hz);
void fly_brain_read_dn_rates(const FlyBrainState *st, float *left_hz, float *right_hz);

#endif /* FLY_BRAIN_LIF_H */
