# -*- coding: utf-8 -*-
"""
scripts/quad_drone_vision_rl.py -- Neural-Network-Controlled Drone with Dopamine RL

Architecture (Brain controls the drone, NOT hardcoded Python steering):
  1. Sensor (FPV Camera + Gas Plume):
     Detects Red & Green cubes in the camera FOV and senses 3D fruit gas plumes.
  2. Spiking Brain (1,934-neuron ESP32-S3 Connectome, esp32/fly_brain_esp32.npz):
     Visual + sensory inputs stimulate Left/Right visual_projection neurons.
     Spikes propagate through central hub interneurons to Left/Right Descending
     Neurons (DN_L, DN_R).
  3. Dopamine Reinforcement Learning:
     - Starts curious toward both Red and Green cubes.
     - Catching a GREEN cube -> +30% Dopamine burst (180 Hz on 150 DA neurons)
       -> strengthens sensory-motor weights to CHASE green.
     - Catching a RED cube -> -30% Dopamine penalty
       -> weakens/reverses weights so the neural network learns to EVADE red!
  4. Inner-Loop Stabilizer (QuadStabilizer):
     Only keeps the quadrotor upright and holds altitude; yaw & forward thrust
     come from the brain's Descending Neurons (DN_L, DN_R).

Controls:
  R     Reset drone position to origin
  Q     Quit simulation

Usage:
  cd flylab-main
  uv run python scripts/quad_drone_vision_rl.py
"""

from __future__ import annotations

import os
import time
import cv2
import numpy as np
import mujoco
import mujoco.viewer

# ==============================================================================
#  CONFIGURATION
# ==============================================================================

ROOT             = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
XML_PATH         = os.path.join(ROOT, "data", "drone", "quad.xml")
NPZ_PATH         = os.path.join(ROOT, "esp32", "fly_brain_esp32.npz")

CAM_WIDTH        = 320
CAM_HEIGHT       = 240
VISION_INTERVAL  = 3         # Run camera + brain tick every N physics steps

N_CUBES          = 8         # 4 Red + 4 Green cubes
CUBE_HALF        = 0.18      # Smaller fruit-scale cubes (meters)
ARENA_XY         = 13.0      # Arena half-width (meters)
ALT_MIN          = 1.8
ALT_MAX          = 4.2
CRUISE_ALT       = 2.8

# Gas / Odor Plume Settings
PUFFS_PER_CUBE   = 12
WIND_VEC         = np.array([0.35, 0.15, 0.85], dtype=np.float64)
PLUME_SIGMA      = 3.2

# Visual Detection & Capture
CENTER_TOL_X     = 0.38
CENTER_TOL_Y     = 0.42
CATCH_AREA_PX    = 2200

# Inner-Loop Flight Stabilizer Gains (world-frame 6-DOF)
MAX_TILT_ACC     = 9.0       # Higher tilt allowed for fast sprints
KP_ATT           = 20.0
KD_ATT           = 4.4
KP_ALT           = 10.0
KD_ALT           = 6.0

# Brain & Dopamine RL Settings
BRAIN_DT_MS      = 0.2
BRAIN_STEPS_TICK = 4         # LIF steps per vision tick
KICK_MV          = 68.75     # Direct voltage kick matching brain.py / fly_brain_lif.c
W_SYN            = 0.275
DOPAMINE_CATCH   = 30.0
DOPAMINE_PENALTY = 30.0
DOPAMINE_DECAY   = 0.9985
DOPAMINE_MAX     = 100.0
DOPAMINE_STIM_HZ = 180.0
DOPAMINE_BURST_S = 0.6
RL_LR            = 0.85      # Dopamine-modulated learning rate

# ONLY Red and Green Cubes (RGBA)
COLOR_RED   = np.array([1.00, 0.12, 0.12, 0.95], dtype=np.float64)
COLOR_GREEN = np.array([0.10, 0.95, 0.18, 0.95], dtype=np.float64)
CUBE_COLORS = [COLOR_RED, COLOR_GREEN] * (N_CUBES // 2)


# ==============================================================================
#  CUBE FIELD (ENVIRONMENT ONLY -- POSITION UNKNOWN TO DRONE BRAIN)
# ==============================================================================

class CubeField:
    """Manages Red and Green target cubes. World positions are hidden from the brain."""

    def __init__(self, n: int, rng: np.random.Generator) -> None:
        self.n      = n
        self.rng    = rng
        self.pos    = self._random_positions(n)
        self.active = np.ones(n, dtype=bool)
        self.colors = [CUBE_COLORS[i % len(CUBE_COLORS)] for i in range(n)]

    def _random_positions(self, n: int) -> np.ndarray:
        xy = self.rng.uniform(-ARENA_XY, ARENA_XY, (n, 2))
        z  = self.rng.uniform(ALT_MIN, ALT_MAX, (n, 1))
        return np.hstack([xy, z])

    def respawn(self, i: int) -> None:
        self.pos[i]    = self._random_positions(1)[0]
        self.active[i] = True

    def is_red(self, i: int) -> bool:
        return bool(self.colors[i][0] > 0.5)

    def find_front_cube(self, drone_pos: np.ndarray, drone_forward: np.ndarray) -> int | None:
        """Identify which cube is directly in front of camera on visual intercept."""
        best_idx = None
        best_dist = np.inf
        for i in range(self.n):
            if not self.active[i]:
                continue
            delta = self.pos[i] - drone_pos
            dist = float(np.linalg.norm(delta))
            if dist > 2.0:
                continue
            cos_angle = float(np.dot(delta / max(dist, 1e-6), drone_forward))
            if cos_angle > 0.70 and dist < best_dist:
                best_dist = dist
                best_idx = i
        return best_idx

    def append_to_scene(self, scene: mujoco.MjvScene) -> None:
        box_size = np.full(3, CUBE_HALF, dtype=np.float64)
        rot_id   = np.eye(3, dtype=np.float64).flatten()
        for i in range(self.n):
            if not self.active[i] or scene.ngeom >= scene.maxgeom:
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_BOX,
                box_size,
                self.pos[i].astype(np.float64),
                rot_id,
                self.colors[i],
            )
            scene.ngeom += 1


# ==============================================================================
#  FRUIT GAS / ODOR PLUME SYSTEM
# ==============================================================================

class GasPlumeSystem:
    """Visual rising gas puffs (viewer only) + 3D Gaussian odor concentration field."""

    def __init__(self, cubes: CubeField, rng: np.random.Generator) -> None:
        self.cubes = cubes
        self.rng = rng
        self.n_puffs = cubes.n * PUFFS_PER_CUBE
        self.life_max = 2.2
        self.age = rng.uniform(0.0, self.life_max, self.n_puffs)
        self.pos = np.zeros((self.n_puffs, 3), dtype=np.float64)
        self.vel = np.zeros((self.n_puffs, 3), dtype=np.float64)
        for p_idx in range(self.n_puffs):
            self._reset_puff(p_idx, random_height=True)

    def _reset_puff(self, p_idx: int, random_height: bool = False) -> None:
        c_idx = p_idx // PUFFS_PER_CUBE
        base = self.cubes.pos[c_idx]
        jitter = self.rng.normal(0.0, CUBE_HALF * 0.6, 3)
        jitter[2] = abs(jitter[2]) + CUBE_HALF
        if random_height:
            jitter += WIND_VEC * self.age[p_idx]
        self.pos[p_idx] = base + jitter
        self.vel[p_idx] = WIND_VEC + self.rng.normal(0.0, 0.12, 3)

    def step(self, dt: float) -> None:
        self.age += dt
        self.pos += self.vel * dt
        expired = np.where(self.age >= self.life_max)[0]
        for p_idx in expired:
            self.age[p_idx] = 0.0
            self._reset_puff(int(p_idx), random_height=False)

    def sense(self, drone_pos: np.ndarray) -> tuple[float, float]:
        green_conc = 0.0
        red_conc = 0.0
        inv_2s2 = 1.0 / (2.0 * PLUME_SIGMA * PLUME_SIGMA)
        for i in range(self.cubes.n):
            if not self.cubes.active[i]:
                continue
            plume_center = self.cubes.pos[i] + WIND_VEC * 0.6
            d2 = float(np.sum((drone_pos - plume_center) ** 2))
            conc = float(np.exp(-d2 * inv_2s2))
            if self.cubes.is_red(i):
                red_conc += conc
            else:
                green_conc += conc
        return green_conc, red_conc

    def append_to_scene(self, scene: mujoco.MjvScene) -> None:
        rot_id = np.eye(3, dtype=np.float64).flatten()
        for p_idx in range(self.n_puffs):
            if scene.ngeom >= scene.maxgeom:
                break
            c_idx = p_idx // PUFFS_PER_CUBE
            if not self.cubes.active[c_idx]:
                continue
            frac = float(np.clip(self.age[p_idx] / self.life_max, 0.0, 1.0))
            radius = 0.05 + 0.16 * frac
            alpha = 0.42 * (1.0 - frac)
            if alpha <= 0.02:
                continue
            rgba = (
                np.array([1.00, 0.25, 0.15, alpha], dtype=np.float64)
                if self.cubes.is_red(c_idx)
                else np.array([0.25, 1.00, 0.35, alpha], dtype=np.float64)
            )
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([radius, radius, radius], dtype=np.float64),
                self.pos[p_idx],
                rot_id,
                rgba,
            )
            scene.ngeom += 1


# ==============================================================================
#  COMPUTER VISION SENSOR (PIXELS -> SENSORY FEATURES ONLY)
# ==============================================================================

class VisionTarget:
    def __init__(
        self,
        locked: bool,
        is_centered: bool = False,
        err_x: float = 0.0,
        err_y: float = 0.0,
        area: float = 0.0,
        color_name: str = "NONE",
        is_red: bool = False,
    ) -> None:
        self.locked      = locked
        self.is_centered = is_centered
        self.err_x       = err_x
        self.err_y       = err_y
        self.area        = area
        self.color_name  = color_name
        self.is_red      = is_red


class OnboardVisionSystem:
    """Detects Red and Green cubes from FPV pixels and outputs raw sensory features."""

    def __init__(self, width: int = CAM_WIDTH, height: int = CAM_HEIGHT) -> None:
        self.w = width
        self.h = height

    def detect(self, img_rgb: np.ndarray) -> tuple[VisionTarget, np.ndarray]:
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

        mask_r1 = cv2.inRange(hsv, (0, 75, 50), (14, 255, 255))
        mask_r2 = cv2.inRange(hsv, (166, 75, 50), (180, 255, 255))
        mask_red = mask_r1 | mask_r2
        mask_green = cv2.inRange(hsv, (35, 75, 50), (85, 255, 255))
        mask = mask_red | mask_green

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hud_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        box_x1 = int((self.w / 2.0) * (1.0 - CENTER_TOL_X))
        box_x2 = int((self.w / 2.0) * (1.0 + CENTER_TOL_X))
        box_y1 = int((self.h / 2.0) * (1.0 - CENTER_TOL_Y))
        box_y2 = int((self.h / 2.0) * (1.0 + CENTER_TOL_Y))
        cv2.rectangle(hud_bgr, (box_x1, box_y1), (box_x2, box_y2), (80, 80, 80), 1)
        cv2.drawMarker(hud_bgr, (self.w // 2, self.h // 2), (110, 110, 110), cv2.MARKER_CROSS, 14, 1)

        if not contours:
            return VisionTarget(locked=False), hud_bgr

        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        if area < 15.0:
            return VisionTarget(locked=False), hud_bgr

        M = cv2.moments(largest)
        if M["m00"] == 0:
            return VisionTarget(locked=False), hud_bgr

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        x, y, w, h = cv2.boundingRect(largest)

        err_x = (cx - (self.w / 2.0)) / (self.w / 2.0)
        err_y = (cy - (self.h / 2.0)) / (self.h / 2.0)
        is_centered = (abs(err_x) <= CENTER_TOL_X) and (abs(err_y) <= CENTER_TOL_Y)

        roi_red = mask_red[y:y + h, x:x + w]
        is_red = bool(np.sum(roi_red > 0) > (area * 0.4))
        color_name = "RED CUBE" if is_red else "GREEN CUBE"

        reticle_color = (0, 0, 255) if is_red else (0, 255, 0)
        cv2.rectangle(hud_bgr, (x, y), (x + w, y + h), reticle_color, 2)
        cv2.drawMarker(hud_bgr, (cx, cy), reticle_color, cv2.MARKER_CROSS, 16, 2)
        cv2.line(hud_bgr, (self.w // 2, self.h // 2), (cx, cy), reticle_color, 1)

        return VisionTarget(
            locked=True,
            is_centered=is_centered,
            err_x=err_x,
            err_y=err_y,
            area=area,
            color_name=color_name,
            is_red=is_red,
        ), hud_bgr


# ==============================================================================
#  1,934-NEURON SPIKING BRAIN + DOPAMINE RL POLICY (THE DECISION MAKER)
# ==============================================================================

class NeuralDroneBrain:
    """
    Runs the 1,934-neuron pruned Drosophila connectome (esp32/fly_brain_esp32.npz)
    and learns via dopamine-modulated RL to chase GREEN cubes and evade RED cubes.

    - Sensory input -> visual_projection stimulation (modulated by learned weights)
    - Connectome propagates spikes -> Descending Neurons (DN_L, DN_R)
    - DN_L & DN_R firing rates -> drone yaw_rate and forward_acc
    - Catching Green (+DA) strengthens approach; catching Red (-DA) reverses it!
    """

    def __init__(self, npz_path: str) -> None:
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Missing {npz_path}. Run scripts/export_esp32_brain.py first.")
        d = np.load(npz_path, allow_pickle=False)
        self.indptr = d["indptr"].astype(np.int64)
        self.indices = d["indices"].astype(np.int32)
        self.w_q = d["weight_i8"].astype(np.float32) * float(d["w_scale"][0]) * W_SYN
        self.n = int(self.indptr.shape[0] - 1)

        self.vis_left = d["vis_left"].astype(np.int32)
        self.vis_right = d["vis_right"].astype(np.int32)
        self.dn_left = d["dn_left"].astype(np.int32)
        self.dn_right = d["dn_right"].astype(np.int32)
        self.dopamine_idx = d["dopamine"].astype(np.int32)
        self.pos3d = d["pos"].astype(np.float32)
        self.pos3d -= self.pos3d.mean(axis=0, keepdims=True)
        self.region = d["region"].astype(np.int32)
        self.nt = d["nt"].astype(np.int32)
        self.glow = np.zeros(self.n, dtype=np.float32)
        self.frame_spikes = 0

        # Group masks for interactive trackbar lesioning (ON/OFF)
        assigned = np.zeros(self.n, dtype=bool)
        assigned[self.vis_left] = True
        assigned[self.vis_right] = True
        assigned[self.dn_left] = True
        assigned[self.dn_right] = True
        assigned[self.dopamine_idx] = True
        self.central_idx = np.where(~assigned)[0].astype(np.int32)
        self.silenced_mask = np.zeros(self.n, dtype=bool)
        self.brain_enabled = True
        self.da_enabled = True
        self.ema_bias = 0.0
        self.evade_dir = 0.0  # Latched turn direction (+1 or -1) during red evasion

        # LIF State
        self.v = np.full(self.n, -52.0, dtype=np.float32)
        self.g = np.zeros(self.n, dtype=np.float32)
        self.refrac = np.full(self.n, -100.0, dtype=np.float32)
        self.rate_ewma = np.zeros(self.n, dtype=np.float32)
        self.ring = np.zeros((10, self.n), dtype=np.float32)
        self.ring_pos = 0
        self.sim_time_ms = 0.0
        self.rng = np.random.default_rng(42)

        self.decay_g = float(np.exp(-BRAIN_DT_MS / 5.0))
        self.decay_v = float(np.exp(-BRAIN_DT_MS / 20.0))
        self.decay_r = float(np.exp(-BRAIN_DT_MS / 100.0))

        # Dopamine RL state
        self.dopamine = 0.0
        self.green_catches = 0
        self.red_catches = 0
        self.reward_sum = 0.0
        self._burst_until = 0.0

        # Plastic sensory-valence weights (start curious for both colors!)
        # > 0 means approach & steer toward; < 0 means evade & steer away!
        self.w_green = 0.65
        self.w_red = 0.65

        # Eligibility traces for green and red sensory channels
        self.trace_green = 0.0
        self.trace_red = 0.0

        self.last_dn_l = 0.0
        self.last_dn_r = 0.0
        print(f"[Brain-RL] Loaded 1,934-neuron ESP32 connectome ({self.indices.size:,} synapses)")

    def set_lesions(self, brain_on: bool, vis_on: bool, central_on: bool, da_on: bool, dn_on: bool) -> None:
        self.brain_enabled = brain_on
        self.da_enabled = brain_on and da_on
        self.silenced_mask[:] = False
        if not brain_on:
            self.silenced_mask[:] = True
            return
        if not vis_on:
            self.silenced_mask[self.vis_left] = True
            self.silenced_mask[self.vis_right] = True
        if not central_on:
            self.silenced_mask[self.central_idx] = True
        if not da_on:
            self.silenced_mask[self.dopamine_idx] = True
        if not dn_on:
            self.silenced_mask[self.dn_left] = True
            self.silenced_mask[self.dn_right] = True

    def _step_lif(self, stim_l_hz: float, stim_r_hz: float, stim_da_hz: float) -> None:
        self.g += self.ring[self.ring_pos]
        self.ring[self.ring_pos] = 0.0

        for idx, rate in (
            (self.vis_left, stim_l_hz),
            (self.vis_right, stim_r_hz),
            (self.dopamine_idx, stim_da_hz),
        ):
            if rate > 0.0 and idx.size > 0:
                p = min(0.5, rate * BRAIN_DT_MS * 0.001)
                hits = (self.rng.random(idx.size) < p) & (~self.silenced_mask[idx])
                self.v[idx[hits]] += KICK_MV

        self.rate_ewma *= self.decay_r
        self.g *= self.decay_g
        active = (self.sim_time_ms >= self.refrac) & (~self.silenced_mask)
        self.v[active] = -52.0 + (self.v[active] + 52.0) * self.decay_v + self.g[active] * (1.0 - self.decay_v)
        self.v[self.silenced_mask] = -52.0
        self.g[self.silenced_mask] = 0.0
        self.rate_ewma[self.silenced_mask] = 0.0

        spiked = np.where((self.v >= -45.0) & (~self.silenced_mask))[0]
        if spiked.size > 0:
            self.glow[spiked] = 1.0
            self.frame_spikes += int(spiked.size)
            self.v[spiked] = -52.0
            self.g[spiked] = 0.0
            self.refrac[spiked] = self.sim_time_ms + 2.2
            self.rate_ewma[spiked] += (1.0 - self.decay_r)
            nxt = (self.ring_pos + 9) % 10
            for i in spiked:
                s, e = self.indptr[i], self.indptr[i + 1]
                if e > s:
                    np.add.at(self.ring[nxt], self.indices[s:e], self.w_q[s:e])

        self.ring_pos = (self.ring_pos + 1) % 10
        self.sim_time_ms += BRAIN_DT_MS

    def decide(self, target: VisionTarget, sim_time: float) -> tuple[float, float, float, str]:
        """
        Feed visual perception into the 1,934-neuron network and read out
        Descending Neuron (DN_L, DN_R) commands -> (fwd_acc, yaw_rate, alt_delta, mode_str).
        """
        # Decay eligibility traces
        self.trace_green *= 0.985
        self.trace_red *= 0.985

        if not target.locked:
            # No target: gentle tonic search drive in visual inputs
            stim_l_hz = 75.0
            stim_r_hz = 25.0
            valence = 0.0
            alt_delta = 0.0
        else:
            # Select learned synaptic valence for the perceived color
            if target.is_red:
                valence = self.w_red
                self.trace_red = min(1.0, self.trace_red + 0.15)
            else:
                valence = self.w_green
                self.trace_green = min(1.0, self.trace_green + 0.15)

            # Map horizontal error (-1..+1) + learned valence into L/R retina stimulation.
            # Positive valence -> turn TOWARD target; negative valence -> turn AWAY!
            steer = target.err_x * valence
            stim_l_hz = float(np.clip(80.0 - 95.0 * steer, 10.0, 190.0))
            stim_r_hz = float(np.clip(80.0 + 95.0 * steer, 10.0, 190.0))
            alt_delta = -1.2 * target.err_y if valence >= 0.0 else 0.4 * target.err_y

        stim_da_hz = DOPAMINE_STIM_HZ if sim_time < self._burst_until else 0.0
        for _ in range(BRAIN_STEPS_TICK):
            self._step_lif(stim_l_hz, stim_r_hz, stim_da_hz)

        # Read Descending Neuron firing rates (Top-40 active per side, matching fly_brain_lif.c)
        to_hz = 1000.0 / BRAIN_DT_MS
        dn_l = float(np.sort(self.rate_ewma[self.dn_left])[-40:].mean() * to_hz)
        dn_r = float(np.sort(self.rate_ewma[self.dn_right])[-40:].mean() * to_hz)
        self.last_dn_l = dn_l
        self.last_dn_r = dn_r

        # Convert DN firing rates into flight commands
        dn_total = dn_l + dn_r
        raw_bias = ((dn_l - dn_r) / (dn_total + 1e-3)) + 0.10
        self.ema_bias = 0.85 * self.ema_bias + 0.15 * raw_bias

        # If brain / visual / DN neurons are switched OFF via trackbar, drone stops!
        if not self.brain_enabled or dn_total < 2.0:
            return 0.0, 0.0, 0.0, f"BRAIN SILENCED (DN:{dn_total:.1f} Hz)"

        if not target.locked:
            # Clear latched evasion direction once red cube is out of sight
            self.evade_dir = 0.0
            # Gentle scan so the camera easily locks onto small cubes
            yaw_rate = 0.72 + 0.2 * self.ema_bias
            fwd_acc = 0.0
            mode_str = f"BRAIN SEARCH (DN L:{dn_l:.0f} R:{dn_r:.0f} Hz)"
        else:
            dn_drive = float(np.clip(dn_total / 30.0, 0.55, 1.6))

            if valence >= 0.0:
                self.evade_dir = 0.0
                # Aim first when off-center (prevents flying past cube & orbiting); sprint when centered!
                err_eff = 0.0 if abs(target.err_x) < 0.06 else target.err_x
                bias_eff = 0.0 if abs(target.err_x) < 0.18 else 0.6 * self.ema_bias
                yaw_rate = float(np.clip(-3.2 * err_eff + bias_eff, -3.0, 3.0))
                if abs(target.err_x) > 0.38:
                    fwd_acc = 0.0  # Brake & turn toward cube before sprinting
                else:
                    align = float(np.clip(1.0 - 0.50 * abs(target.err_x), 0.45, 1.0))
                    fwd_acc = float(np.clip(7.2 * dn_drive * valence * align, 2.5, 8.2))
                mode_str = f"BRAIN CHASE {target.color_name} (w={valence:+.2f})"
            else:
                # Commit to one smooth turn direction until the red cube leaves FOV (no bang-bang shaking!)
                if self.evade_dir == 0.0:
                    self.evade_dir = 1.0 if target.err_x >= 0.0 else -1.0  # err_x>0 (right) -> +yaw (turn left)
                fwd_acc = 0.0
                yaw_rate = 2.4 * self.evade_dir
                mode_str = f"BRAIN EVADE {target.color_name}! (w={valence:+.2f})"

        return fwd_acc, yaw_rate, alt_delta, mode_str

    def on_catch(self, sim_time: float, cube_idx: int, is_red: bool) -> None:
        if is_red:
            self.red_catches += 1
            self.reward_sum -= 1.0
            self.dopamine = max(0.0, self.dopamine - DOPAMINE_PENALTY)
            self._burst_until = 0.0
            # Dopamine-modulated RL penalty: push w_red negative so brain evades red!
            self.w_red = float(np.clip(self.w_red - RL_LR * max(0.35, self.trace_red), -1.2, 1.2))
            print(
                f"\n  >>> [PENALTY] RED CUBE (#{cube_idx}) | DA: {self.dopamine:4.1f}% | "
                f"Learned w_red={self.w_red:+.2f} (w_green={self.w_green:+.2f})",
                flush=True,
            )
        else:
            self.green_catches += 1
            self.reward_sum += 1.0
            self.dopamine = min(DOPAMINE_MAX, self.dopamine + DOPAMINE_CATCH)
            self._burst_until = sim_time + DOPAMINE_BURST_S
            # Dopamine-modulated RL reward: strengthen w_green so brain hunts green!
            self.w_green = float(np.clip(self.w_green + RL_LR * max(0.35, self.trace_green), -1.2, 1.2))
            print(
                f"\n  >>> [REWARD!] GREEN CUBE (#{cube_idx}) | DA: {self.dopamine:4.1f}% | "
                f"Learned w_green={self.w_green:+.2f} (w_red={self.w_red:+.2f})",
                flush=True,
            )

    def step_decay(self) -> None:
        self.dopamine *= DOPAMINE_DECAY


# ==============================================================================
#  3D GLOWING BRAIN VISUALIZER (OPENS & CLOSES WITH SIMULATION)
# ==============================================================================

_REGION_BGR = {
    0: np.array([255, 123,  47], dtype=np.float32),
    1: np.array([255, 208,   0], dtype=np.float32),  # visual_projection (cyan)
    2: np.array([155, 227,  54], dtype=np.float32),
    3: np.array([210,  95, 255], dtype=np.float32),  # descending (magenta)
    4: np.array([ 69, 181, 255], dtype=np.float32),
    5: np.array([ 94,  77, 255], dtype=np.float32),
    6: np.array([252, 132, 192], dtype=np.float32),
    7: np.array([201, 162, 143], dtype=np.float32),  # central (slate blue)
}
_DOPAMINE_BGR = np.array([66, 197, 255], dtype=np.float32)


class Brain3DVisualizer:
    """Renders the drone's live 1,934-neuron brain in 3D with additive glow."""

    def __init__(self, brain: NeuralDroneBrain, w: int = 640, h: int = 480) -> None:
        self.brain = brain
        self.w = w
        self.h = h
        self.win_name = "FlyLab 3D Brain [1,934 Neurons Live]"
        self.base_col = np.array(
            [
                _DOPAMINE_BGR if brain.nt[i] == 3 else _REGION_BGR.get(int(brain.region[i]), _REGION_BGR[7])
                for i in range(brain.n)
            ],
            dtype=np.float32,
        )
        self.cam = {"yaw": 0.35, "pitch": 0.22, "zoom": 1.0, "drag": False, "lx": 0, "ly": 0}
        cv2.namedWindow(self.win_name)
        cv2.setMouseCallback(self.win_name, self._on_mouse)
        # Interactive neuron group ON/OFF trackbars (1 = ON, 0 = OFF / Lesioned)
        for tb in ("BRAIN ALL", "VISUAL", "CENTRAL", "DOPAMINE", "DN OUTPUT"):
            cv2.createTrackbar(tb, self.win_name, 1, 1, lambda _v: None)

    def sync_trackbars(self) -> None:
        self.brain.set_lesions(
            brain_on=bool(cv2.getTrackbarPos("BRAIN ALL", self.win_name)),
            vis_on=bool(cv2.getTrackbarPos("VISUAL", self.win_name)),
            central_on=bool(cv2.getTrackbarPos("CENTRAL", self.win_name)),
            da_on=bool(cv2.getTrackbarPos("DOPAMINE", self.win_name)),
            dn_on=bool(cv2.getTrackbarPos("DN OUTPUT", self.win_name)),
        )

    def _on_mouse(self, event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.cam["drag"] = True
            self.cam["lx"], self.cam["ly"] = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            self.cam["drag"] = False
        elif event == cv2.EVENT_MOUSEMOVE and self.cam["drag"]:
            self.cam["yaw"] += (x - self.cam["lx"]) * 0.008
            self.cam["pitch"] = float(np.clip(self.cam["pitch"] + (y - self.cam["ly"]) * 0.008, -1.45, 1.45))
            self.cam["lx"], self.cam["ly"] = x, y
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.cam["zoom"] = float(np.clip(self.cam["zoom"] * (1.1 if flags > 0 else 0.9), 0.4, 3.0))

    def render(self, mode_str: str) -> None:
        self.sync_trackbars()
        if not self.cam["drag"]:
            self.cam["yaw"] += 0.012
        cy, sy = np.cos(self.cam["yaw"]), np.sin(self.cam["yaw"])
        cp, sp = np.cos(self.cam["pitch"]), np.sin(self.cam["pitch"])

        pts = self.brain.pos3d
        x1 = pts[:, 0] * cy + pts[:, 2] * sy
        z1 = -pts[:, 0] * sy + pts[:, 2] * cy
        y1 = pts[:, 1]
        y2 = y1 * cp - z1 * sp
        z2 = y1 * sp + z1 * cp

        cam_dist = 820.0 / max(0.25, self.cam["zoom"])
        z_cam = z2 + cam_dist
        valid = z_cam > 40.0
        f = 580.0 / np.maximum(z_cam, 40.0)
        u = (self.w * 0.5 + x1 * f).astype(np.int32)
        v = (self.h * 0.46 + y2 * f).astype(np.int32)

        canvas = np.full((self.h, self.w, 3), (10, 5, 3), dtype=np.uint8)
        bloom_src = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        glow = self.brain.glow

        for nid in np.argsort(z_cam)[::-1]:
            if not valid[nid]:
                continue
            x, y = int(u[nid]), int(v[nid])
            if x < 3 or x >= self.w - 3 or y < 3 or y >= self.h - 3:
                continue
            gval = float(glow[nid])
            bc = self.base_col[nid]
            if gval > 0.08:
                c = np.clip(bc * (0.55 + 0.85 * gval) + 255.0 * (gval ** 2) * 0.65, 0, 255).astype(np.uint8)
                ct = (int(c[0]), int(c[1]), int(c[2]))
                rad = 2 if gval < 0.65 else 3
                cv2.circle(canvas, (x, y), rad, ct, -1)
                cv2.circle(bloom_src, (x, y), rad + 2, ct, -1)
            else:
                fade = float(np.clip(1.25 - z_cam[nid] / 1200.0, 0.35, 1.0))
                dim = 0.04 if self.brain.silenced_mask[nid] else 0.26 * fade
                canvas[y, x] = np.maximum(canvas[y, x], np.clip(bc * dim, 0, 255).astype(np.uint8))

        small = cv2.resize(bloom_src, (self.w // 4, self.h // 4), interpolation=cv2.INTER_LINEAR)
        blur = cv2.GaussianBlur(small, (0, 0), sigmaX=4.0)
        canvas = cv2.addWeighted(canvas, 1.0, cv2.resize(blur, (self.w, self.h)), 1.35, 0)

        cv2.putText(canvas, f"1,934 NEURONS | Spikes: {self.brain.frame_spikes}", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 250), 1, cv2.LINE_AA)
        cv2.putText(canvas, mode_str, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 208, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"DN L: {self.brain.last_dn_l:4.1f} Hz   DN R: {self.brain.last_dn_r:4.1f} Hz   DA: {self.brain.dopamine:4.1f}%", (14, self.h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 95, 255), 1, cv2.LINE_AA)

        self.brain.glow *= 0.78
        self.brain.frame_spikes = 0
        cv2.imshow(self.win_name, canvas)


# ==============================================================================
#  INNER-LOOP QUADROTOR STABILIZER (ATTITUDE & ALTITUDE ONLY)
# ==============================================================================

class QuadStabilizer:
    """Keeps the drone upright & stable while executing (fwd_acc, yaw_rate) from the brain."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, body_id: int) -> None:
        self.m = m
        self.d = d
        self.body_id = body_id
        self.mass = float(np.sum(m.body_mass))
        self.g = abs(float(m.opt.gravity[2]))
        self.hover_thrust = self.mass * self.g
        self.target_alt = CRUISE_ALT

    def apply(self, fwd_acc: float, target_yaw_rate: float, alt_delta: float, searching: bool) -> None:
        pos        = self.d.qpos[0:3]
        vel        = self.d.qvel[0:3]
        omega_body = self.d.qvel[3:6]
        R          = self.d.xmat[self.body_id].reshape(3, 3)
        omega_w    = R @ omega_body
        x_body     = R[:, 0]
        z_body     = R[:, 2]

        if searching:
            self.target_alt = CRUISE_ALT
            r_xy = float(np.linalg.norm(pos[:2]))
            center_pull = (-0.35 * pos[:2]) if r_xy > 6.0 else np.zeros(2)
        else:
            self.target_alt = float(np.clip(pos[2] + alt_delta, ALT_MIN, ALT_MAX))
            center_pull = np.zeros(2)

        # Decompose horizontal velocity into forward & sideways slip to stop orbiting cubes
        y_body = R[:, 1]
        v_fwd = float(np.dot(vel[:2], x_body[:2])) * x_body[:2]
        v_lat = float(np.dot(vel[:2], y_body[:2])) * y_body[:2]
        a_horiz = fwd_acc * x_body[:2] + center_pull - 1.2 * v_fwd - 3.6 * v_lat
        mag_h = float(np.linalg.norm(a_horiz))
        if mag_h > MAX_TILT_ACC:
            a_horiz *= (MAX_TILT_ACC / mag_h)

        a_z = self.g + KP_ALT * (self.target_alt - pos[2]) - KD_ALT * vel[2]
        a_des = np.array([a_horiz[0], a_horiz[1], max(0.5, a_z)], dtype=np.float64)

        F_des = self.mass * a_des
        thrust = float(np.clip(np.dot(F_des, z_body), 0.0, self.hover_thrust * 2.5))

        z_des = F_des / (np.linalg.norm(F_des) + 1e-6)
        e_rot = np.cross(z_body, z_des)

        omega_yaw = float(np.dot(omega_w, z_body))
        tau_tilt = KP_ATT * e_rot - KD_ATT * (omega_w - omega_yaw * z_body)
        tau_yaw  = 0.8 * (target_yaw_rate - omega_yaw) * z_body
        tau_world = np.clip(tau_tilt + tau_yaw, -2.5, 2.5)

        self.d.xfrc_applied[self.body_id, 0:3] = thrust * z_body
        self.d.xfrc_applied[self.body_id, 3:6] = tau_world


# ==============================================================================
#  MAIN SIMULATION
# ==============================================================================

def main() -> None:
    rng = np.random.default_rng(303)

    print("""
========================================================================
   FLYLAB NEURAL DRONE -- 1,934-NEURON BRAIN + DOPAMINE RL EVASION
========================================================================
  1. Brain (1,934 neurons) controls yaw & forward drive via DN_L / DN_R.
  2. Starts curious toward both Red & Green cubes.
  3. Green catch -> +Dopamine -> learns to CHASE Green cubes.
  4. Red catch   -> -Dopamine -> learns to EVADE Red cubes!
------------------------------------------------------------------------
  Controls:  [R] Reset Drone to Origin  |  [Q] Quit
========================================================================
""")

    mj_model = mujoco.MjModel.from_xml_path(XML_PATH)
    mj_data  = mujoco.MjData(mj_model)

    drone_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "drone")
    root_joint_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "root")

    cubes      = CubeField(N_CUBES, rng)
    gas        = GasPlumeSystem(cubes, rng)
    vision     = OnboardVisionSystem(CAM_WIDTH, CAM_HEIGHT)
    brain      = NeuralDroneBrain(NPZ_PATH)
    brain_vis  = Brain3DVisualizer(brain)
    stabilizer = QuadStabilizer(mj_model, mj_data, drone_body_id)
    renderer   = mujoco.Renderer(mj_model, CAM_HEIGHT, CAM_WIDTH)

    timestep = mj_model.opt.timestep
    sim_time = 0.0
    step_idx = 0
    current_target = VisionTarget(locked=False)
    fwd_acc, yaw_rate, alt_delta = 0.0, 1.15, 0.0
    mode_str = "BRAIN SEARCH"

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        viewer.cam.type        = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = drone_body_id
        viewer.cam.distance    = 6.5
        viewer.cam.elevation   = -25.0
        viewer.cam.azimuth     = 55.0

        while viewer.is_running():
            t0 = time.perf_counter()

            # 1. CAMERA + NEURAL BRAIN DECISION TICK
            if step_idx % VISION_INTERVAL == 0:
                renderer.update_scene(mj_data, camera="fpv_cam")
                cubes.append_to_scene(renderer.scene)
                rgb_frame = renderer.render()

                current_target, hud_frame = vision.detect(rgb_frame)
                fwd_acc, yaw_rate, alt_delta, mode_str = brain.decide(current_target, sim_time)
                green_gas, red_gas = gas.sense(mj_data.qpos[0:3])

                # HUD Overlay
                col_hud = (0, 255, 0) if "CHASE" in mode_str else ((0, 80, 255) if "EVADE" in mode_str else (0, 215, 255))
                cv2.putText(hud_frame, mode_str, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col_hud, 2)
                cv2.putText(hud_frame, f"DN L: {brain.last_dn_l:4.1f} Hz  DN R: {brain.last_dn_r:4.1f} Hz", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
                cv2.putText(hud_frame, f"RL WEIGHTS: GREEN={brain.w_green:+.2f}  RED={brain.w_red:+.2f}", (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 180), 1)
                cv2.putText(hud_frame, f"DOPAMINE: {brain.dopamine:4.1f}%  |  G:{brain.green_catches}  R:{brain.red_catches}", (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 220, 255), 1)
                cv2.putText(hud_frame, f"GAS: GREEN={green_gas:.2f}  RED={red_gas:.2f}", (10, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 255, 180), 1)

                cv2.imshow("Drone FPV Camera [1,934-Neuron Brain RL]", hud_frame)
                if step_idx % (VISION_INTERVAL * 3) == 0:
                    brain_vis.render(mode_str)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    if root_joint_id >= 0:
                        adr = mj_model.jnt_qposadr[root_joint_id]
                        mj_data.qpos[adr:adr + 3] = [0.0, 0.0, 2.0]
                        mj_data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
                        mj_data.qvel[:] = 0.0
                        mj_data.xfrc_applied[:] = 0.0
                        mujoco.mj_forward(mj_model, mj_data)

            # 2. INNER-LOOP STABILIZER EXECUTES BRAIN COMMANDS
            stabilizer.apply(fwd_acc, yaw_rate, alt_delta, searching=(not current_target.locked))

            # 3. VISUAL CAPTURE -> DOPAMINE RL UPDATE
            if current_target.locked and current_target.is_centered and (current_target.area >= CATCH_AREA_PX):
                drone_pos = mj_data.qpos[0:3]
                R = mj_data.xmat[drone_body_id].reshape(3, 3)
                caught_idx = cubes.find_front_cube(drone_pos, R[:, 0])
                if caught_idx is not None:
                    brain.on_catch(sim_time, caught_idx, cubes.is_red(caught_idx))
                    cubes.respawn(caught_idx)
                    current_target = VisionTarget(locked=False)

            # 4. Decay, Gas Plumes & Physics Step
            brain.step_decay()
            gas.step(timestep)
            mujoco.mj_step(mj_model, mj_data)
            sim_time += timestep
            step_idx += 1

            # 5. Render Cubes + Gas in 3D Viewer
            viewer.user_scn.ngeom = 0
            cubes.append_to_scene(viewer.user_scn)
            gas.append_to_scene(viewer.user_scn)
            viewer.sync()

            elapsed = time.perf_counter() - t0
            if elapsed < timestep:
                time.sleep(timestep - elapsed)

    cv2.destroyAllWindows()
    print("\nSimulation ended successfully.")


if __name__ == "__main__":
    main()
