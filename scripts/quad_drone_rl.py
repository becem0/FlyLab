# -*- coding: utf-8 -*-
"""
scripts/quad_drone_rl.py -- Drone Neuromorphique avec ANFIS, Lésions Temps Réel & Télémétrie
FlyLab Agro-Drosophila Drone (1,934 Neurones Shiu et al. 2024 LIF)
"""

from __future__ import annotations

import json
import os
import time
import cv2
import numpy as np
import mujoco
import mujoco.viewer

# ==============================================================================
#  CONFIGURATION GÉNÉRALE
# ==============================================================================

ROOT             = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
XML_PATH         = os.path.join(ROOT, "data", "drone", "quad.xml")
NPZ_PATH         = os.path.join(ROOT, "esp32", "fly_brain_esp32.npz")
ANFIS_JSON_PATH  = os.path.join(ROOT, "esp32", "fuzzy_tuned_params.json")
TELEMETRY_CSV    = os.path.join(ROOT, "data", "flight_telemetry.csv")

CAM_WIDTH        = 320
CAM_HEIGHT       = 240
VISION_INTERVAL  = 3

N_CUBES          = 8         # 4 Verts (Anomalies) + 4 Rouges (Normaux)
CUBE_HALF        = 0.18
ARENA_XY         = 13.0
ALT_MIN          = 1.2
ALT_MAX          = 4.0
CRUISE_ALT       = 2.6

# Panaches de Gaz (COV)
PUFFS_PER_CUBE   = 12
WIND_VEC         = np.array([0.35, 0.15, 0.85], dtype=np.float64)
PLUME_SIGMA      = 4.5

# Vision & Inspection
CENTER_TOL_X     = 0.35
CENTER_TOL_Y     = 0.42
CATCH_AREA_PX    = 1600
INSPECT_TIME_S   = 3.5

# Stabilisateur Quadrotor
MAX_TILT_ACC     = 9.0
KP_ATT           = 20.0
KD_ATT           = 4.4
KP_ALT           = 10.0
KD_ALT           = 6.0

# Paramètres SNN LIF (Synchronisés en temps réel avec MuJoCo)
BRAIN_DT_MS      = 0.2
BRAIN_STEPS_TICK = 25
KICK_MV          = 68.75
W_SYN            = 0.275
DOPAMINE_BURST_S = 1.2
DOPAMINE_MAX     = 100.0

COLOR_GREEN = np.array([0.10, 0.95, 0.18, 0.95], dtype=np.float64)
COLOR_RED   = np.array([1.00, 0.12, 0.12, 0.95], dtype=np.float64)
CUBE_COLORS = [COLOR_GREEN, COLOR_RED] * (N_CUBES // 2)


# ==============================================================================
#  MOTEUR DE LOGIQUE FLOUE (ANFIS OPTIMISÉ OU SUGENO STANDARD)
# ==============================================================================

class PlantFuzzyEngine:
    def __init__(self, anfis_json: str | None = None) -> None:
        self.use_anfis = False
        if anfis_json and os.path.exists(anfis_json):
            try:
                with open(anfis_json, encoding="utf-8") as f:
                    p = json.load(f)
                self.centers = np.array(p["centers"], dtype=np.float64)
                self.sigmas = np.array(p["sigmas"], dtype=np.float64)
                self.consequents = np.array(p["consequents"], dtype=np.float64)
                self.use_anfis = True
                print(f"[FuzzyEngine] Modèle ANFIS optimisé chargé ({os.path.basename(anfis_json)})")
            except Exception as exc:
                print(f"[FuzzyEngine] Repli sur FIS standard ({exc})")

    @staticmethod
    def _trapmf_left(x: float, a: float, b: float) -> float:
        if x <= a: return 1.0
        if x >= b: return 0.0
        return (b - x) / (b - a)

    @staticmethod
    def _trimf(x: float, a: float, b: float, c: float) -> float:
        if x <= a or x >= c: return 0.0
        if x <= b: return (x - a) / (b - a) if b > a else 1.0
        return (c - x) / (c - b) if c > b else 1.0

    @staticmethod
    def _trapmf_right(x: float, a: float, b: float) -> float:
        if x <= a: return 0.0
        if x >= b: return 1.0
        return (x - a) / (b - a)

    def evaluate(self, voc: float, delta_t: float, vis: float) -> float:
        if self.use_anfis:
            x = np.array([voc, delta_t, vis], dtype=np.float64)
            mu = np.exp(-0.5 * ((x[:, None] - self.centers) / self.sigmas) ** 2)
            w = np.einsum("i,j,k->ijk", mu[0], mu[1], mu[2]).ravel()
            w_sum = float(np.sum(w))
            if w_sum > 1e-8:
                return float(np.clip(np.dot(w, self.consequents) / w_sum, 0.0, 100.0))
            return 0.0

        # Mode standard Sugeno si tune_fuzzy_anfis.py n'a pas encore été lancé
        v_L = self._trapmf_left(voc, 0.15, 0.35)
        v_M = self._trimf(voc, 0.25, 0.50, 0.75)
        v_H = self._trapmf_right(voc, 0.65, 0.85)

        dt_L = self._trapmf_left(delta_t, 0.0, 0.8)
        dt_M = self._trimf(delta_t, 0.5, 1.8, 3.0)
        dt_H = self._trapmf_right(delta_t, 2.5, 4.0)

        vis_L = self._trapmf_left(vis, 0.15, 0.35)
        vis_M = self._trimf(vis, 0.30, 0.55, 0.75)
        vis_H = self._trapmf_right(vis, 0.65, 0.85)

        rule_cons = [
            [[5, 35, 85], [35, 45, 85], [40, 70, 95]],
            [[35, 45, 85], [60, 75, 95], [70, 85, 98]],
            [[45, 75, 95], [75, 90, 98], [85, 95, 100]],
        ]

        v_t, dt_t, vis_t = [v_L, v_M, v_H], [dt_L, dt_M, dt_H], [vis_L, vis_M, vis_H]
        num, den = 0.0, 0.0
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    w = v_t[i] * dt_t[j] * vis_t[k]
                    num += w * rule_cons[i][j][k]
                    den += w

        return float(np.clip(num / max(den, 1e-5), 0.0, 100.0))


# ==============================================================================
#  ENVIRONNEMENT : CUBES & PANACHES GAZEUX
# ==============================================================================

class CubeField:
    def __init__(self, n: int, rng: np.random.Generator) -> None:
        self.n      = n
        self.rng    = rng
        self.pos    = self._random_positions(n)
        self.active = np.ones(n, dtype=bool)
        self.colors = [CUBE_COLORS[i % len(CUBE_COLORS)] for i in range(n)]

    def _random_positions(self, n: int) -> np.ndarray:
        xy = self.rng.uniform(-ARENA_XY, ARENA_XY, (n, 2))
        z  = self.rng.uniform(ALT_MIN + 0.4, ALT_MAX - 0.3, (n, 1))
        return np.hstack([xy, z])

    def respawn(self, i: int) -> None:
        self.pos[i]    = self._random_positions(1)[0]
        self.active[i] = True

    def is_anomaly(self, i: int) -> bool:
        return bool(self.colors[i][1] > 0.5)

    def find_front_cube(self, drone_pos: np.ndarray, drone_forward: np.ndarray) -> int | None:
        best_idx, best_dist = None, np.inf
        for i in range(self.n):
            if not self.active[i]: continue
            delta = self.pos[i] - drone_pos
            dist = float(np.linalg.norm(delta))
            if dist > 2.8: continue
            cos_a = float(np.dot(delta / max(dist, 1e-6), drone_forward))
            if cos_a > 0.55 and dist < best_dist:
                best_dist, best_idx = dist, i
        return best_idx

    def append_to_scene(self, scene: mujoco.MjvScene) -> None:
        box_size = np.full(3, CUBE_HALF, dtype=np.float64)
        rot_id   = np.eye(3, dtype=np.float64).flatten()
        for i in range(self.n):
            if not self.active[i] or scene.ngeom >= scene.maxgeom: continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, box_size, self.pos[i].astype(np.float64), rot_id, self.colors[i])
            scene.ngeom += 1


class GasPlumeSystem:
    def __init__(self, cubes: CubeField, rng: np.random.Generator) -> None:
        self.cubes = cubes
        self.rng = rng
        self.n_puffs = cubes.n * PUFFS_PER_CUBE
        self.life_max = 2.2
        self.age = rng.uniform(0.0, self.life_max, self.n_puffs)
        self.pos = np.zeros((self.n_puffs, 3), dtype=np.float64)
        self.vel = np.zeros((self.n_puffs, 3), dtype=np.float64)
        for p in range(self.n_puffs): self._reset_puff(p, random_height=True)

    def _reset_puff(self, p_idx: int, random_height: bool = False) -> None:
        c_idx = p_idx // PUFFS_PER_CUBE
        base = self.cubes.pos[c_idx]
        jitter = self.rng.normal(0.0, CUBE_HALF * 0.6, 3)
        jitter[2] = abs(jitter[2]) + CUBE_HALF
        if random_height: jitter += WIND_VEC * self.age[p_idx]
        self.pos[p_idx] = base + jitter
        self.vel[p_idx] = WIND_VEC + self.rng.normal(0.0, 0.12, 3)

    def step(self, dt: float) -> None:
        self.age += dt
        self.pos += self.vel * dt
        expired = np.where(self.age >= self.life_max)[0]
        for p in expired:
            self.age[p] = 0.0
            self._reset_puff(int(p), random_height=False)

    def sense(self, drone_pos: np.ndarray) -> tuple[float, float]:
        green_conc, red_conc = 0.0, 0.0
        inv_2s2 = 1.0 / (2.0 * PLUME_SIGMA * PLUME_SIGMA)
        for i in range(self.cubes.n):
            if not self.cubes.active[i]: continue
            d2 = float(np.sum((drone_pos - (self.cubes.pos[i] + WIND_VEC * 0.6)) ** 2))
            conc = float(np.exp(-d2 * inv_2s2))
            if self.cubes.is_anomaly(i): green_conc += conc
            else: red_conc += conc
        return green_conc, red_conc

    def append_to_scene(self, scene: mujoco.MjvScene) -> None:
        rot_id = np.eye(3, dtype=np.float64).flatten()
        for p in range(self.n_puffs):
            if scene.ngeom >= scene.maxgeom: break
            c = p // PUFFS_PER_CUBE
            if not self.cubes.active[c]: continue
            frac = float(np.clip(self.age[p] / self.life_max, 0.0, 1.0))
            alpha = 0.40 * (1.0 - frac)
            if alpha <= 0.02: continue
            rgba = np.array([0.2, 1.0, 0.3, alpha] if self.cubes.is_anomaly(c) else [0.9, 0.2, 0.2, alpha * 0.5], dtype=np.float64)
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.06 + 0.15 * frac] * 3, dtype=np.float64), self.pos[p], rot_id, rgba)
            scene.ngeom += 1


# ==============================================================================
#  VISION MULTI-CIBLES STABLE (VERROUILLAGE SUR UN SEUL CUBE VERT)
# ==============================================================================

class VisionTarget:
    def __init__(self, locked: bool, is_centered: bool = False, err_x: float = 0.0, err_y: float = 0.0, area: float = 0.0, color_name: str = "NONE", is_anomaly: bool = False) -> None:
        self.locked      = locked
        self.is_centered = is_centered
        self.err_x       = err_x
        self.err_y       = err_y
        self.area        = area
        self.color_name  = color_name
        self.is_anomaly  = is_anomaly


class OnboardVisionSystem:
    def __init__(self, width: int = CAM_WIDTH, height: int = CAM_HEIGHT) -> None:
        self.w, self.h = width, height
        self.filtered_err_x = 0.0
        self.was_locked = False
        self.prev_cx: float | None = None
        self.prev_cy: float | None = None

    def _pick_best_contour(self, contours, min_area: float):
        best = None
        best_score = -1.0
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < min_area:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            err_center = abs((cx - self.w * 0.5) / (self.w * 0.5))
            score = area / (1.0 + 0.8 * err_center)

            if self.prev_cx is not None and self.prev_cy is not None:
                dist_px = np.hypot(cx - self.prev_cx, cy - self.prev_cy)
                if dist_px < 45.0:
                    score *= 2.5
            if score > best_score:
                best_score = score
                best = (c, area, cx, cy)
        return best

    def detect(self, img_rgb: np.ndarray) -> tuple[VisionTarget, np.ndarray]:
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        mask_green = cv2.inRange(hsv, (35, 75, 50), (85, 255, 255))
        mask_r1 = cv2.inRange(hsv, (0, 75, 50), (14, 255, 255))
        mask_r2 = cv2.inRange(hsv, (166, 75, 50), (180, 255, 255))
        mask_red = mask_r1 | mask_r2

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
        mask_red   = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)

        contours_green, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_red, _   = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        hud_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        cv2.rectangle(hud_bgr, (int(self.w * 0.5 * (1 - CENTER_TOL_X)), int(self.h * 0.5 * (1 - CENTER_TOL_Y))),
                               (int(self.w * 0.5 * (1 + CENTER_TOL_X)), int(self.h * 0.5 * (1 + CENTER_TOL_Y))), (70, 70, 70), 1)

        picked = self._pick_best_contour(contours_green, min_area=18.0)
        is_anomaly = True
        if picked is None:
            picked = self._pick_best_contour(contours_red, min_area=22.0)
            is_anomaly = False

        if picked is None:
            self.was_locked = False
            self.prev_cx = self.prev_cy = None
            return VisionTarget(locked=False), hud_bgr

        chosen_contour, area, cx, cy = picked
        self.prev_cx, self.prev_cy = cx, cy

        raw_err_x = (cx - (self.w / 2.0)) / (self.w / 2.0)
        err_y = (cy - (self.h / 2.0)) / (self.h / 2.0)

        if not self.was_locked:
            self.filtered_err_x = raw_err_x
        else:
            self.filtered_err_x = 0.35 * self.filtered_err_x + 0.65 * raw_err_x
        self.was_locked = True
        err_x = self.filtered_err_x

        is_centered = (abs(err_x) <= CENTER_TOL_X) and (abs(err_y) <= CENTER_TOL_Y)
        color_name = "ANOMALY (GREEN)" if is_anomaly else "NORMAL (RED)"

        col = (0, 255, 0) if is_anomaly else (0, 0, 255)
        x, y, w, h = cv2.boundingRect(chosen_contour)
        cv2.rectangle(hud_bgr, (x, y), (x + w, y + h), col, 2)
        cv2.drawMarker(hud_bgr, (int(cx), int(cy)), col, cv2.MARKER_CROSS, 14, 2)

        return VisionTarget(locked=True, is_centered=is_centered, err_x=err_x, err_y=err_y, area=area, color_name=color_name, is_anomaly=is_anomaly), hud_bgr


# ==============================================================================
#  CERVEAU SNN (1 934 NEURONES) AVEC CALIBRATION & ABLATION
# ==============================================================================

class NeuralDroneBrain:
    def __init__(self, npz_path: str) -> None:
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Missing {npz_path}.")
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

        assigned = np.zeros(self.n, dtype=bool)
        assigned[self.vis_left] = True
        assigned[self.vis_right] = True
        assigned[self.dn_left] = True
        assigned[self.dn_right] = True
        assigned[self.dopamine_idx] = True
        self.central_idx = np.where(~assigned)[0].astype(np.int32)

        self.silenced_mask = np.zeros(self.n, dtype=bool)
        self.brain_enabled = True
        self.vis_enabled = True
        self.da_enabled = True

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
        self.decay_r = float(np.exp(-BRAIN_DT_MS / 60.0))

        self.dopamine = 15.0
        self.anomalies_inspected = 0
        self._burst_until = 0.0
        self.last_dn_l = 0.0
        self.last_dn_r = 0.0

        self.dn_polarity = 1.0
        self._calibrate_connectome()

    def _reset_lif(self) -> None:
        self.v.fill(-52.0)
        self.g.fill(0.0)
        self.refrac.fill(-100.0)
        self.rate_ewma.fill(0.0)
        self.ring.fill(0.0)
        self.ring_pos = 0
        self.sim_time_ms = 0.0

    def _calibrate_connectome(self) -> None:
        to_hz = 1000.0 / BRAIN_DT_MS
        self._reset_lif()
        for _ in range(150): self._step_lif(160.0, 0.0, 10.0)
        l_diff = float(np.sort(self.rate_ewma[self.dn_left])[-40:].mean() - np.sort(self.rate_ewma[self.dn_right])[-40:].mean()) * to_hz

        self._reset_lif()
        for _ in range(150): self._step_lif(0.0, 160.0, 10.0)
        r_diff = float(np.sort(self.rate_ewma[self.dn_left])[-40:].mean() - np.sort(self.rate_ewma[self.dn_right])[-40:].mean()) * to_hz

        self.dn_polarity = 1.0 if (l_diff >= r_diff) else -1.0
        self._reset_lif()
        self.glow.fill(0.0)
        self.frame_spikes = 0

    def set_lesions(self, brain_on: bool, vis_on: bool, central_on: bool, da_on: bool, dn_on: bool) -> None:
        self.brain_enabled = brain_on
        self.vis_enabled = brain_on and vis_on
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

        for idx, rate in ((self.vis_left, stim_l_hz), (self.vis_right, stim_r_hz), (self.dopamine_idx, stim_da_hz)):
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
                if e > s: np.add.at(self.ring[nxt], self.indices[s:e], self.w_q[s:e])

        self.ring_pos = (self.ring_pos + 1) % 10
        self.sim_time_ms += BRAIN_DT_MS

    def decide(
        self,
        target: VisionTarget,
        sim_time: float,
        is_inspecting: bool,
        inspect_remaining: float,
        anomaly_pct: float
    ) -> tuple[float, float, float, str]:
        if not self.da_enabled:
            da_target = 0.0
            stim_da_hz = 0.0
        elif is_inspecting or sim_time < self._burst_until:
            da_target = 100.0
            stim_da_hz = 130.0
        elif target.locked and target.is_anomaly:
            da_target = float(np.clip(20.0 + 0.85 * anomaly_pct, 20.0, 100.0))
            stim_da_hz = float(np.interp(anomaly_pct, [0.0, 100.0], [10.0, 120.0]))
        else:
            da_target = 15.0
            stim_da_hz = 8.0

        self.dopamine += 0.15 * (da_target - self.dopamine)

        if is_inspecting:
            stim_l_hz, stim_r_hz = 95.0, 45.0
        elif not target.locked or not self.vis_enabled:
            stim_l_hz, stim_r_hz = 75.0, 20.0
        elif target.is_anomaly:
            err = target.err_x
            stim_l_hz = float(np.clip(105.0 - 115.0 * err, 5.0, 210.0))
            stim_r_hz = float(np.clip(105.0 + 115.0 * err, 5.0, 210.0))
        else:
            err = target.err_x
            stim_l_hz = float(np.clip(75.0 - 75.0 * err, 10.0, 145.0))
            stim_r_hz = float(np.clip(75.0 + 75.0 * err, 10.0, 145.0))

        for _ in range(BRAIN_STEPS_TICK):
            self._step_lif(stim_l_hz, stim_r_hz, stim_da_hz)

        to_hz = 1000.0 / BRAIN_DT_MS
        vis_l_hz = float(self.rate_ewma[self.vis_left].mean() * to_hz)
        vis_r_hz = float(self.rate_ewma[self.vis_right].mean() * to_hz)
        dn_l = float(np.sort(self.rate_ewma[self.dn_left])[-40:].mean() * to_hz)
        dn_r = float(np.sort(self.rate_ewma[self.dn_right])[-40:].mean() * to_hz)
        self.last_dn_l, self.last_dn_r = dn_l, dn_r

        dn_sum = dn_l + dn_r
        if not self.brain_enabled or dn_sum < 2.0:
            return 0.0, 0.0, 0.0, f"BRAIN LESIONED / PARALYZED (DN:{dn_sum:3.1f}Hz)"

        pathway_gain = float(np.clip(dn_sum / 50.0, 0.0, 1.4))
        vis_steer = (vis_l_hz - vis_r_hz) / (vis_l_hz + vis_r_hz + 5.0)
        dn_ratio  = (dn_l - dn_r) / (dn_sum + 5.0)
        yaw_rate  = float(np.clip(pathway_gain * (3.2 * vis_steer + 4.5 * self.dn_polarity * dn_ratio), -3.5, 3.5))

        alt_delta = -1.4 * target.err_y if (target.locked and self.vis_enabled) else 0.0

        if is_inspecting:
            fwd_acc = 0.0
            mode_str = f"INSPECTING ANOMALY [{inspect_remaining:3.1f}s] (DA:{self.dopamine:3.0f}%)"
        elif not target.locked or not self.vis_enabled:
            fwd_acc = 0.3 * pathway_gain
            mode_str = f"SCANNING EMPTY SPACE (DN:{dn_sum:3.0f}Hz)"
        elif target.is_anomaly:
            da_boost = 0.70 + 0.55 * (self.dopamine / 100.0)
            if abs(target.err_x) > 0.45:
                fwd_acc = 0.8 * pathway_gain
                mode_str = f"TURNING TO ANOMALY (err={target.err_x:+.2f} | DA:{self.dopamine:3.0f}%)"
            else:
                align = float(np.clip(1.0 - 0.6 * abs(target.err_x), 0.55, 1.0))
                fwd_acc = float(np.clip(5.8 * pathway_gain * da_boost * align, 2.2, 8.0))
                mode_str = f"ATTACKING ANOMALY! (Fuzzy:{anomaly_pct:3.0f}% | DA:{self.dopamine:3.0f}%)"
        else:
            fwd_acc = float(np.clip(2.4 * pathway_gain, 1.2, 3.8))
            mode_str = f"CRUISING NORMAL PLANT (DN:{dn_sum:3.0f}Hz)"

        return fwd_acc, yaw_rate, alt_delta, mode_str

    def trigger_anomaly_reward(self, sim_time: float) -> None:
        self.anomalies_inspected += 1
        self.dopamine = 100.0
        self._burst_until = sim_time + DOPAMINE_BURST_S
        print(f"\n >>> [INSPECTION VALIDÉE] Plante #{self.anomalies_inspected} traitée ! DA: {self.dopamine:.1f}%", flush=True)


# ==============================================================================
#  VISUALISEUR 3D DU CERVEAU + TRACKBARS + LÉGENDE FLYWIRE
# ==============================================================================

COL_VISION   = np.array([255, 208,   0], dtype=np.float32)  # 🔵 Vision (Cyan)
COL_CENTRAL  = np.array([240,  70, 190], dtype=np.float32)  # 🟣 Central Brain (Violet)
COL_DOPAMINE = np.array([ 60, 240,  90], dtype=np.float32)  # 🟢 Dopamine (Vert)
COL_COMMAND  = np.array([ 40, 130, 255], dtype=np.float32)  # 🟠 Command Lines / DN (Orange)
COL_OTHER    = np.array([170, 160, 160], dtype=np.float32)  # ⚪ Other (Gris)


class Brain3DVisualizer:
    def __init__(self, brain: NeuralDroneBrain, w: int = 680, h: int = 540) -> None:
        self.brain = brain
        self.w, self.h = w, h
        self.win_name = "FlyLab 3D Brain [Drosophila Connectome]"

        self.base_col = np.zeros((brain.n, 3), dtype=np.float32)
        for i in range(brain.n):
            if i in brain.vis_left or i in brain.vis_right: self.base_col[i] = COL_VISION
            elif i in brain.dn_left or i in brain.dn_right: self.base_col[i] = COL_COMMAND
            elif i in brain.dopamine_idx: self.base_col[i] = COL_DOPAMINE
            elif i in brain.central_idx: self.base_col[i] = COL_CENTRAL
            else: self.base_col[i] = COL_OTHER

        self.cam = {"yaw": 0.35, "pitch": 0.22, "zoom": 1.0, "drag": False, "lx": 0, "ly": 0}
        cv2.namedWindow(self.win_name)
        cv2.setMouseCallback(self.win_name, self._on_mouse)

        for tb in ("BRAIN ALL", "VISION", "CENTRAL", "DOPAMINE", "COMMAND (DN)"):
            cv2.createTrackbar(tb, self.win_name, 1, 1, lambda _v: None)

    def sync_trackbars(self) -> None:
        self.brain.set_lesions(
            brain_on=bool(cv2.getTrackbarPos("BRAIN ALL", self.win_name)),
            vis_on=bool(cv2.getTrackbarPos("VISION", self.win_name)),
            central_on=bool(cv2.getTrackbarPos("CENTRAL", self.win_name)),
            da_on=bool(cv2.getTrackbarPos("DOPAMINE", self.win_name)),
            dn_on=bool(cv2.getTrackbarPos("COMMAND (DN)", self.win_name)),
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

    def render(self, mode_str: str) -> None:
        self.sync_trackbars()

        if not self.cam["drag"]: self.cam["yaw"] += 0.010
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
        f = 560.0 / np.maximum(z_cam, 40.0)
        u = (self.w * 0.5 + x1 * f).astype(np.int32)
        v = (self.h * 0.44 + y2 * f).astype(np.int32)

        canvas = np.full((self.h, self.w, 3), (8, 6, 5), dtype=np.uint8)
        glow = self.brain.glow
        silenced = self.brain.silenced_mask

        for nid in np.argsort(z_cam)[::-1]:
            if not valid[nid]: continue
            x, y = int(u[nid]), int(v[nid])
            if x < 3 or x >= self.w - 3 or y < 3 or y >= self.h - 3: continue
            if silenced[nid]:
                canvas[y, x] = (22, 20, 20)
                continue

            gval = float(glow[nid])
            bc = self.base_col[nid]
            if gval > 0.08:
                c = np.clip(bc * (0.6 + 0.8 * gval) + 255.0 * (gval ** 2) * 0.65, 0, 255).astype(np.uint8)
                cv2.circle(canvas, (x, y), 2 if gval < 0.65 else 3, (int(c[0]), int(c[1]), int(c[2])), -1)
            else:
                dim = 0.24 * float(np.clip(1.25 - z_cam[nid] / 1200.0, 0.35, 1.0))
                canvas[y, x] = np.maximum(canvas[y, x], np.clip(bc * dim, 0, 255).astype(np.uint8))

        cv2.putText(canvas, f"1,934 NEURONS | Live Spikes: {self.brain.frame_spikes}", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 245), 1)
        col_mode = (0, 255, 120) if ("ATTACK" in mode_str or "TURNING" in mode_str) else ((0, 230, 255) if "INSPECT" in mode_str else (180, 180, 180))
        cv2.putText(canvas, mode_str, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col_mode, 1)
        cv2.putText(canvas, f"DN L:{self.brain.last_dn_l:3.0f}Hz  DN R:{self.brain.last_dn_r:3.0f}Hz  DOPAMINE:{self.brain.dopamine:4.1f}%", (14, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 95, 255), 1)

        legend_y = self.h - 18
        cv2.line(canvas, (10, self.h - 36), (self.w - 10, self.h - 36), (40, 40, 45), 1)
        legends = [("VISION", (255, 208, 0)), ("CENTRAL BRAIN", (240, 70, 190)), ("DOPAMINE", (60, 240, 90)), ("COMMAND (DN)", (40, 130, 255)), ("OTHER", (170, 160, 160))]
        spacing = self.w // len(legends)
        for idx, (label, color) in enumerate(legends):
            lx = 14 + idx * spacing
            cv2.circle(canvas, (lx, legend_y - 4), 4, color, -1)
            cv2.putText(canvas, label, (lx + 10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 200, 205), 1, cv2.LINE_AA)

        self.brain.glow *= 0.78
        self.brain.frame_spikes = 0
        cv2.imshow(self.win_name, canvas)


# ==============================================================================
#  STABILISATEUR INTERNE
# ==============================================================================

class QuadStabilizer:
    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, body_id: int) -> None:
        self.m, self.d, self.body_id = m, d, body_id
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
        x_body, y_body, z_body = R[:, 0], R[:, 1], R[:, 2]

        if searching:
            self.target_alt = CRUISE_ALT
            r_xy = float(np.linalg.norm(pos[:2]))
            center_pull = (-0.35 * pos[:2]) if r_xy > 6.0 else np.zeros(2)
        else:
            self.target_alt = float(np.clip(pos[2] + alt_delta, ALT_MIN, ALT_MAX))
            center_pull = np.zeros(2)

        v_fwd = float(np.dot(vel[:2], x_body[:2])) * x_body[:2]
        v_lat = float(np.dot(vel[:2], y_body[:2])) * y_body[:2]
        a_horiz = fwd_acc * x_body[:2] + center_pull - 1.2 * v_fwd - 3.6 * v_lat
        mag_h = float(np.linalg.norm(a_horiz))
        if mag_h > MAX_TILT_ACC: a_horiz *= (MAX_TILT_ACC / mag_h)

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
#  BOUCLE PRINCIPALE MUJOCO
# ==============================================================================

def main() -> None:
    rng = np.random.default_rng(303)

    mj_model = mujoco.MjModel.from_xml_path(XML_PATH)
    mj_data  = mujoco.MjData(mj_model)

    drone_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "drone")
    root_joint_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "root")

    cubes        = CubeField(N_CUBES, rng)
    gas          = GasPlumeSystem(cubes, rng)
    vision       = OnboardVisionSystem(CAM_WIDTH, CAM_HEIGHT)
    fuzzy_engine = PlantFuzzyEngine(ANFIS_JSON_PATH)
    brain        = NeuralDroneBrain(NPZ_PATH)
    brain_vis    = Brain3DVisualizer(brain)
    stabilizer   = QuadStabilizer(mj_model, mj_data, drone_body_id)
    renderer     = mujoco.Renderer(mj_model, CAM_HEIGHT, CAM_WIDTH)

    timestep = mj_model.opt.timestep
    sim_time = 0.0
    step_idx = 0
    current_target = VisionTarget(locked=False)
    fwd_acc, yaw_rate, alt_delta = 0.0, 0.8, 0.0
    mode_str = "SCANNING"

    is_inspecting = False
    inspect_until = 0.0
    inspecting_cube_idx = None
    anomaly_pct = 0.0

    # Ouverture sécurisée du fichier de télémétrie CSV pour le rapport LaTeX
    os.makedirs(os.path.dirname(TELEMETRY_CSV), exist_ok=True)
    log_file = open(TELEMETRY_CSV, "w", encoding="utf-8")
    log_file.write("t_s,voc,delta_t,vis_conf,fuzzy_anomaly,dopamine,dn_l,dn_r,fwd_acc\n")

    try:
        with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
            viewer.cam.type        = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = drone_body_id
            viewer.cam.distance    = 6.5
            viewer.cam.elevation   = -25.0
            viewer.cam.azimuth     = 55.0

            while viewer.is_running():
                t0 = time.perf_counter()

                # 1. VISION + LOGIQUE FLOUE + CERVEAU SNN
                if step_idx % VISION_INTERVAL == 0:
                    renderer.update_scene(mj_data, camera="fpv_cam")
                    cubes.append_to_scene(renderer.scene)
                    rgb_frame = renderer.render()

                    current_target, hud_frame = vision.detect(rgb_frame)
                    green_gas, red_gas = gas.sense(mj_data.qpos[0:3])

                    delta_temp = float(np.clip(3.2 * green_gas - 0.2 * red_gas, -0.4, 3.8))
                    vis_conf = float(np.clip(current_target.area / CATCH_AREA_PX, 0.0, 1.0)) if current_target.is_anomaly else 0.0

                    anomaly_pct = fuzzy_engine.evaluate(green_gas, delta_temp, vis_conf)

                    inspect_remaining = max(0.0, inspect_until - sim_time)
                    if is_inspecting and sim_time >= inspect_until:
                        is_inspecting = False
                        brain.trigger_anomaly_reward(sim_time)
                        if inspecting_cube_idx is not None:
                            cubes.respawn(inspecting_cube_idx)
                        current_target = VisionTarget(locked=False)
                        inspecting_cube_idx = None

                    fwd_acc, yaw_rate, alt_delta, mode_str = brain.decide(
                        current_target,
                        sim_time,
                        is_inspecting,
                        inspect_remaining,
                        anomaly_pct
                    )

                    # Journalisation de la télémétrie
                    log_file.write(
                        f"{sim_time:.3f},{green_gas:.3f},{delta_temp:.3f},{vis_conf:.3f},"
                        f"{anomaly_pct:.2f},{brain.dopamine:.2f},{brain.last_dn_l:.2f},{brain.last_dn_r:.2f},{fwd_acc:.2f}\n"
                    )

                    col_hud = (0, 255, 0) if is_inspecting else ((0, 230, 255) if ("ATTACK" in mode_str or "TURNING" in mode_str) else (220, 220, 220))
                    cv2.putText(hud_frame, mode_str, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col_hud, 2)
                    cv2.putText(hud_frame, f"FUZZY ANOMALY: {anomaly_pct:4.1f}%", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0) if anomaly_pct > 50 else (180, 180, 180), 1)
                    cv2.putText(hud_frame, f"SENSORS: VOC={green_gas:4.2f}  Delta-T={delta_temp:+3.1f}C", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 200), 1)
                    cv2.putText(hud_frame, f"DOPAMINE: {brain.dopamine:4.1f}% | INSPECTED: {brain.anomalies_inspected}", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 95, 255), 1)
                    cv2.putText(hud_frame, f"DN L: {brain.last_dn_l:3.0f} Hz  DN R: {brain.last_dn_r:3.0f} Hz", (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)

                    cv2.imshow("Drone FPV Camera [FlyLab Agro-Drosophila]", hud_frame)
                    brain_vis.render(mode_str)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"): break
                    elif key == ord("r"):
                        if root_joint_id >= 0:
                            adr = mj_model.jnt_qposadr[root_joint_id]
                            mj_data.qpos[adr:adr + 3] = [0.0, 0.0, 2.0]
                            mj_data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
                            mj_data.qvel[:] = 0.0
                            mj_data.xfrc_applied[:] = 0.0
                            mujoco.mj_forward(mj_model, mj_data)

                # 2. APPLICATION DU PILOTAGE
                stabilizer.apply(fwd_acc, yaw_rate, alt_delta, searching=(not current_target.locked and not is_inspecting))

                # 3. CONTACT AVEC L'ANOMALIE -> INSPECTION
                if (not is_inspecting) and current_target.locked and current_target.is_anomaly and (current_target.area >= CATCH_AREA_PX):
                    drone_pos = mj_data.qpos[0:3]
                    R = mj_data.xmat[drone_body_id].reshape(3, 3)
                    caught_idx = cubes.find_front_cube(drone_pos, R[:, 0])
                    if caught_idx is not None and cubes.is_anomaly(caught_idx):
                        is_inspecting = True
                        inspecting_cube_idx = caught_idx
                        inspect_until = sim_time + INSPECT_TIME_S
                        print(f"\n [CONTACT ANOMALIE] Début de l'inspection ({INSPECT_TIME_S}s)...")

                # 4. PHYSIQUE & GAZ
                gas.step(timestep)
                mujoco.mj_step(mj_model, mj_data)
                sim_time += timestep
                step_idx += 1

                # 5. RENDU
                viewer.user_scn.ngeom = 0
                cubes.append_to_scene(viewer.user_scn)
                gas.append_to_scene(viewer.user_scn)
                viewer.sync()

                elapsed = time.perf_counter() - t0
                if elapsed < timestep: time.sleep(timestep - elapsed)
    finally:
        log_file.close()
        cv2.destroyAllWindows()
        print(f"\n[FlyLab] Télémétrie sauvegardée dans {TELEMETRY_CSV}")


if __name__ == "__main__":
    main()