# -*- coding: utf-8 -*-
"""
scripts/quad_drone_pro_3d.py -- Natural Neural Agro-Drosophila Simulation
- All 24 plants visually identical green initially (unknown ground truth).
- Compound-eye crop-row navigation + tree obstacle avoidance + Stereo VOC chemotaxis
  all encoded into the 1,934-neuron LIF brain -> Descending Neurons (DN_L, DN_R).
- Real 3-Factor Dopamine-STDP plasticity updates live Central->DN synaptic weights (w_q).
- Hover & Scan verification via ANFIS rejects sun-heated false alarms and marks true virus plants.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import mujoco

ROOT            = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
XML_PATH        = os.path.join(ROOT, "data", "drone", "quad.xml")
NPZ_PATH        = os.path.join(ROOT, "esp32", "fly_brain_esp32.npz")
ANFIS_JSON_PATH = os.path.join(ROOT, "esp32", "fuzzy_tuned_params.json")
HTML_PATH       = os.path.join(ROOT, "web", "agro_pro.html")
PORT            = 8765

CAM_WIDTH, CAM_HEIGHT = 320, 240
VISION_INTERVAL = 3

N_ROWS, PLANTS_PER_ROW = 4, 6
N_VIRAL_HIDDEN = 4
N_SUN_DECOYS   = 2
N_FOREST_TREES = 16

CRUISE_ALT = 1.48
PLUME_SIGMA = 1.15       # Tight local VOC plume (~2.5m reach, no cheating from afar!)
SCAN_TIME_S = 3.0

BRAIN_DT_MS = 0.2
BRAIN_STEPS_TICK = 25
KICK_MV = 68.75
W_SYN = 0.275


# ==============================================================================
#  ANFIS / SUGENO ENGINE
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
                print("[ANFIS] Tuned membership parameters loaded.")
            except Exception:
                pass

    def evaluate(self, voc: float, delta_t: float, vis: float) -> float:
        if self.use_anfis:
            x = np.array([voc, delta_t, vis], dtype=np.float64)
            mu = np.exp(-0.5 * ((x[:, None] - self.centers) / self.sigmas) ** 2)
            w = np.einsum("i,j,k->ijk", mu[0], mu[1], mu[2]).ravel()
            w_sum = float(np.sum(w))
            return float(np.clip(np.dot(w, self.consequents) / max(w_sum, 1e-8), 0.0, 100.0))
        return float(np.clip(48.0 * voc + 14.0 * max(0.0, delta_t) + 25.0 * vis, 0.0, 100.0))


# ==============================================================================
#  BLIND AGRO GARDEN (ALL PLANTS VISUALLY IDENTICAL GREEN INITIALLY)
# ==============================================================================

class BlindAgroGarden:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.row_ys = np.array([-4.8, -1.6, 1.6, 4.8], dtype=np.float64)
        self.bed_centers = np.column_stack([np.zeros(N_ROWS), self.row_ys, np.full(N_ROWS, 0.08)])
        self.bed_half = np.array([7.5, 0.55, 0.08], dtype=np.float64)

        xs = np.linspace(-6.0, 6.0, PLANTS_PER_ROW)
        pts = [[x + rng.uniform(-0.18, 0.18), y + rng.uniform(-0.12, 0.12), 0.16] for y in self.row_ys for x in xs]
        self.plant_base = np.array(pts, dtype=np.float64)
        self.n_plants = len(self.plant_base)
        self.plant_radii = rng.uniform(0.36, 0.46, self.n_plants)
        self.plant_stem_h = rng.uniform(0.55, 0.80, self.n_plants)

        # Hidden physiological ground truth: 0=Healthy, 1=Sun-Heated False Alarm, 2=Early Viral Stress
        self.true_type = np.zeros(self.n_plants, dtype=np.int32)
        chosen = rng.choice(self.n_plants, size=N_VIRAL_HIDDEN + N_SUN_DECOYS, replace=False)
        self.true_type[chosen[:N_VIRAL_HIDDEN]] = 2
        self.true_type[chosen[N_VIRAL_HIDDEN:]] = 1

        # Discovered map state shown in UI: 0=Unscanned, 1=Scanning, 2=Cleared, 3=Confirmed Virus
        self.scan_state = np.zeros(self.n_plants, dtype=np.int32)
        self.cooldown_until = np.zeros(self.n_plants, dtype=np.float64)

        angles = np.linspace(0, 2 * np.pi, N_FOREST_TREES, endpoint=False) + rng.uniform(-0.08, 0.08, N_FOREST_TREES)
        radii = rng.uniform(10.0, 12.2, N_FOREST_TREES)
        self.tree_xy = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
        self.tree_h = rng.uniform(2.6, 3.8, N_FOREST_TREES)
        self.tree_crown_r = rng.uniform(0.95, 1.35, N_FOREST_TREES)

    def canopy_pos(self, i: int) -> np.ndarray:
        b = self.plant_base[i]
        return np.array([b[0], b[1], b[2] + self.plant_stem_h[i] + self.plant_radii[i] * 0.55], dtype=np.float64)

    def sense_local(self, drone_pos: np.ndarray, y_body: np.ndarray, sim_time: float) -> tuple[float, float, float, float, int | None]:
        """
        Bilateral Stereo E-Nose (left/right antennae +-0.35m) + short-range IR Leaf Temp + close plant ID.
        Does NOT leak distant targets!
        """
        ant_l = drone_pos + 0.35 * y_body
        ant_r = drone_pos - 0.35 * y_body
        inv_2s2 = 1.0 / (2.0 * PLUME_SIGMA * PLUME_SIGMA)

        voc_l, voc_r = 0.05, 0.05
        nearest_idx, nearest_d = None, 999.0

        for i in range(self.n_plants):
            c = self.canopy_pos(i)
            d_xy = float(np.linalg.norm(drone_pos[:2] - c[:2]))
            if d_xy < nearest_d:
                nearest_d = d_xy
                nearest_idx = i

            # Only hidden viral plants (type 2) emit stress VOC plumes
            if self.true_type[i] == 2 and self.scan_state[i] != 3:
                voc_l += 1.05 * float(np.exp(-np.sum((ant_l - c) ** 2) * inv_2s2))
                voc_r += 1.05 * float(np.exp(-np.sum((ant_r - c) ** 2) * inv_2s2))

        voc_c = 0.5 * (voc_l + voc_r)

        # Short-range IR Leaf Thermometer (MLX90614 reads canopy within 1.55 m)
        delta_t = -0.35
        vis_micro = 0.05
        suspect_idx = None

        if nearest_idx is not None and nearest_d < 1.55:
            t_type = self.true_type[nearest_idx]
            if t_type == 2:      # Viral anomaly: stomatal heating + faint close-up spotting
                delta_t = 2.95 * float(np.exp(-0.5 * nearest_d ** 2))
                vis_micro = 0.32
            elif t_type == 1:    # Sun-heated healthy decoy: warm leaf, NO viral VOC!
                delta_t = 2.05 * float(np.exp(-0.5 * nearest_d ** 2))
                vis_micro = 0.10

            # Trigger Stop & Scan if unscanned and sensors notice abnormal VOC or thermal delta
            if self.scan_state[nearest_idx] == 0 and sim_time >= self.cooldown_until[nearest_idx]:
                if nearest_d < 1.35 and (voc_c > 0.28 or delta_t > 1.15):
                    suspect_idx = nearest_idx

        return float(np.clip(voc_l, 0, 1.5)), float(np.clip(voc_r, 0, 1.5)), float(delta_t), float(vis_micro), suspect_idx

    def append_to_mujoco_scene(self, scene: mujoco.MjvScene) -> None:
        rot_id = np.eye(3, dtype=np.float64).flatten()
        col_soil = np.array([0.32, 0.20, 0.11, 1.0])
        col_trunk = np.array([0.36, 0.22, 0.12, 1.0])
        col_tree = np.array([0.10, 0.36, 0.12, 1.0])
        col_green = np.array([0.14, 0.55, 0.18, 1.0])
        col_virus = np.array([0.95, 0.22, 0.15, 1.0])

        def add_g(gt, sz, ps, rg):
            if scene.ngeom >= scene.maxgeom:
                return
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], gt, np.asarray(sz, dtype=np.float64), np.asarray(ps, dtype=np.float64), rot_id, rg)
            scene.ngeom += 1

        for bc in self.bed_centers:
            add_g(mujoco.mjtGeom.mjGEOM_BOX, self.bed_half, bc, col_soil)
        for k in range(N_FOREST_TREES):
            tx, ty = self.tree_xy[k]; th = self.tree_h[k]; cr = self.tree_crown_r[k]
            add_g(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.16, th * 0.5, 0.0], [tx, ty, th * 0.5], col_trunk)
            add_g(mujoco.mjtGeom.mjGEOM_ELLIPSOID, [cr, cr, cr * 0.9], [tx, ty, th + cr * 0.4], col_tree)
        for i in range(self.n_plants):
            bx, by, bz = self.plant_base[i]; sh = self.plant_stem_h[i]; pr = self.plant_radii[i]
            add_g(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.05, sh * 0.5, 0.0], [bx, by, bz + sh * 0.5], col_trunk)
            c = col_virus if self.scan_state[i] == 3 else col_green
            add_g(mujoco.mjtGeom.mjGEOM_ELLIPSOID, [pr, pr, pr * 0.75], [bx, by, bz + sh + pr * 0.4], c)


# ==============================================================================
#  COMPOUND EYE OPTIC SENSORS (PURE RETINAL INPUTS FOR THE SNN)
# ==============================================================================

def extract_compound_eye_features(img_rgb: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    """
    Splits FPV camera into Left and Right Compound Eyes:
      - crop_L, crop_R: green crop foliage density (guides fly along garden rows)
      - obs_L, obs_R:   dark forest perimeter wall proximity (turns fly back before hitting trees)
    """
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, w, _ = img_rgb.shape
    mid = w // 2

    # Bright crop greens vs dark forest tree foliage/bark
    mask_crops = cv2.inRange(hsv, (35, 95, 95), (82, 255, 255))
    mask_dark_tree = cv2.inRange(hsv, (0, 20, 10), (180, 255, 78))

    roi_c = mask_crops[int(h * 0.35):, :]
    crop_l = float(np.mean(roi_c[:, :mid] > 0))
    crop_r = float(np.mean(roi_c[:, mid:] > 0))

    roi_o = mask_dark_tree[:int(h * 0.65), :]
    obs_l = float(np.mean(roi_o[:, :mid] > 0))
    obs_r = float(np.mean(roi_o[:, mid:] > 0))

    hud = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.line(hud, (mid, 0), (mid, h), (90, 90, 90), 1)
    cv2.drawMarker(hud, (mid, h // 2), (0, 220, 255), cv2.MARKER_CROSS, 14, 1)
    return crop_l, crop_r, obs_l, obs_r, hud


# ==============================================================================
#  PLASTIC DROSOPHILA SNN (1,934 NEURONS + REAL DOPAMINE-STDP SYNAPTIC WEIGHTS)
# ==============================================================================

class PlasticDrosophilaSNN:
    def __init__(self, npz_path: str) -> None:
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

        assigned = np.zeros(self.n, dtype=bool)
        assigned[np.concatenate([self.vis_left, self.vis_right, self.dn_left, self.dn_right, self.dopamine_idx])] = True
        self.central_idx = np.where(~assigned)[0].astype(np.int32)

        # Identify excitatory Central -> Descending synapses for Dopamine-STDP plasticity
        is_dn = np.zeros(self.n, dtype=bool)
        is_dn[self.dn_left] = True; is_dn[self.dn_right] = True
        srcs, dsts, edges = [], [], []
        for pre in self.central_idx:
            s, e = self.indptr[pre], self.indptr[pre + 1]
            if e > s:
                posts = self.indices[s:e]
                mask = is_dn[posts] & (self.w_q[s:e] > 0.0)
                if np.any(mask):
                    loc = np.where(mask)[0]
                    srcs.append(np.full(loc.size, pre, dtype=np.int32))
                    dsts.append(posts[loc])
                    edges.append(s + loc)

        self.p_src = np.concatenate(srcs)
        self.p_dst = np.concatenate(dsts)
        self.p_edge = np.concatenate(edges)
        self.w_plastic_init = self.w_q[self.p_edge].copy()
        self.elig = np.zeros(self.p_edge.size, dtype=np.float32)
        self.dw_pct = 0.0
        print(f"[SNN Plasticity] {self.p_edge.size:,} plastic Central->DN synapses enabled.")

        self.silenced_mask = np.zeros(self.n, dtype=bool)
        self.brain_enabled = self.vis_enabled = self.da_enabled = True
        self.glow = np.zeros(self.n, dtype=np.float32)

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
        self._burst_until = 0.0
        self.last_dn_l = self.last_dn_r = 0.0
        self.dn_polarity = 1.0
        self._calibrate()

    def _reset_lif(self) -> None:
        self.v.fill(-52.0); self.g.fill(0.0); self.refrac.fill(-100.0)
        self.rate_ewma.fill(0.0); self.ring.fill(0.0); self.ring_pos = 0; self.sim_time_ms = 0.0

    def _calibrate(self) -> None:
        to_hz = 1000.0 / BRAIN_DT_MS
        self._reset_lif()
        for _ in range(150): self._step_lif(160.0, 0.0, 10.0)
        l_d = float(np.sort(self.rate_ewma[self.dn_left])[-40:].mean() - np.sort(self.rate_ewma[self.dn_right])[-40:].mean()) * to_hz
        self._reset_lif()
        for _ in range(150): self._step_lif(0.0, 160.0, 10.0)
        r_d = float(np.sort(self.rate_ewma[self.dn_left])[-40:].mean() - np.sort(self.rate_ewma[self.dn_right])[-40:].mean()) * to_hz
        self.dn_polarity = 1.0 if (l_d >= r_d) else -1.0
        self._reset_lif(); self.glow.fill(0.0)

    def set_lesions(self, brain_on: bool, vis_on: bool, central_on: bool, da_on: bool, dn_on: bool) -> None:
        self.brain_enabled = brain_on
        self.vis_enabled = brain_on and vis_on
        self.da_enabled = brain_on and da_on
        self.silenced_mask[:] = False
        if not brain_on:
            self.silenced_mask[:] = True; return
        if not vis_on:
            self.silenced_mask[self.vis_left] = True; self.silenced_mask[self.vis_right] = True
        if not central_on: self.silenced_mask[self.central_idx] = True
        if not da_on: self.silenced_mask[self.dopamine_idx] = True
        if not dn_on:
            self.silenced_mask[self.dn_left] = True; self.silenced_mask[self.dn_right] = True

    def _step_lif(self, stim_l_hz: float, stim_r_hz: float, stim_da_hz: float) -> None:
        self.g += self.ring[self.ring_pos]
        self.ring[self.ring_pos] = 0.0
        for idx, rate in ((self.vis_left, stim_l_hz), (self.vis_right, stim_r_hz), (self.dopamine_idx, stim_da_hz)):
            if rate > 0.0 and idx.size > 0:
                hits = (self.rng.random(idx.size) < min(0.5, rate * BRAIN_DT_MS * 0.001)) & (~self.silenced_mask[idx])
                self.v[idx[hits]] += KICK_MV
        self.rate_ewma *= self.decay_r; self.g *= self.decay_g
        act = (self.sim_time_ms >= self.refrac) & (~self.silenced_mask)
        self.v[act] = -52.0 + (self.v[act] + 52.0) * self.decay_v + self.g[act] * (1.0 - self.decay_v)
        self.v[self.silenced_mask] = -52.0; self.g[self.silenced_mask] = 0.0; self.rate_ewma[self.silenced_mask] = 0.0

        spiked = np.where((self.v >= -45.0) & (~self.silenced_mask))[0]
        if spiked.size > 0:
            self.glow[spiked] = 1.0
            self.v[spiked] = -52.0; self.g[spiked] = 0.0; self.refrac[spiked] = self.sim_time_ms + 2.2
            self.rate_ewma[spiked] += (1.0 - self.decay_r)
            nxt = (self.ring_pos + 9) % 10
            for i in spiked:
                s, e = self.indptr[i], self.indptr[i + 1]
                if e > s: np.add.at(self.ring[nxt], self.indices[s:e], self.w_q[s:e])
        self.ring_pos = (self.ring_pos + 1) % 10
        self.sim_time_ms += BRAIN_DT_MS

    def step_neural_flight(
        self,
        crop_l: float, crop_r: float,
        obs_l: float, obs_r: float,
        voc_l: float, voc_r: float,
        is_scanning: bool,
        anomaly_pct: float,
        sim_time: float,
        out_of_bounds_turn: float
    ) -> tuple[float, float, str]:
        # 1. Dopamine Modulation (Driven purely by local ANFIS confirmation or burst)
        if not self.da_enabled:
            da_target, stim_da_hz = 0.0, 0.0
        elif sim_time < self._burst_until:
            da_target, stim_da_hz = 100.0, 145.0
        elif is_scanning:
            da_target = float(np.clip(20.0 + 0.8 * anomaly_pct, 20.0, 100.0))
            stim_da_hz = float(np.interp(anomaly_pct, [0, 100], [10.0, 120.0]))
        else:
            da_target, stim_da_hz = 15.0, 8.0
        self.dopamine += 0.18 * (da_target - self.dopamine)

        # 2. Pure Biological Sensory Coding (Optic Crop + Obstacle Repulsion + Stereo Olfaction)
        voc_c = 0.5 * (voc_l + voc_r)
        if is_scanning:
            stim_l_hz, stim_r_hz = 85.0, 45.0
            mode_str = f"SCANNING PLANT (ANFIS:{anomaly_pct:3.0f}%)"
        elif not self.vis_enabled:
            stim_l_hz, stim_r_hz = 55.0, 20.0
            mode_str = "VISION LESIONED (BLIND)"
        elif out_of_bounds_turn != 0.0:
            # Forest edge avoidance reflex
            stim_l_hz = 150.0 if out_of_bounds_turn > 0 else 20.0
            stim_r_hz = 20.0 if out_of_bounds_turn > 0 else 150.0
            mode_str = "AVOIDING FOREST BORDER"
        elif voc_c > 0.22:
            # Stereo Olfaction Chemotaxis: smell difference steers the fly brain!
            odiff = float(np.clip(voc_l - voc_r, -0.5, 0.5))
            stim_l_hz = float(np.clip(95.0 + 220.0 * odiff, 15.0, 200.0))
            stim_r_hz = float(np.clip(95.0 - 220.0 * odiff, 15.0, 200.0))
            mode_str = f"VOC CHEMOTAXIS (L:{voc_l:.2f} R:{voc_r:.2f})"
        else:
            # Natural compound-eye navigation between crop rows
            row_steer = (crop_l - crop_r) * 180.0 - (obs_l - obs_r) * 260.0
            # Gentle intrinsic serpentine curiosity sway
            sway = 14.0 * np.sin(sim_time * 0.65)
            stim_l_hz = float(np.clip(72.0 + row_steer + sway, 15.0, 165.0))
            stim_r_hz = float(np.clip(72.0 - row_steer - sway, 15.0, 165.0))
            mode_str = "NEURAL CROP PATROL"

        # 3. Propagate Spikes Through 1,934-Neuron Connectome
        for _ in range(BRAIN_STEPS_TICK):
            self._step_lif(stim_l_hz, stim_r_hz, stim_da_hz)

        # 4. 3-Factor Dopamine-Modulated STDP on Central -> DN Synapses
        to_hz = 1000.0 / BRAIN_DT_MS
        pre_r = self.rate_ewma[self.p_src] * to_hz
        post_r = self.rate_ewma[self.p_dst] * to_hz
        self.elig = 0.92 * self.elig + 0.08 * (pre_r * post_r) * 1e-4

        if self.da_enabled and self.dopamine > 35.0:
            da_mod = (self.dopamine - 30.0) / 70.0
            self.w_q[self.p_edge] = np.clip(
                self.w_q[self.p_edge] + 0.015 * da_mod * self.elig,
                0.5 * self.w_plastic_init,
                2.0 * self.w_plastic_init,
            )
        self.dw_pct = float(np.mean((self.w_q[self.p_edge] - self.w_plastic_init) / (self.w_plastic_init + 1e-6)) * 100.0)

        # 5. Motor Output Directly From SNN Firing Rates
        vis_l_hz = float(self.rate_ewma[self.vis_left].mean() * to_hz)
        vis_r_hz = float(self.rate_ewma[self.vis_right].mean() * to_hz)
        dn_l = float(np.sort(self.rate_ewma[self.dn_left])[-40:].mean() * to_hz)
        dn_r = float(np.sort(self.rate_ewma[self.dn_right])[-40:].mean() * to_hz)
        self.last_dn_l, self.last_dn_r = dn_l, dn_r

        dn_sum = dn_l + dn_r
        if not self.brain_enabled or dn_sum < 2.0:
            return 0.0, 0.0, f"BRAIN LESIONED (DN:{dn_sum:.1f}Hz)"

        pathway_gain = float(np.clip(dn_sum / 50.0, 0.0, 1.4))
        vis_steer = (vis_l_hz - vis_r_hz) / (vis_l_hz + vis_r_hz + 5.0)
        dn_ratio = (dn_l - dn_r) / (dn_sum + 5.0)
        yaw_rate = float(np.clip(pathway_gain * (3.0 * vis_steer + 4.5 * self.dn_polarity * dn_ratio), -3.2, 3.2))

        if is_scanning:
            fwd_acc = 0.0  # Hover over plant while sensors verify
        elif voc_c > 0.22:
            fwd_acc = float(np.clip(2.4 * pathway_gain, 1.0, 3.6))
        else:
            fwd_acc = float(np.clip(1.9 * pathway_gain, 0.8, 3.2))

        return fwd_acc, yaw_rate, mode_str

    def confirm_virus_reward(self, sim_time: float) -> None:
        self.dopamine = 100.0
        self._burst_until = sim_time + 1.5


# ==============================================================================
#  FLIGHT STABILIZER (ATTITUDE, ALTITUDE & HOVER BRAKING)
# ==============================================================================

class QuadStabilizer:
    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, body_id: int) -> None:
        self.m, self.d, self.body_id = m, d, body_id
        self.mass = float(np.sum(m.body_mass))
        self.g = abs(float(m.opt.gravity[2]))
        self.hover_thrust = self.mass * self.g

    def apply(self, fwd_acc: float, target_yaw_rate: float, hover_pos: np.ndarray | None = None) -> None:
        pos, vel, omega_body = self.d.qpos[0:3], self.d.qvel[0:3], self.d.qvel[3:6]
        R = self.d.xmat[self.body_id].reshape(3, 3)
        omega_w = R @ omega_body
        x_b, y_b, z_b = R[:, 0], R[:, 1], R[:, 2]

        if hover_pos is not None:
            # Tight hover over scanned plant
            a_horiz = 3.5 * (hover_pos[:2] - pos[:2]) - 4.2 * vel[:2]
        else:
            v_fwd = float(np.dot(vel[:2], x_b[:2])) * x_b[:2]
            v_lat = float(np.dot(vel[:2], y_b[:2])) * y_b[:2]
            a_horiz = fwd_acc * x_b[:2] - 1.4 * v_fwd - 3.8 * v_lat

        mag_h = float(np.linalg.norm(a_horiz))
        if mag_h > 8.0:
            a_horiz *= (8.0 / mag_h)

        a_z = self.g + 10.0 * (CRUISE_ALT - pos[2]) - 6.0 * vel[2]
        F_des = self.mass * np.array([a_horiz[0], a_horiz[1], max(0.5, a_z)], dtype=np.float64)
        thrust = float(np.clip(np.dot(F_des, z_b), 0.0, self.hover_thrust * 2.5))

        z_des = F_des / (np.linalg.norm(F_des) + 1e-6)
        e_rot = np.cross(z_b, z_des)
        omega_yaw = float(np.dot(omega_w, z_b))
        tau_world = np.clip(20.0 * e_rot - 4.4 * (omega_w - omega_yaw * z_b) + 0.8 * (target_yaw_rate - omega_yaw) * z_b, -2.5, 2.5)
        self.d.xfrc_applied[self.body_id, 0:3] = thrust * z_b
        self.d.xfrc_applied[self.body_id, 3:6] = tau_world


# ==============================================================================
#  HTTP / SSE SERVER
# ==============================================================================

class SharedState:
    def __init__(self, garden: BlindAgroGarden, brain: PlasticDrosophilaSNN) -> None:
        self.lock = threading.Lock()
        self.init_payload = self._build_init(garden, brain)
        self.latest_json = ""
        self.lesions = {"brain_all": True, "vision": True, "central": True, "dopamine": True, "dn": True}
        self.reset_requested = False

    def _build_init(self, garden: BlindAgroGarden, brain: PlasticDrosophilaSNN) -> str:
        beds = [{"x": float(bc[0]), "y": float(bc[1]), "z": float(bc[2]), "hx": float(garden.bed_half[0]), "hy": float(garden.bed_half[1]), "hz": float(garden.bed_half[2])} for bc in garden.bed_centers]
        trees = [{"x": float(garden.tree_xy[k, 0]), "y": float(garden.tree_xy[k, 1]), "h": float(garden.tree_h[k]), "r": float(garden.tree_crown_r[k])} for k in range(N_FOREST_TREES)]
        plants = [{"x": float(garden.plant_base[i, 0]), "y": float(garden.plant_base[i, 1]), "sh": float(garden.plant_stem_h[i]), "pr": float(garden.plant_radii[i]), "true_type": int(garden.true_type[i])} for i in range(garden.n_plants)]
        grp = np.full(brain.n, 4, dtype=np.int32)
        grp[brain.vis_left] = 0; grp[brain.vis_right] = 0
        grp[brain.central_idx] = 1; grp[brain.dopamine_idx] = 2
        grp[brain.dn_left] = 3; grp[brain.dn_right] = 3
        return json.dumps({"beds": beds, "trees": trees, "plants": plants, "brain": {"pos": np.round(brain.pos3d, 1).tolist(), "grp": grp.tolist()}})


STATE: SharedState | None = None


class GCSHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args): return

    def do_GET(self):
        if self.path == "/":
            with open(HTML_PATH, "rb") as f: body = f.read()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path == "/init":
            body = STATE.init_payload.encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path == "/events":
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "keep-alive"); self.end_headers()
            try:
                while True:
                    with STATE.lock: payload = STATE.latest_json
                    if payload:
                        self.wfile.write(f"data: {payload}\n\n".encode("utf-8")); self.wfile.flush()
                    time.sleep(0.033)
            except (BrokenPipeError, ConnectionResetError, OSError): pass
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/cmd":
            cmd = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            with STATE.lock:
                if cmd.get("action") == "reset": STATE.reset_requested = True
                elif cmd.get("action") == "lesions": STATE.lesions.update(cmd["lesions"])
            self.send_response(200); self.end_headers()
        else:
            self.send_error(404)


class ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True; daemon_threads = True


# ==============================================================================
#  MAIN LOOP
# ==============================================================================

def main() -> None:
    global STATE
    rng = np.random.default_rng(707)

    mj_model = mujoco.MjModel.from_xml_path(XML_PATH)
    for gid in range(mj_model.ngeom):
        if mj_model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            mj_model.geom_matid[gid] = -1; mj_model.geom_rgba[gid] = [0.14, 0.30, 0.11, 1.0]

    cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "fpv_cam")
    if cam_id >= 0:
        q_tilt = np.array([np.cos(np.radians(-7.0)), np.sin(np.radians(-7.0)), 0.0, 0.0])
        nq = np.zeros(4); mujoco.mju_mulQuat(nq, mj_model.cam_quat[cam_id], q_tilt); mj_model.cam_quat[cam_id] = nq

    mj_data = mujoco.MjData(mj_model)
    drone_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "drone")
    root_joint_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    if root_joint_id >= 0:
        adr = mj_model.jnt_qposadr[root_joint_id]
        mj_data.qpos[adr:adr + 3] = [0.0, 0.0, CRUISE_ALT]
    mujoco.mj_forward(mj_model, mj_data)

    garden       = BlindAgroGarden(rng)
    fuzzy_engine = PlantFuzzyEngine(ANFIS_JSON_PATH)
    brain        = PlasticDrosophilaSNN(NPZ_PATH)
    stabilizer   = QuadStabilizer(mj_model, mj_data, drone_body_id)
    renderer     = mujoco.Renderer(mj_model, CAM_HEIGHT, CAM_WIDTH)

    STATE = SharedState(garden, brain)
    server = ReusableServer(("127.0.0.1", PORT), GCSHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{PORT}/"
    print(f"\n[FlyLab Pro] Live Blind-Search SNN + STDP GCS: {url}\n")
    webbrowser.open(url)

    timestep = mj_model.opt.timestep
    sim_time, step_idx = 0.0, 0
    fwd_acc, yaw_rate = 1.0, 0.0
    scanning_idx: int | None = None
    scan_until = 0.0
    scan_samples: list[tuple[float, float, float]] = []
    confirmed_cnt, rejected_cnt, scanned_cnt = 0, 0, 0
    confirmed_banner_until = 0.0
    last_push = 0.0

    try:
        while True:
            t0 = time.perf_counter()

            if step_idx % VISION_INTERVAL == 0:
                with STATE.lock:
                    ls = dict(STATE.lesions); do_reset = STATE.reset_requested; STATE.reset_requested = False

                if do_reset and root_joint_id >= 0:
                    adr = mj_model.jnt_qposadr[root_joint_id]
                    mj_data.qpos[adr:adr + 3] = [0.0, 0.0, CRUISE_ALT]
                    mj_data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
                    mj_data.qvel[:] = 0.0; mj_data.xfrc_applied[:] = 0.0; mujoco.mj_forward(mj_model, mj_data)
                    scanning_idx = None; garden.scan_state[:] = 0; garden.cooldown_until[:] = 0.0
                    confirmed_cnt = rejected_cnt = scanned_cnt = 0

                brain.set_lesions(ls["brain_all"], ls["vision"], ls["central"], ls["dopamine"], ls["dn"])

                renderer.update_scene(mj_data, camera="fpv_cam")
                garden.append_to_mujoco_scene(renderer.scene)
                rgb_frame = renderer.render()
                crop_l, crop_r, obs_l, obs_r, hud_frame = extract_compound_eye_features(rgb_frame)

                drone_pos = mj_data.qpos[0:3].copy()
                R_mat = mj_data.xmat[drone_body_id].reshape(3, 3)
                voc_l, voc_r, delta_t, vis_micro, suspect_idx = garden.sense_local(drone_pos, R_mat[:, 1], sim_time)
                voc_c = 0.5 * (voc_l + voc_r)
                anomaly_pct = fuzzy_engine.evaluate(voc_c, delta_t, vis_micro)

                # Start scanning when close to a suspect plant
                if scanning_idx is None and suspect_idx is not None:
                    scanning_idx = suspect_idx
                    garden.scan_state[scanning_idx] = 1
                    scan_until = sim_time + SCAN_TIME_S
                    scan_samples.clear()

                # Collect samples while hovering & finalize ANFIS decision
                if scanning_idx is not None:
                    scan_samples.append((voc_c, delta_t, vis_micro))
                    if sim_time >= scan_until:
                        arr = np.mean(scan_samples, axis=0)
                        final_score = fuzzy_engine.evaluate(float(arr[0]), float(arr[1]), float(arr[2]))
                        scanned_cnt += 1
                        if final_score >= 58.0:
                            garden.scan_state[scanning_idx] = 3  # Confirmed Virus
                            confirmed_cnt += 1
                            brain.confirm_virus_reward(sim_time)
                            confirmed_banner_until = sim_time + 1.5
                            print(f"[CONFIRMED VIRUS] Plant #{scanning_idx} | ANFIS={final_score:.1f}% | ΔW={brain.dw_pct:+.2f}%")
                        else:
                            garden.scan_state[scanning_idx] = 2  # False alarm rejected!
                            rejected_cnt += 1
                            print(f"[FALSE ALARM REJECTED] Plant #{scanning_idx} | ANFIS={final_score:.1f}% (Warm leaf, no VOC)")
                        garden.cooldown_until[scanning_idx] = sim_time + 22.0
                        scanning_idx = None

                # Forest perimeter safety reflex (only if near outer tree ring)
                r_xy = float(np.linalg.norm(drone_pos[:2]))
                oob_turn = 0.0
                if r_xy > 8.2:
                    to_center = np.arctan2(-drone_pos[1], -drone_pos[0])
                    yaw_now = np.arctan2(R_mat[1, 0], R_mat[0, 0])
                    err_c = (to_center - yaw_now + np.pi) % (2 * np.pi) - np.pi
                    oob_turn = 1.0 if err_c > 0 else -1.0

                fwd_acc, yaw_rate, mode_str = brain.step_neural_flight(
                    crop_l, crop_r, obs_l, obs_r, voc_l, voc_r,
                    is_scanning=(scanning_idx is not None),
                    anomaly_pct=anomaly_pct,
                    sim_time=sim_time,
                    out_of_bounds_turn=oob_turn,
                )
                if sim_time < confirmed_banner_until:
                    mode_str = "VIRUS CONFIRMED! (STDP WEIGHTS UPDATED)"

                now = time.perf_counter()
                if now - last_push >= 0.032:
                    last_push = now
                    _, jpg = cv2.imencode(".jpg", hud_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                    spikes = np.where(brain.glow > 0.30)[0].tolist()
                    brain.glow *= 0.72

                    packet = json.dumps({
                        "t": round(sim_time, 2),
                        "drone": {"pos": np.round(drone_pos, 3).tolist(), "mat": np.round(R_mat, 4).tolist()},
                        "plant_states": garden.scan_state.tolist(),
                        "spikes": spikes,
                        "fpv": base64.b64encode(jpg.tobytes()).decode("ascii"),
                        "neuro": {
                            "anomaly": round(anomaly_pct, 1),
                            "dopamine": round(brain.dopamine, 1),
                            "dn_l": round(brain.last_dn_l, 1),
                            "dn_r": round(brain.last_dn_r, 1),
                            "voc": round(voc_c, 2),
                            "dt": round(delta_t, 1),
                            "mode": mode_str,
                            "scanned": scanned_cnt,
                            "confirmed": confirmed_cnt,
                            "rejected": rejected_cnt,
                            "dw_pct": round(brain.dw_pct, 2),
                        },
                    })
                    with STATE.lock: STATE.latest_json = packet

            hover_target = garden.canopy_pos(scanning_idx) if scanning_idx is not None else None
            stabilizer.apply(fwd_acc, yaw_rate, hover_pos=hover_target)

            mujoco.mj_step(mj_model, mj_data)
            sim_time += timestep
            step_idx += 1

            elapsed = time.perf_counter() - t0
            if elapsed < timestep:
                time.sleep(timestep - elapsed)

    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()