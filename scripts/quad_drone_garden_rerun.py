# -*- coding: utf-8 -*-
"""
scripts/quad_drone_garden_rerun.py -- FlyLab Agro-Drosophila en Environnement Jardin & Forêt 3D
- Sol pelouse & 4 sillons de terre brune cultivée
- 16 arbres de forêt en bordure + 24 arbustes agricoles
- Détection de chlorose virale (feuillage jaune-doré) + COV + ΔT -> ANFIS -> Dopamine -> SNN
"""

from __future__ import annotations

import json
import os
import time
import cv2
import numpy as np
import mujoco
import rerun as rr
import rerun.blueprint as rrb

# ==============================================================================
#  CONFIGURATION JARDIN & DRONE
# ==============================================================================

ROOT             = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
XML_PATH         = os.path.join(ROOT, "data", "drone", "quad.xml")
NPZ_PATH         = os.path.join(ROOT, "esp32", "fly_brain_esp32.npz")
ANFIS_JSON_PATH  = os.path.join(ROOT, "esp32", "fuzzy_tuned_params.json")

CAM_WIDTH        = 320
CAM_HEIGHT       = 240
VISION_INTERVAL  = 3

# Dimensions du Jardin / Verger
N_ROWS           = 4
PLANTS_PER_ROW   = 6
N_INFECTED       = 4
N_FOREST_TREES   = 16
CRUISE_ALT       = 1.65
ALT_MIN          = 1.05
ALT_MAX          = 2.60

# Panaches de Gaz (COV)
PUFFS_PER_INFECTED = 10
WIND_VEC         = np.array([0.25, 0.12, 0.70], dtype=np.float64)
PLUME_SIGMA      = 4.2

# Vision & Inspection
CENTER_TOL_X     = 0.35
CENTER_TOL_Y     = 0.42
CATCH_AREA_PX    = 1350
INSPECT_TIME_S   = 3.5

# Stabilisateur Quadrotor
MAX_TILT_ACC     = 8.5
KP_ATT           = 20.0
KD_ATT           = 4.4
KP_ALT           = 10.0
KD_ALT           = 6.0

# Cerveau SNN LIF (1,934 neurones)
BRAIN_DT_MS      = 0.2
BRAIN_STEPS_TICK = 25
KICK_MV          = 68.75
W_SYN            = 0.275
DOPAMINE_BURST_S = 1.2
DOPAMINE_MAX     = 100.0

# Caméra inclinée de 12° vers le bas pour mieux voir les cultures
_pitch = np.radians(12.0)
_R_PITCH = np.array([
    [np.cos(_pitch), 0.0, np.sin(_pitch)],
    [0.0, 1.0, 0.0],
    [-np.sin(_pitch), 0.0, np.cos(_pitch)],
], dtype=np.float32)
_R_CAM_BASE = np.array([
    [0.0,  0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
], dtype=np.float32)
R_CAM_FROM_BODY = _R_PITCH @ _R_CAM_BASE


# ==============================================================================
#  MOTEUR FLOU ANFIS / SUGENO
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
                print("[FuzzyEngine] Paramètres ANFIS optimisés chargés.")
            except Exception:
                pass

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

        v_t = [self._trapmf_left(voc, 0.15, 0.35), self._trimf(voc, 0.25, 0.50, 0.75), self._trapmf_right(voc, 0.65, 0.85)]
        dt_t = [self._trapmf_left(delta_t, 0.0, 0.8), self._trimf(delta_t, 0.5, 1.8, 3.0), self._trapmf_right(delta_t, 2.5, 4.0)]
        vis_t = [self._trapmf_left(vis, 0.15, 0.35), self._trimf(vis, 0.30, 0.55, 0.75), self._trapmf_right(vis, 0.65, 0.85)]
        rule_cons = [
            [[5, 35, 85], [35, 45, 85], [40, 70, 95]],
            [[35, 45, 85], [60, 75, 95], [70, 85, 98]],
            [[45, 75, 95], [75, 90, 98], [85, 95, 100]],
        ]
        num, den = 0.0, 0.0
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    w = v_t[i] * dt_t[j] * vis_t[k]
                    num += w * rule_cons[i][j][k]
                    den += w
        return float(np.clip(num / max(den, 1e-5), 0.0, 100.0))


# ==============================================================================
#  JARDIN AGRICOLE & BORDURE DE FORÊT (MUJOCO + RERUN)
# ==============================================================================

class AgroGardenField:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

        # 4 rangées de terre cultivée
        self.row_ys = np.array([-5.4, -1.8, 1.8, 5.4], dtype=np.float64)
        self.bed_centers = np.column_stack([np.zeros(N_ROWS), self.row_ys, np.full(N_ROWS, 0.08)])
        self.bed_half = np.array([7.5, 0.55, 0.08], dtype=np.float64)

        # 24 arbustes/plantes alignés le long des 4 rangées
        xs = np.linspace(-6.2, 6.2, PLANTS_PER_ROW)
        plant_pos = []
        for y in self.row_ys:
            for x in xs:
                jx = rng.uniform(-0.22, 0.22)
                jy = rng.uniform(-0.15, 0.15)
                plant_pos.append([x + jx, y + jy, 0.16])
        self.plant_base = np.array(plant_pos, dtype=np.float64)
        self.n_plants = len(self.plant_base)
        self.plant_radii = rng.uniform(0.36, 0.48, self.n_plants)
        self.plant_stem_h = rng.uniform(0.55, 0.85, self.n_plants)

        # 4 plantes malades (chlorose jaune-doré)
        self.infected = np.zeros(self.n_plants, dtype=bool)
        inf_idx = rng.choice(self.n_plants, size=N_INFECTED, replace=False)
        self.infected[inf_idx] = True

        # 16 arbres de forêt autour de la parcelle
        angles = np.linspace(0, 2 * np.pi, N_FOREST_TREES, endpoint=False) + rng.uniform(-0.1, 0.1, N_FOREST_TREES)
        radii = rng.uniform(10.2, 12.6, N_FOREST_TREES)
        self.tree_xy = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
        self.tree_h = rng.uniform(2.6, 4.0, N_FOREST_TREES)
        self.tree_crown_r = rng.uniform(0.95, 1.45, N_FOREST_TREES)

    def get_infected_indices(self) -> np.ndarray:
        return np.where(self.infected)[0]

    def get_canopy_center(self, idx: int) -> np.ndarray:
        b = self.plant_base[idx]
        return np.array([b[0], b[1], b[2] + self.plant_stem_h[idx] + self.plant_radii[idx] * 0.55], dtype=np.float64)

    def cure_and_relocate(self, idx: int) -> None:
        """Soigne la plante inspectée et simule une nouvelle anomalie ailleurs"""
        self.infected[idx] = False
        healthy = np.where(~self.infected)[0]
        if healthy.size > 0:
            new_idx = int(self.rng.choice(healthy))
            self.infected[new_idx] = True

    def find_front_infected(self, drone_pos: np.ndarray, drone_forward: np.ndarray) -> int | None:
        best_idx, best_dist = None, np.inf
        for i in self.get_infected_indices():
            center = self.get_canopy_center(int(i))
            delta = center - drone_pos
            dist = float(np.linalg.norm(delta))
            if dist > 2.6:
                continue
            cos_a = float(np.dot(delta / max(dist, 1e-6), drone_forward))
            if cos_a > 0.45 and dist < best_dist:
                best_dist, best_idx = dist, int(i)
        return best_idx

    def append_to_mujoco_scene(self, scene: mujoco.MjvScene) -> None:
        rot_id = np.eye(3, dtype=np.float64).flatten()
        col_soil = np.array([0.32, 0.20, 0.11, 1.0], dtype=np.float64)
        col_trunk = np.array([0.36, 0.22, 0.12, 1.0], dtype=np.float64)
        col_tree_leaf = np.array([0.10, 0.36, 0.12, 1.0], dtype=np.float64)
        col_healthy = np.array([0.14, 0.55, 0.18, 1.0], dtype=np.float64)
        col_infected = np.array([1.00, 0.78, 0.04, 1.0], dtype=np.float64)  # Chlorose jaune vif !

        def add_geom(gtype, size, pos, rgba):
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, gtype, np.asarray(size, dtype=np.float64), np.asarray(pos, dtype=np.float64), rot_id, rgba)
            scene.ngeom += 1

        # 1. Sillons de terre brune
        for bc in self.bed_centers:
            add_geom(mujoco.mjtGeom.mjGEOM_BOX, self.bed_half, bc, col_soil)

        # 2. Arbres de forêt en bordure
        for k in range(N_FOREST_TREES):
            tx, ty = self.tree_xy[k]
            th = self.tree_h[k]
            cr = self.tree_crown_r[k]
            add_geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.16, th * 0.5, 0.0], [tx, ty, th * 0.5], col_trunk)
            add_geom(mujoco.mjtGeom.mjGEOM_ELLIPSOID, [cr, cr, cr * 0.9], [tx, ty, th + cr * 0.4], col_tree_leaf)

        # 3. Plantes agricoles
        for i in range(self.n_plants):
            bx, by, bz = self.plant_base[i]
            sh = self.plant_stem_h[i]
            pr = self.plant_radii[i]
            add_geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.05, sh * 0.5, 0.0], [bx, by, bz + sh * 0.5], col_trunk)
            c_leaf = col_infected if self.infected[i] else col_healthy
            add_geom(mujoco.mjtGeom.mjGEOM_ELLIPSOID, [pr, pr, pr * 0.75], [bx, by, bz + sh + pr * 0.4], c_leaf)

    def log_static_garden_to_rerun(self) -> None:
        # Pelouse de fond + sillons de terre
        rr.log("world/garden/meadow", rr.Boxes3D(centers=[[0.0, 0.0, -0.05]], half_sizes=[[16.0, 16.0, 0.05]], colors=[[36, 84, 30]], fill_mode="solid"), static=True)
        rr.log("world/garden/soil_beds", rr.Boxes3D(centers=self.bed_centers.astype(np.float32), half_sizes=np.tile(self.bed_half.astype(np.float32), (N_ROWS, 1)), colors=[[92, 58, 32]] * N_ROWS, fill_mode="solid"), static=True)

        # Arbres de forêt
        trunk_c = np.column_stack([self.tree_xy, self.tree_h * 0.5]).astype(np.float32)
        rr.log("world/garden/forest_trunks", rr.Cylinders3D(centers=trunk_c, lengths=self.tree_h.astype(np.float32), radii=np.full(N_FOREST_TREES, 0.16, dtype=np.float32), colors=[[100, 62, 34]] * N_FOREST_TREES, fill_mode="solid"), static=True)

        crown_c = np.column_stack([self.tree_xy, self.tree_h + self.tree_crown_r * 0.45]).astype(np.float32)
        crown_hs = np.column_stack([self.tree_crown_r, self.tree_crown_r, self.tree_crown_r * 0.95]).astype(np.float32)
        rr.log("world/garden/forest_canopy", rr.Ellipsoids3D(centers=crown_c, half_sizes=crown_hs, colors=[[26, 98, 34]] * N_FOREST_TREES, fill_mode="solid"), static=True)

        # Tiges des plantes
        stem_c = (self.plant_base + np.column_stack([np.zeros(self.n_plants), np.zeros(self.n_plants), self.plant_stem_h * 0.5])).astype(np.float32)
        rr.log("world/garden/plant_stems", rr.Cylinders3D(centers=stem_c, lengths=self.plant_stem_h.astype(np.float32), radii=np.full(self.n_plants, 0.05, dtype=np.float32), colors=[[88, 56, 30]] * self.n_plants, fill_mode="solid"), static=True)

    def log_dynamic_plants_to_rerun(self) -> None:
        centers = np.array([self.get_canopy_center(i) for i in range(self.n_plants)], dtype=np.float32)
        hs = np.column_stack([self.plant_radii, self.plant_radii, self.plant_radii * 0.78]).astype(np.float32)
        cols = np.array([[255, 200, 12] if self.infected[i] else [38, 145, 50] for i in range(self.n_plants)], dtype=np.uint8)
        labels = ["ANOMALIE VIRUS" if self.infected[i] else "" for i in range(self.n_plants)]
        rr.log("world/garden/plants", rr.Ellipsoids3D(centers=centers, half_sizes=hs, colors=cols, labels=labels, show_labels=True, fill_mode="solid"))


# ==============================================================================
#  PANACHES GAZEUX DES PLANTES INFECTÉES (COV)
# ==============================================================================

class GardenGasSystem:
    def __init__(self, garden: AgroGardenField, rng: np.random.Generator) -> None:
        self.garden = garden
        self.rng = rng
        self.n_puffs = N_INFECTED * PUFFS_PER_INFECTED
        self.life_max = 2.0
        self.age = rng.uniform(0.0, self.life_max, self.n_puffs)
        self.pos = np.zeros((self.n_puffs, 3), dtype=np.float64)
        self.vel = np.zeros((self.n_puffs, 3), dtype=np.float64)
        for p in range(self.n_puffs):
            self._reset_puff(p, random_height=True)

    def _reset_puff(self, p_idx: int, random_height: bool = False) -> None:
        inf = self.garden.get_infected_indices()
        if inf.size == 0:
            return
        c_idx = int(inf[(p_idx // PUFFS_PER_INFECTED) % inf.size])
        base = self.garden.get_canopy_center(c_idx)
        jitter = self.rng.normal(0.0, 0.20, 3)
        jitter[2] = abs(jitter[2]) + 0.15
        if random_height:
            jitter += WIND_VEC * self.age[p_idx]
        self.pos[p_idx] = base + jitter
        self.vel[p_idx] = WIND_VEC + self.rng.normal(0.0, 0.10, 3)

    def step(self, dt: float) -> None:
        self.age += dt
        self.pos += self.vel * dt
        for p in np.where(self.age >= self.life_max)[0]:
            self.age[p] = 0.0
            self._reset_puff(int(p), random_height=False)

    def sense(self, drone_pos: np.ndarray) -> tuple[float, float]:
        voc_sick = 0.0
        inv_2s2 = 1.0 / (2.0 * PLUME_SIGMA * PLUME_SIGMA)
        for idx in self.garden.get_infected_indices():
            c = self.garden.get_canopy_center(int(idx)) + WIND_VEC * 0.5
            d2 = float(np.sum((drone_pos - c) ** 2))
            voc_sick += float(np.exp(-d2 * inv_2s2))
        return float(np.clip(voc_sick, 0.0, 1.5)), 0.10

    def append_to_mujoco_scene(self, scene: mujoco.MjvScene) -> None:
        rot_id = np.eye(3, dtype=np.float64).flatten()
        for p in range(self.n_puffs):
            if scene.ngeom >= scene.maxgeom:
                break
            frac = float(np.clip(self.age[p] / self.life_max, 0.0, 1.0))
            alpha = 0.42 * (1.0 - frac)
            if alpha <= 0.03:
                continue
            r = 0.05 + 0.12 * frac
            rgba = np.array([1.0, 0.85, 0.15, alpha], dtype=np.float64)
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]), self.pos[p], rot_id, rgba)
            scene.ngeom += 1


# ==============================================================================
#  VISION CHLOROSE JAUNE-DORÉ (IGNORE HERBE, ARBRES VERTS ET TERRE BRUNE)
# ==============================================================================

class VisionTarget:
    def __init__(self, locked: bool, is_centered: bool = False, err_x: float = 0.0, err_y: float = 0.0, area: float = 0.0, is_anomaly: bool = False) -> None:
        self.locked = locked
        self.is_centered = is_centered
        self.err_x = err_x
        self.err_y = err_y
        self.area = area
        self.is_anomaly = is_anomaly


class GardenVisionSystem:
    def __init__(self, width: int = CAM_WIDTH, height: int = CAM_HEIGHT) -> None:
        self.w, self.h = width, height
        self.filtered_err_x = 0.0
        self.was_locked = False
        self.prev_cx: float | None = None
        self.prev_cy: float | None = None

    def detect(self, img_rgb: np.ndarray) -> tuple[VisionTarget, np.ndarray]:
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

        # Détecte uniquement le jaune-doré chlorotique vif (ignore terre sombre & verdure)
        mask_chlorosis = cv2.inRange(hsv, (16, 145, 140), (33, 255, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask_chlorosis = cv2.morphologyEx(mask_chlorosis, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask_chlorosis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hud_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        cv2.rectangle(hud_bgr, (int(self.w * 0.5 * (1 - CENTER_TOL_X)), int(self.h * 0.5 * (1 - CENTER_TOL_Y))),
                               (int(self.w * 0.5 * (1 + CENTER_TOL_X)), int(self.h * 0.5 * (1 + CENTER_TOL_Y))), (180, 180, 180), 1)

        best = None
        best_score = -1.0
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < 20.0:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
            err_c = abs((cx - self.w * 0.5) / (self.w * 0.5))
            score = area / (1.0 + 0.8 * err_c)
            if self.prev_cx is not None and np.hypot(cx - self.prev_cx, cy - self.prev_cy) < 45.0:
                score *= 2.5
            if score > best_score:
                best_score = score
                best = (c, area, cx, cy)

        if best is None:
            self.was_locked = False
            self.prev_cx = self.prev_cy = None
            return VisionTarget(locked=False), hud_bgr

        chosen, area, cx, cy = best
        self.prev_cx, self.prev_cy = cx, cy
        raw_err_x = (cx - (self.w / 2.0)) / (self.w / 2.0)
        err_y = (cy - (self.h / 2.0)) / (self.h / 2.0)

        self.filtered_err_x = raw_err_x if not self.was_locked else (0.35 * self.filtered_err_x + 0.65 * raw_err_x)
        self.was_locked = True
        err_x = self.filtered_err_x

        is_centered = (abs(err_x) <= CENTER_TOL_X) and (abs(err_y) <= CENTER_TOL_Y)
        x, y, w, h = cv2.boundingRect(chosen)
        cv2.rectangle(hud_bgr, (x, y), (x + w, y + h), (0, 220, 255), 2)
        cv2.drawMarker(hud_bgr, (int(cx), int(cy)), (0, 220, 255), cv2.MARKER_CROSS, 14, 2)

        return VisionTarget(locked=True, is_centered=is_centered, err_x=err_x, err_y=err_y, area=area, is_anomaly=True), hud_bgr


# ==============================================================================
#  CERVEAU SNN (1,934 NEURONES) + STABILISATEUR
# ==============================================================================

class NeuralDroneBrain:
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
        self.anomalies_inspected = 0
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

    def decide(self, target: VisionTarget, sim_time: float, is_inspecting: bool, inspect_rem: float, anomaly_pct: float) -> tuple[float, float, float, str]:
        if not self.da_enabled:
            da_target, stim_da_hz = 0.0, 0.0
        elif is_inspecting or sim_time < self._burst_until:
            da_target, stim_da_hz = 100.0, 130.0
        elif target.locked:
            da_target = float(np.clip(22.0 + 0.80 * anomaly_pct, 22.0, 100.0))
            stim_da_hz = float(np.interp(anomaly_pct, [0.0, 100.0], [12.0, 120.0]))
        else:
            da_target, stim_da_hz = 15.0, 8.0
        self.dopamine += 0.15 * (da_target - self.dopamine)

        if is_inspecting:
            stim_l_hz, stim_r_hz = 90.0, 45.0
        elif not target.locked or not self.vis_enabled:
            # Patrouille douce au-dessus du jardin vert (courbe ample)
            stim_l_hz, stim_r_hz = 70.0, 40.0
        else:
            err = target.err_x
            stim_l_hz = float(np.clip(105.0 - 115.0 * err, 5.0, 210.0))
            stim_r_hz = float(np.clip(105.0 + 115.0 * err, 5.0, 210.0))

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
            return 0.0, 0.0, 0.0, f"BRAIN LESIONED (DN:{dn_sum:3.1f}Hz)"

        pathway_gain = float(np.clip(dn_sum / 50.0, 0.0, 1.4))
        vis_steer = (vis_l_hz - vis_r_hz) / (vis_l_hz + vis_r_hz + 5.0)
        dn_ratio = (dn_l - dn_r) / (dn_sum + 5.0)
        yaw_rate = float(np.clip(pathway_gain * (3.2 * vis_steer + 4.5 * self.dn_polarity * dn_ratio), -3.4, 3.4))
        alt_delta = -1.2 * target.err_y if (target.locked and self.vis_enabled) else 0.0

        if is_inspecting:
            fwd_acc = 0.0
            mode_str = f"INSPECTING VIRUS [{inspect_rem:3.1f}s] (DA:{self.dopamine:3.0f}%)"
        elif not target.locked or not self.vis_enabled:
            # Survole les rangées saines à allure modérée pour couvrir tout le jardin
            fwd_acc = 1.4 * pathway_gain
            mode_str = f"GARDEN PATROL OVER CROPS (DN:{dn_sum:3.0f}Hz)"
        else:
            da_boost = 0.70 + 0.55 * (self.dopamine / 100.0)
            if abs(target.err_x) > 0.45:
                fwd_acc = 0.8 * pathway_gain
                mode_str = f"TURNING TO INFECTED PLANT (err={target.err_x:+.2f})"
            else:
                align = float(np.clip(1.0 - 0.6 * abs(target.err_x), 0.55, 1.0))
                fwd_acc = float(np.clip(5.2 * pathway_gain * da_boost * align, 2.0, 7.2))
                mode_str = f"ATTACKING CHLOROSIS! (Fuzzy:{anomaly_pct:3.0f}% | DA:{self.dopamine:3.0f}%)"

        return fwd_acc, yaw_rate, alt_delta, mode_str

    def trigger_reward(self, sim_time: float) -> None:
        self.anomalies_inspected += 1
        self.dopamine = 100.0
        self._burst_until = sim_time + DOPAMINE_BURST_S


class QuadStabilizer:
    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, body_id: int) -> None:
        self.m, self.d, self.body_id = m, d, body_id
        self.mass = float(np.sum(m.body_mass))
        self.g = abs(float(m.opt.gravity[2]))
        self.hover_thrust = self.mass * self.g
        self.target_alt = CRUISE_ALT

    def apply(self, fwd_acc: float, target_yaw_rate: float, alt_delta: float, searching: bool) -> None:
        pos, vel, omega_body = self.d.qpos[0:3], self.d.qvel[0:3], self.d.qvel[3:6]
        R = self.d.xmat[self.body_id].reshape(3, 3)
        omega_w = R @ omega_body
        x_b, y_b, z_b = R[:, 0], R[:, 1], R[:, 2]

        if searching:
            self.target_alt = CRUISE_ALT
            r_xy = float(np.linalg.norm(pos[:2]))
            center_pull = (-0.55 * pos[:2]) if r_xy > 7.2 else np.zeros(2)
        else:
            self.target_alt = float(np.clip(pos[2] + alt_delta, ALT_MIN, ALT_MAX))
            center_pull = np.zeros(2)

        v_fwd = float(np.dot(vel[:2], x_b[:2])) * x_b[:2]
        v_lat = float(np.dot(vel[:2], y_b[:2])) * y_b[:2]
        a_horiz = fwd_acc * x_b[:2] + center_pull - 1.2 * v_fwd - 3.6 * v_lat
        mag_h = float(np.linalg.norm(a_horiz))
        if mag_h > MAX_TILT_ACC:
            a_horiz *= (MAX_TILT_ACC / mag_h)

        a_z = self.g + KP_ALT * (self.target_alt - pos[2]) - KD_ALT * vel[2]
        F_des = self.mass * np.array([a_horiz[0], a_horiz[1], max(0.5, a_z)], dtype=np.float64)
        thrust = float(np.clip(np.dot(F_des, z_b), 0.0, self.hover_thrust * 2.5))

        z_des = F_des / (np.linalg.norm(F_des) + 1e-6)
        e_rot = np.cross(z_b, z_des)
        omega_yaw = float(np.dot(omega_w, z_b))
        tau_world = np.clip(KP_ATT * e_rot - KD_ATT * (omega_w - omega_yaw * z_b) + 0.8 * (target_yaw_rate - omega_yaw) * z_b, -2.5, 2.5)
        self.d.xfrc_applied[self.body_id, 0:3] = thrust * z_b
        self.d.xfrc_applied[self.body_id, 3:6] = tau_world


# ==============================================================================
#  INITIALISATION RERUN JARDIN & CERVEAU
# ==============================================================================

def init_rerun(garden: AgroGardenField) -> None:
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(origin="world", name="3D Garden & Forest Crop Arena"),
                rrb.Spatial3DView(origin="brain", name="1,934-Neuron Drosophila Brain"),
            ),
            rrb.Vertical(
                rrb.Spatial2DView(origin="world/drone/fpv_cam", name="Drone FPV Camera (Chlorosis Detection)"),
                rrb.TimeSeriesView(origin="metrics/neuro", name="ANFIS Fuzzy Anomaly & Dopamine (%)"),
                rrb.TimeSeriesView(origin="metrics/dn", name="Descending Neurons (DN_L vs DN_R Hz)"),
                rrb.TextLogView(origin="logs", name="Agronomic Patrol Logs"),
            ),
            column_shares=[1.35, 1.0],
        ),
        collapse_panels=True,
    )
    rr.init("FlyLab_Agro_Garden_Drone", spawn=True)
    rr.send_blueprint(blueprint)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    garden.log_static_garden_to_rerun()

    # Modèle 3D Quadrotor
    arm = 0.20
    arms = [np.array([[-arm, -arm, 0.0], [arm, arm, 0.0]], dtype=np.float32), np.array([[-arm, arm, 0.0], [arm, -arm, 0.0]], dtype=np.float32)]
    rr.log("world/drone/arms", rr.LineStrips3D(arms, colors=[230, 235, 245], radii=0.015), static=True)
    rr.log("world/drone/body", rr.Boxes3D(centers=[0.0, 0.0, 0.0], half_sizes=[0.08, 0.06, 0.03], colors=[40, 180, 255], fill_mode="solid"), static=True)
    rr.log("world/drone/rotors", rr.Points3D([[arm, arm, 0.02], [arm, -arm, 0.02], [-arm, arm, 0.02], [-arm, -arm, 0.02]], radii=0.08, colors=[0, 235, 180]), static=True)

    rr.log("world/drone/fpv_cam", rr.Transform3D(translation=[0.12, 0.0, 0.0], mat3x3=R_CAM_FROM_BODY), static=True)
    rr.log("world/drone/fpv_cam", rr.Pinhole(resolution=[CAM_WIDTH, CAM_HEIGHT], focal_length=[220.0, 220.0]), static=True)

    rr.log("metrics/neuro/fuzzy_anomaly", rr.SeriesLines(colors=[255, 165, 0], names="ANFIS Anomaly (%)"), static=True)
    rr.log("metrics/neuro/dopamine",      rr.SeriesLines(colors=[195, 80, 255], names="Dopamine (%)"), static=True)
    rr.log("metrics/dn/dn_left",          rr.SeriesLines(colors=[0, 210, 255], names="DN Left (Hz)"), static=True)
    rr.log("metrics/dn/dn_right",         rr.SeriesLines(colors=[60, 240, 120], names="DN Right (Hz)"), static=True)


def build_brain_rgb(brain: NeuralDroneBrain) -> np.ndarray:
    rgb = np.zeros((brain.n, 3), dtype=np.float32)
    for i in range(brain.n):
        if i in brain.vis_left or i in brain.vis_right: rgb[i] = [0, 208, 255]
        elif i in brain.dn_left or i in brain.dn_right: rgb[i] = [255, 130, 40]
        elif i in brain.dopamine_idx: rgb[i] = [60, 240, 90]
        elif i in brain.central_idx: rgb[i] = [190, 70, 240]
        else: rgb[i] = [160, 160, 170]
    return rgb


def main() -> None:
    rng = np.random.default_rng(707)
    mj_model = mujoco.MjModel.from_xml_path(XML_PATH)

    # Transforme le damier gris en pelouse verte naturelle dans MuJoCo
    for gid in range(mj_model.ngeom):
        if mj_model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            mj_model.geom_matid[gid] = -1
            mj_model.geom_rgba[gid] = [0.14, 0.30, 0.11, 1.0]

    # Incline la caméra FPV de 12° vers les cultures
    cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "fpv_cam")
    if cam_id >= 0:
        q_tilt = np.array([np.cos(np.radians(-6.0)), np.sin(np.radians(-6.0)), 0.0, 0.0], dtype=np.float64)
        new_q = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(new_q, mj_model.cam_quat[cam_id], q_tilt)
        mj_model.cam_quat[cam_id] = new_q

    mj_data = mujoco.MjData(mj_model)
    drone_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "drone")
    root_joint_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "root")

    garden       = AgroGardenField(rng)
    gas          = GardenGasSystem(garden, rng)
    vision       = GardenVisionSystem(CAM_WIDTH, CAM_HEIGHT)
    fuzzy_engine = PlantFuzzyEngine(ANFIS_JSON_PATH)
    brain        = NeuralDroneBrain(NPZ_PATH)
    stabilizer   = QuadStabilizer(mj_model, mj_data, drone_body_id)
    renderer     = mujoco.Renderer(mj_model, CAM_HEIGHT, CAM_WIDTH)

    init_rerun(garden)
    brain_rgb = build_brain_rgb(brain)

    ctrl_win = "FlyLab Lesion Switches [R=Reset | Q=Quit]"
    cv2.namedWindow(ctrl_win)
    for tb in ("BRAIN ALL", "VISION", "CENTRAL", "DOPAMINE", "COMMAND (DN)"):
        cv2.createTrackbar(tb, ctrl_win, 1, 1, lambda _v: None)

    timestep = mj_model.opt.timestep
    sim_time, step_idx = 0.0, 0
    current_target = VisionTarget(locked=False)
    fwd_acc, yaw_rate, alt_delta = 0.8, 0.4, 0.0
    is_inspecting, inspect_until, inspecting_idx = False, 0.0, None
    trail_pts: list[np.ndarray] = []
    prev_prefix = ""

    print("[FlyLab Garden] Simulation Jardin & Forêt démarrée dans Rerun...")

    try:
        while True:
            t0 = time.perf_counter()

            if step_idx % VISION_INTERVAL == 0:
                brain.set_lesions(
                    brain_on=bool(cv2.getTrackbarPos("BRAIN ALL", ctrl_win)),
                    vis_on=bool(cv2.getTrackbarPos("VISION", ctrl_win)),
                    central_on=bool(cv2.getTrackbarPos("CENTRAL", ctrl_win)),
                    da_on=bool(cv2.getTrackbarPos("DOPAMINE", ctrl_win)),
                    dn_on=bool(cv2.getTrackbarPos("COMMAND (DN)", ctrl_win)),
                )

                renderer.update_scene(mj_data, camera="fpv_cam")
                garden.append_to_mujoco_scene(renderer.scene)
                gas.append_to_mujoco_scene(renderer.scene)
                rgb_frame = renderer.render()

                current_target, hud_frame = vision.detect(rgb_frame)
                voc_sick, _ = gas.sense(mj_data.qpos[0:3])
                delta_temp = float(np.clip(3.3 * voc_sick - 0.35, -0.4, 3.8))
                vis_conf = float(np.clip(current_target.area / CATCH_AREA_PX, 0.0, 1.0)) if current_target.locked else 0.0
                anomaly_pct = fuzzy_engine.evaluate(voc_sick, delta_temp, vis_conf)

                inspect_rem = max(0.0, inspect_until - sim_time)
                if is_inspecting and sim_time >= inspect_until:
                    is_inspecting = False
                    brain.trigger_reward(sim_time)
                    if inspecting_idx is not None:
                        garden.cure_and_relocate(inspecting_idx)
                    current_target = VisionTarget(locked=False)
                    inspecting_idx = None
                    rr.log("logs", rr.TextLog(f"[{sim_time:.1f}s] Plante soignée & cartographiée ! Total : {brain.anomalies_inspected}"))

                fwd_acc, yaw_rate, alt_delta, mode_str = brain.decide(current_target, sim_time, is_inspecting, inspect_rem, anomaly_pct)

                rr.set_time("sim_time", duration=sim_time)
                drone_pos = mj_data.qpos[0:3].copy()
                rr.log("world/drone", rr.Transform3D(translation=drone_pos, mat3x3=mj_data.xmat[drone_body_id].reshape(3, 3).astype(np.float32)))

                trail_pts.append(drone_pos.astype(np.float32))
                if len(trail_pts) > 400: trail_pts.pop(0)
                if len(trail_pts) >= 2:
                    rr.log("world/trajectory", rr.LineStrips3D([np.array(trail_pts)], colors=[0, 225, 255], radii=0.015))

                garden.log_dynamic_plants_to_rerun()
                p_rad = 0.04 + 0.11 * np.clip(gas.age / gas.life_max, 0.0, 1.0)
                rr.log("world/gas", rr.Points3D(gas.pos.astype(np.float32), radii=p_rad.astype(np.float32), colors=[[255, 200, 30, 145]] * gas.n_puffs))

                glow = brain.glow[:, None]
                b_cols = np.where(brain.silenced_mask[:, None], 25.0, np.clip(brain_rgb * (0.35 + 0.9 * glow) + 255.0 * (glow ** 2) * 0.65, 0, 255)).astype(np.uint8)
                b_rad = np.where(brain.silenced_mask, 2.0, 3.0 + 5.0 * brain.glow).astype(np.float32)
                rr.log("brain/neurons", rr.Points3D(brain.pos3d * np.array([1, -1, 1], dtype=np.float32), colors=b_cols, radii=b_rad))
                brain.glow *= 0.75

                rr.log("world/drone/fpv_cam", rr.Image(cv2.cvtColor(hud_frame, cv2.COLOR_BGR2RGB)))
                rr.log("metrics/neuro/fuzzy_anomaly", rr.Scalars(anomaly_pct))
                rr.log("metrics/neuro/dopamine", rr.Scalars(brain.dopamine))
                rr.log("metrics/dn/dn_left", rr.Scalars(brain.last_dn_l))
                rr.log("metrics/dn/dn_right", rr.Scalars(brain.last_dn_r))

                pref = mode_str.split("(")[0].strip()
                if pref != prev_prefix:
                    rr.log("logs", rr.TextLog(f"[{sim_time:.1f}s] {mode_str}"))
                    prev_prefix = pref

                bar = np.zeros((70, 440, 3), dtype=np.uint8)
                cv2.putText(bar, mode_str[:48], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 160), 1)
                cv2.putText(bar, f"FUZZY: {anomaly_pct:4.1f}% | DA: {brain.dopamine:4.1f}% | TREATED: {brain.anomalies_inspected}", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 255), 1)
                cv2.imshow(ctrl_win, bar)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r") and root_joint_id >= 0:
                    adr = mj_model.jnt_qposadr[root_joint_id]
                    mj_data.qpos[adr:adr + 3] = [0.0, 0.0, CRUISE_ALT]
                    mj_data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
                    mj_data.qvel[:] = 0.0; mj_data.xfrc_applied[:] = 0.0
                    mujoco.mj_forward(mj_model, mj_data); trail_pts.clear()

            stabilizer.apply(fwd_acc, yaw_rate, alt_delta, searching=(not current_target.locked and not is_inspecting))

            if (not is_inspecting) and current_target.locked and (current_target.area >= CATCH_AREA_PX):
                R_mat = mj_data.xmat[drone_body_id].reshape(3, 3)
                caught = garden.find_front_infected(mj_data.qpos[0:3], R_mat[:, 0])
                if caught is not None:
                    is_inspecting = True
                    inspecting_idx = caught
                    inspect_until = sim_time + INSPECT_TIME_S
                    rr.log("logs", rr.TextLog(f"[{sim_time:.1f}s] Plante infectée #{caught} verrouillée : inspection ({INSPECT_TIME_S}s)..."))

            gas.step(timestep)
            mujoco.mj_step(mj_model, mj_data)
            sim_time += timestep
            step_idx += 1

            elapsed = time.perf_counter() - t0
            if elapsed < timestep:
                time.sleep(timestep - elapsed)

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()