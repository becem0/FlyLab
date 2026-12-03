"""
scripts/visualize_esp32_brain.py -- 3D Glowing FlyBrain Visualizer (Web UI style)

Renders the 1,934-neuron ESP32-S3 sub-connectome at its real 3D Drosophila
anatomical soma coordinates with additive UnrealBloom-style glow, matching
the FlyLab / gfly.site web interface:
  - Visual projection (Retine G/D): Cyan (#00d0ff)
  - Central Hub:                    Slate Blue (#8fa2c9)
  - Descending (DN G/D):            Magenta (#ff5fd2)
  - Dopamine:                       Gold (#ffc542)

Controls:
  Mouse Drag   Orbit 3D brain
  Mouse Wheel  Zoom in / out
  1 / 2 / 3    Stimulate Left / Right / Both Retinas (150 Hz)
  4            Dopamine Reward Burst (180 Hz)
  0            Rest (0 Hz)
  A            Toggle auto-rotate
  SPACE        Pause / Resume
  Q / ESC      Quit
"""

from __future__ import annotations

import os
import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NPZ_PATH = os.path.join(ROOT, "esp32", "fly_brain_esp32.npz")

W, H = 1200, 720
DT_MS = 0.2
STEPS_PER_FRAME = 15  # 3.0 ms simulated per frame
KICK_MV = 68.75
W_SYN = 0.275

# Exact FlyLab web palette (converted from RGB hex to OpenCV BGR)
REGION_BGR = {
    0: np.array([255, 123,  47], dtype=np.float32),  # optic_lobe        0x2f7bff
    1: np.array([255, 208,   0], dtype=np.float32),  # visual_projection 0x00d0ff
    2: np.array([155, 227,  54], dtype=np.float32),  # sensory           0x36e39b
    3: np.array([210,  95, 255], dtype=np.float32),  # descending        0xff5fd2
    4: np.array([ 69, 181, 255], dtype=np.float32),  # ascending         0xffb545
    5: np.array([ 94,  77, 255], dtype=np.float32),  # motor             0xff4d5e
    6: np.array([252, 132, 192], dtype=np.float32),  # endocrine         0xc084fc
    7: np.array([201, 162, 143], dtype=np.float32),  # central           0x8fa2c9
}
DOPAMINE_BGR = np.array([66, 197, 255], dtype=np.float32)  # 0xffc542


class PrunedBrainSim:
    """Python replica of esp32/fly_brain_lif.c using fly_brain_esp32.npz."""

    def __init__(self, npz_path: str) -> None:
        d = np.load(npz_path, allow_pickle=False)
        self.indptr = d["indptr"].astype(np.int64)
        self.indices = d["indices"].astype(np.int32)
        self.w_q = d["weight_i8"].astype(np.float32) * float(d["w_scale"][0]) * W_SYN
        self.n = int(self.indptr.shape[0] - 1)

        self.pos3d = d["pos"].astype(np.float32)
        self.pos3d -= self.pos3d.mean(axis=0, keepdims=True)
        self.region = d["region"].astype(np.int32)
        self.nt = d["nt"].astype(np.int32)

        self.vis_left = d["vis_left"].astype(np.int32)
        self.vis_right = d["vis_right"].astype(np.int32)
        self.dn_left = d["dn_left"].astype(np.int32)
        self.dn_right = d["dn_right"].astype(np.int32)
        self.dopamine = d["dopamine"].astype(np.int32)

        self.v = np.full(self.n, -52.0, dtype=np.float32)
        self.g = np.zeros(self.n, dtype=np.float32)
        self.refrac = np.full(self.n, -100.0, dtype=np.float32)
        self.rate_ewma = np.zeros(self.n, dtype=np.float32)
        self.ring = np.zeros((10, self.n), dtype=np.float32)
        self.ring_pos = 0
        self.sim_time_ms = 0.0
        self.rng = np.random.default_rng(42)

        self.decay_g = float(np.exp(-DT_MS / 5.0))
        self.decay_v = float(np.exp(-DT_MS / 20.0))
        self.decay_r = float(np.exp(-DT_MS / 100.0))

    def step(self, stim_l_hz: float, stim_r_hz: float, stim_da_hz: float) -> np.ndarray:
        self.g += self.ring[self.ring_pos]
        self.ring[self.ring_pos] = 0.0

        for idx, rate in (
            (self.vis_left, stim_l_hz),
            (self.vis_right, stim_r_hz),
            (self.dopamine, stim_da_hz),
        ):
            if rate > 0.0 and idx.size > 0:
                p = min(0.5, rate * DT_MS * 0.001)
                hits = self.rng.random(idx.size) < p
                self.v[idx[hits]] += KICK_MV

        self.rate_ewma *= self.decay_r
        self.g *= self.decay_g
        active = self.sim_time_ms >= self.refrac
        self.v[active] = -52.0 + (self.v[active] + 52.0) * self.decay_v + self.g[active] * (1.0 - self.decay_v)

        spiked_mask = self.v >= -45.0
        spiked = np.where(spiked_mask)[0]
        if spiked.size > 0:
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
        self.sim_time_ms += DT_MS
        return spiked

    def dn_rates_hz(self, top_k: int = 40) -> tuple[float, float]:
        to_hz = 1000.0 / DT_MS
        l_hz = float(np.sort(self.rate_ewma[self.dn_left])[-top_k:].mean() * to_hz)
        r_hz = float(np.sort(self.rate_ewma[self.dn_right])[-top_k:].mean() * to_hz)
        return l_hz, r_hz


def build_neuron_colors(brain: PrunedBrainSim) -> np.ndarray:
    cols = np.zeros((brain.n, 3), dtype=np.float32)
    for i in range(brain.n):
        cols[i] = DOPAMINE_BGR if brain.nt[i] == 3 else REGION_BGR.get(int(brain.region[i]), REGION_BGR[7])
    return cols


def project_3d(pts: np.ndarray, yaw: float, pitch: float, zoom: float):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    # Rotate around Y (yaw) then X (pitch)
    x1 = pts[:, 0] * cy + pts[:, 2] * sy
    z1 = -pts[:, 0] * sy + pts[:, 2] * cy
    y1 = pts[:, 1]
    y2 = y1 * cp - z1 * sp
    z2 = y1 * sp + z1 * cp

    cam_dist = 780.0 / max(0.25, zoom)
    z_cam = z2 + cam_dist
    valid = z_cam > 40.0
    f = 950.0 / np.maximum(z_cam, 40.0)
    u = (W * 0.5 + x1 * f).astype(np.int32)
    v = (H * 0.45 + y2 * f).astype(np.int32)
    return u, v, z_cam, valid


def main() -> None:
    if not os.path.exists(NPZ_PATH):
        raise FileNotFoundError(f"Missing {NPZ_PATH}. Run scripts/export_esp32_brain.py first.")

    brain = PrunedBrainSim(NPZ_PATH)
    base_col = build_neuron_colors(brain)
    glow = np.zeros(brain.n, dtype=np.float32)

    cam = {"yaw": 0.35, "pitch": 0.22, "zoom": 1.05, "drag": False, "lx": 0, "ly": 0}
    auto_rotate = True
    stim_mode = "LEFT"
    paused = False
    win_name = "FlyLab 3D Brain (ESP32-S3 : 1,934 Neurones)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            cam["drag"] = True
            cam["lx"], cam["ly"] = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            cam["drag"] = False
        elif event == cv2.EVENT_MOUSEMOVE and cam["drag"]:
            cam["yaw"] += (x - cam["lx"]) * 0.008
            cam["pitch"] = float(np.clip(cam["pitch"] + (y - cam["ly"]) * 0.008, -1.45, 1.45))
            cam["lx"], cam["ly"] = x, y
        elif event == cv2.EVENT_MOUSEWHEEL:
            cam["zoom"] = float(np.clip(cam["zoom"] * (1.1 if flags > 0 else 0.9), 0.4, 3.0))

    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        stim_l = 150.0 if stim_mode in ("LEFT", "BOTH") else 0.0
        stim_r = 150.0 if stim_mode in ("RIGHT", "BOTH") else 0.0
        stim_da = 180.0 if stim_mode == "DOPAMINE" else 0.0

        frame_spikes = 0
        if not paused:
            glow *= 0.80
            for _ in range(STEPS_PER_FRAME):
                sp = brain.step(stim_l, stim_r, stim_da)
                if sp.size > 0:
                    glow[sp] = 1.0
                    frame_spikes += int(sp.size)
            if auto_rotate and not cam["drag"]:
                cam["yaw"] += 0.012

        # Deep space background (#03050a)
        canvas = np.full((H, W, 3), (10, 5, 3), dtype=np.uint8)
        bloom_src = np.zeros((H, W, 3), dtype=np.uint8)

        u, v, z_cam, valid = project_3d(brain.pos3d, cam["yaw"], cam["pitch"], cam["zoom"])
        order = np.argsort(z_cam)[::-1]  # back-to-front painter's order

        for nid in order:
            if not valid[nid]:
                continue
            x, y = int(u[nid]), int(v[nid])
            if x < 4 or x >= W - 4 or y < 4 or y >= H - 4:
                continue
            gval = float(glow[nid])
            depth_fade = float(np.clip(1.25 - z_cam[nid] / 1200.0, 0.35, 1.0))
            bc = base_col[nid]

            if gval > 0.08:
                # Glowing firing neuron (bright core + bloom buffer)
                c = np.clip(bc * (0.55 + 0.85 * gval) + 255.0 * (gval ** 2) * 0.65, 0, 255).astype(np.uint8)
                col_t = (int(c[0]), int(c[1]), int(c[2]))
                rad = 2 if gval < 0.65 else 3
                cv2.circle(canvas, (x, y), rad, col_t, -1)
                cv2.circle(bloom_src, (x, y), rad + 2, col_t, -1)
            else:
                # Resting neuron (subtle translucent point cloud)
                c = np.clip(bc * 0.26 * depth_fade, 0, 255).astype(np.uint8)
                canvas[y, x] = np.maximum(canvas[y, x], c)
                canvas[y, x + 1] = np.maximum(canvas[y, x + 1], c)

        # Additive UnrealBloom-style glow pass
        small = cv2.resize(bloom_src, (W // 4, H // 4), interpolation=cv2.INTER_LINEAR)
        blur1 = cv2.GaussianBlur(small, (0, 0), sigmaX=4.5)
        bloom = cv2.resize(blur1, (W, H), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.addWeighted(canvas, 1.0, bloom, 1.35, 0)

        # Web-style Legend (top-right)
        legend = [
            ("Visual Proj (Retine G/D)", (255, 208, 0)),
            ("Central Hub",              (201, 162, 143)),
            ("Descending (DN G/D)",      (210, 95, 255)),
            ("Dopamine (Reward)",        (66, 197, 255)),
        ]
        for idx, (lbl, col) in enumerate(legend):
            ly = 30 + idx * 22
            cv2.circle(canvas, (W - 235, ly - 4), 5, col, -1)
            cv2.putText(canvas, lbl, (W - 220, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 222, 235), 1, cv2.LINE_AA)

        # Top HUD
        dn_l, dn_r = brain.dn_rates_hz(top_k=40)
        cv2.putText(
            canvas,
            f"FLYLAB 3D CONNECTOME (ESP32-S3 : 1,934 neurones / 97,385 synapses)  |  t = {brain.sim_time_ms:7.1f} ms  |  Spikes: {frame_spikes:4d}",
            (24, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (235, 240, 250),
            1,
            cv2.LINE_AA,
        )
        pause_txt = " [PAUSE]" if paused else ""
        rot_txt = " | 3D Orbit: AUTO" if auto_rotate else " | 3D Orbit: MANUEL"
        cv2.putText(
            canvas,
            f"Stimulus: {stim_mode}{pause_txt}{rot_txt}",
            (24, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 208, 255) if stim_mode != "REST" else (150, 160, 175),
            1,
            cv2.LINE_AA,
        )

        # Bottom DN Steering HUD
        cv2.rectangle(canvas, (40, 615), (1160, 675), (16, 20, 30), -1)
        cv2.rectangle(canvas, (40, 615), (1160, 675), (42, 52, 74), 1)
        cv2.putText(canvas, f"DN Gauche: {dn_l:5.1f} Hz", (60, 640), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 95, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"DN Droite: {dn_r:5.1f} Hz", (910, 640), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 95, 255), 1, cv2.LINE_AA)

        l_w = int(np.clip(dn_l / 80.0, 0.0, 1.0) * 260)
        r_w = int(np.clip(dn_r / 80.0, 0.0, 1.0) * 260)
        cv2.rectangle(canvas, (60, 650), (60 + l_w, 664), (210, 95, 255), -1)
        cv2.rectangle(canvas, (910, 650), (910 + r_w, 664), (210, 95, 255), -1)

        bias = (dn_r - dn_l) / (dn_l + dn_r + 1e-3)
        cx = 600 + int(np.clip(bias, -1.0, 1.0) * 180)
        cv2.line(canvas, (420, 657), (780, 657), (70, 82, 110), 2)
        cv2.line(canvas, (600, 647), (600, 667), (140, 155, 185), 1)
        cv2.circle(canvas, (cx, 657), 7, (0, 208, 255), -1)
        cv2.putText(canvas, f"Direction: {bias:+.2f}", (540, 640), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 208, 255), 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            "Souris: Tourner/Zoomer 3D | [1] Retine G  [2] Retine D  [3] Les Deux  [4] Dopamine  [0] Repos  [A] Auto-Rot  [ESPACE] Pause  [Q] Quitter",
            (35, 703),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (155, 165, 190),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(25) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("1"):
            stim_mode = "LEFT"
        elif key == ord("2"):
            stim_mode = "RIGHT"
        elif key == ord("3"):
            stim_mode = "BOTH"
        elif key == ord("4"):
            stim_mode = "DOPAMINE"
        elif key == ord("0"):
            stim_mode = "REST"
        elif key == ord("a"):
            auto_rotate = not auto_rotate
        elif key == ord(" "):
            paused = not paused

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
