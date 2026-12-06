# -*- coding: utf-8 -*-
"""
scripts/quad_drone_pro_3d.py -- Cockpit 3D WebGL Photoréaliste (Three.js + MuJoCo + SNN + ANFIS)
Ouvre automatiquement le navigateur sur http://127.0.0.1:8765
"""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(__file__))
import quad_drone_garden_rerun as gd  # Réutilise le jardin, ANFIS, SNN & physique

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HTML_PATH = os.path.join(ROOT, "web", "agro_pro.html")
PORT = 8765


class SharedSimState:
    def __init__(self, garden: gd.AgroGardenField, brain: gd.NeuralDroneBrain) -> None:
        self.lock = threading.Lock()
        self.init_payload = self._build_init(garden, brain)
        self.latest_json = ""
        self.lesions = {"brain_all": True, "vision": True, "central": True, "dopamine": True, "dn": True}
        self.reset_requested = False

    def _build_init(self, garden: gd.AgroGardenField, brain: gd.NeuralDroneBrain) -> str:
        beds = [
            {"x": float(bc[0]), "y": float(bc[1]), "z": float(bc[2]),
             "hx": float(garden.bed_half[0]), "hy": float(garden.bed_half[1]), "hz": float(garden.bed_half[2])}
            for bc in garden.bed_centers
        ]
        trees = [
            {"x": float(garden.tree_xy[k, 0]), "y": float(garden.tree_xy[k, 1]),
             "h": float(garden.tree_h[k]), "r": float(garden.tree_crown_r[k])}
            for k in range(gd.N_FOREST_TREES)
        ]
        plants = [
            {"x": float(garden.plant_base[i, 0]), "y": float(garden.plant_base[i, 1]),
             "sh": float(garden.plant_stem_h[i]), "pr": float(garden.plant_radii[i])}
            for i in range(garden.n_plants)
        ]
        grp = np.full(brain.n, 4, dtype=np.int32)
        grp[brain.vis_left] = 0; grp[brain.vis_right] = 0
        grp[brain.central_idx] = 1
        grp[brain.dopamine_idx] = 2
        grp[brain.dn_left] = 3; grp[brain.dn_right] = 3

        return json.dumps({
            "beds": beds,
            "trees": trees,
            "plants": plants,
            "brain": {"pos": np.round(brain.pos3d, 1).tolist(), "grp": grp.tolist()},
        })


STATE: SharedSimState | None = None


class ProGCSHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # Garde la console propre

    def do_GET(self):
        if self.path == "/":
            with open(HTML_PATH, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif self.path == "/init":
            body = STATE.init_payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    with STATE.lock:
                        payload = STATE.latest_json
                    if payload:
                        msg = f"data: {payload}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                    time.sleep(0.033)  # ~30 Hz streaming
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/cmd":
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8")
            cmd = json.loads(raw)
            with STATE.lock:
                if cmd.get("action") == "reset":
                    STATE.reset_requested = True
                elif cmd.get("action") == "lesions":
                    STATE.lesions.update(cmd["lesions"])
            self.send_response(200)
            self.end_headers()
        else:
            self.send_error(404)


class ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    global STATE
    rng = np.random.default_rng(707)

    mj_model = mujoco.MjModel.from_xml_path(gd.XML_PATH)
    for gid in range(mj_model.ngeom):
        if mj_model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            mj_model.geom_matid[gid] = -1
            mj_model.geom_rgba[gid] = [0.14, 0.30, 0.11, 1.0]

    cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "fpv_cam")
    if cam_id >= 0:
        q_tilt = np.array([np.cos(np.radians(-6.0)), np.sin(np.radians(-6.0)), 0.0, 0.0], dtype=np.float64)
        new_q = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(new_q, mj_model.cam_quat[cam_id], q_tilt)
        mj_model.cam_quat[cam_id] = new_q

    mj_data = mujoco.MjData(mj_model)
    drone_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "drone")
    root_joint_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "root")

    garden       = gd.AgroGardenField(rng)
    gas          = gd.GardenGasSystem(garden, rng)
    vision       = gd.GardenVisionSystem(gd.CAM_WIDTH, gd.CAM_HEIGHT)
    fuzzy_engine = gd.PlantFuzzyEngine(gd.ANFIS_JSON_PATH)
    brain        = gd.NeuralDroneBrain(gd.NPZ_PATH)
    stabilizer   = gd.QuadStabilizer(mj_model, mj_data, drone_body_id)
    renderer     = mujoco.Renderer(mj_model, gd.CAM_HEIGHT, gd.CAM_WIDTH)

    STATE = SharedSimState(garden, brain)
    server = ReusableServer(("127.0.0.1", PORT), ProGCSHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    url = f"http://127.0.0.1:{PORT}/"
    print(f"\n[FlyLab Pro 3D] Cockpit WebGL lancé sur {url}")
    print("[FlyLab Pro 3D] Appuyez sur Ctrl+C dans ce terminal pour arrêter.\n")
    webbrowser.open(url)

    timestep = mj_model.opt.timestep
    sim_time, step_idx = 0.0, 0
    current_target = gd.VisionTarget(locked=False)
    fwd_acc, yaw_rate, alt_delta = 0.8, 0.4, 0.0
    is_inspecting, inspect_until, inspecting_idx = False, 0.0, None
    last_push = 0.0

    try:
        while True:
            t0 = time.perf_counter()

            if step_idx % gd.VISION_INTERVAL == 0:
                with STATE.lock:
                    ls = dict(STATE.lesions)
                    do_reset = STATE.reset_requested
                    STATE.reset_requested = False

                if do_reset and root_joint_id >= 0:
                    adr = mj_model.jnt_qposadr[root_joint_id]
                    mj_data.qpos[adr:adr + 3] = [0.0, 0.0, gd.CRUISE_ALT]
                    mj_data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
                    mj_data.qvel[:] = 0.0; mj_data.xfrc_applied[:] = 0.0
                    mujoco.mj_forward(mj_model, mj_data)

                brain.set_lesions(ls["brain_all"], ls["vision"], ls["central"], ls["dopamine"], ls["dn"])

                renderer.update_scene(mj_data, camera="fpv_cam")
                garden.append_to_mujoco_scene(renderer.scene)
                gas.append_to_mujoco_scene(renderer.scene)
                rgb_frame = renderer.render()

                current_target, hud_frame = vision.detect(rgb_frame)
                voc_sick, _ = gas.sense(mj_data.qpos[0:3])
                delta_temp = float(np.clip(3.3 * voc_sick - 0.35, -0.4, 3.8))
                vis_conf = float(np.clip(current_target.area / gd.CATCH_AREA_PX, 0.0, 1.0)) if current_target.locked else 0.0
                anomaly_pct = fuzzy_engine.evaluate(voc_sick, delta_temp, vis_conf)

                inspect_rem = max(0.0, inspect_until - sim_time)
                if is_inspecting and sim_time >= inspect_until:
                    is_inspecting = False
                    brain.trigger_reward(sim_time)
                    if inspecting_idx is not None:
                        garden.cure_and_relocate(inspecting_idx)
                    current_target = gd.VisionTarget(locked=False)
                    inspecting_idx = None

                fwd_acc, yaw_rate, alt_delta, mode_str = brain.decide(
                    current_target, sim_time, is_inspecting, inspect_rem, anomaly_pct
                )

                # Diffuse vers le navigateur à ~30 Hz
                now = time.perf_counter()
                if now - last_push >= 0.032:
                    last_push = now
                    _, jpg = cv2.imencode(".jpg", hud_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                    fpv_b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
                    spikes = np.where(brain.glow > 0.30)[0].tolist()
                    brain.glow *= 0.72

                    packet = json.dumps({
                        "t": round(sim_time, 2),
                        "drone": {
                            "pos": np.round(mj_data.qpos[0:3], 3).tolist(),
                            "mat": np.round(mj_data.xmat[drone_body_id], 4).tolist(),
                        },
                        "infected": garden.get_infected_indices().tolist(),
                        "puffs": np.round(gas.pos, 2).tolist(),
                        "spikes": spikes,
                        "fpv": fpv_b64,
                        "neuro": {
                            "anomaly": round(anomaly_pct, 1),
                            "dopamine": round(brain.dopamine, 1),
                            "dn_l": round(brain.last_dn_l, 1),
                            "dn_r": round(brain.last_dn_r, 1),
                            "voc": round(voc_sick, 2),
                            "dt": round(delta_temp, 1),
                            "mode": mode_str,
                            "treated": brain.anomalies_inspected,
                        },
                    })
                    with STATE.lock:
                        STATE.latest_json = packet

            stabilizer.apply(fwd_acc, yaw_rate, alt_delta, searching=(not current_target.locked and not is_inspecting))

            if (not is_inspecting) and current_target.locked and (current_target.area >= gd.CATCH_AREA_PX):
                R_mat = mj_data.xmat[drone_body_id].reshape(3, 3)
                caught = garden.find_front_infected(mj_data.qpos[0:3], R_mat[:, 0])
                if caught is not None:
                    is_inspecting = True
                    inspecting_idx = caught
                    inspect_until = sim_time + gd.INSPECT_TIME_S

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
        server.shutdown()
        print("\n[FlyLab Pro 3D] Arrêt propre.")


if __name__ == "__main__":
    main()