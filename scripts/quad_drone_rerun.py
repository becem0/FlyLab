# -*- coding: utf-8 -*-
"""
scripts/quad_drone_rerun.py -- FlyLab Agro-Drosophila Drone with Rerun 3D Visualizer
Streams:
  - 3D Agro Arena + Drone X-Frame + FPV Camera Frustum + Flight Trail + Gas Plumes
  - 3D Spiking 1,934-Neuron Drosophila Brain (FlyWire color-coded)
  - Live FPV Camera Feed
  - Real-time Time-Series Graphs (ANFIS Anomaly %, Dopamine %, DN_L/DN_R Hz)
  - Live Mission Event Logs + Interactive Neuron Lesion Switches
"""

from __future__ import annotations

import os
import sys
import time
import cv2
import numpy as np
import mujoco
import rerun as rr
import rerun.blueprint as rrb

# Import simulation & brain classes directly from scripts/quad_drone_rl.py
sys.path.insert(0, os.path.dirname(__file__))
import quad_drone_rl as qrl

# Body (+X fwd, +Y left, +Z up) -> Rerun Pinhole Camera RDF (+X right, +Y down, +Z fwd)
R_CAM_FROM_BODY = np.array([
    [0.0,  0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
], dtype=np.float32)


def make_arena_grid(half_extent: float = 13.0, step: float = 2.0) -> list[np.ndarray]:
    lines = []
    coords = np.arange(-half_extent, half_extent + 0.1, step)
    for c in coords:
        lines.append(np.array([[-half_extent, c, 0.0], [half_extent, c, 0.0]], dtype=np.float32))
        lines.append(np.array([[c, -half_extent, 0.0], [c, half_extent, 0.0]], dtype=np.float32))
    return lines


def init_rerun_scene(brain: qrl.NeuralDroneBrain) -> None:
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(origin="world", name="3D Agro Arena & Trajectory"),
                rrb.Spatial3DView(origin="brain", name="1,934-Neuron Drosophila Brain"),
            ),
            rrb.Vertical(
                rrb.Spatial2DView(origin="world/drone/fpv_cam", name="Drone FPV Camera"),
                rrb.TimeSeriesView(origin="metrics/neuro", name="ANFIS Fuzzy Anomaly & Dopamine (%)"),
                rrb.TimeSeriesView(origin="metrics/dn", name="Descending Neurons (DN_L vs DN_R Hz)"),
                rrb.TextLogView(origin="logs", name="Mission & Lesion Events"),
            ),
            column_shares=[1.35, 1.0],
        ),
        collapse_panels=True,
    )

    rr.init("FlyLab_Agro_Drosophila_Drone", spawn=True)
    rr.send_blueprint(blueprint)

    # Coordinate conventions & Arena ground grid
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("world/grid", rr.LineStrips3D(make_arena_grid(), colors=[55, 65, 80], radii=0.015), static=True)

    # Static Drone 3D X-Frame & 4 Rotors attached under world/drone
    arm = 0.20
    arms = [
        np.array([[-arm, -arm, 0.0], [arm, arm, 0.0]], dtype=np.float32),
        np.array([[-arm,  arm, 0.0], [arm, -arm, 0.0]], dtype=np.float32),
    ]
    rr.log("world/drone/arms", rr.LineStrips3D(arms, colors=[220, 225, 240], radii=0.015), static=True)
    rr.log("world/drone/body", rr.Boxes3D(centers=[0.0, 0.0, 0.0], half_sizes=[0.08, 0.06, 0.03], colors=[40, 180, 255]), static=True)
    rotors = np.array([[arm, arm, 0.02], [arm, -arm, 0.02], [-arm, arm, 0.02], [-arm, -arm, 0.02]], dtype=np.float32)
    rr.log("world/drone/rotors", rr.Points3D(rotors, radii=0.08, colors=[0, 235, 180]), static=True)

    # FPV Camera Frustum attached to drone nose
    rr.log("world/drone/fpv_cam", rr.Transform3D(translation=[0.12, 0.0, 0.0], mat3x3=R_CAM_FROM_BODY), static=True)
    rr.log("world/drone/fpv_cam", rr.Pinhole(resolution=[qrl.CAM_WIDTH, qrl.CAM_HEIGHT], focal_length=[220.0, 220.0]), static=True)

    # Time-series chart styling
    rr.log("metrics/neuro/fuzzy_anomaly", rr.SeriesLines(colors=[255, 145, 0], names="ANFIS Anomaly (%)"), static=True)
    rr.log("metrics/neuro/dopamine",      rr.SeriesLines(colors=[195, 80, 255], names="Dopamine (%)"), static=True)
    rr.log("metrics/dn/dn_left",          rr.SeriesLines(colors=[0, 210, 255], names="DN Left (Hz)"), static=True)
    rr.log("metrics/dn/dn_right",         rr.SeriesLines(colors=[60, 240, 120], names="DN Right (Hz)"), static=True)

    rr.log("logs", rr.TextLog("FlyLab Rerun simulation initialized.", level=rr.TextLogLevel.INFO))


def build_brain_rgb_base(brain: qrl.NeuralDroneBrain) -> np.ndarray:
    """FlyWire palette in RGB for Rerun (Vision=Cyan, Central=Purple, DA=Green, DN=Orange)"""
    rgb = np.zeros((brain.n, 3), dtype=np.float32)
    for i in range(brain.n):
        if i in brain.vis_left or i in brain.vis_right:
            rgb[i] = [0, 208, 255]
        elif i in brain.dn_left or i in brain.dn_right:
            rgb[i] = [255, 130, 40]
        elif i in brain.dopamine_idx:
            rgb[i] = [60, 240, 90]
        elif i in brain.central_idx:
            rgb[i] = [190, 70, 240]
        else:
            rgb[i] = [160, 160, 170]
    return rgb


def main() -> None:
    rng = np.random.default_rng(303)

    mj_model = mujoco.MjModel.from_xml_path(qrl.XML_PATH)
    mj_data  = mujoco.MjData(mj_model)
    drone_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "drone")
    root_joint_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "root")

    cubes        = qrl.CubeField(qrl.N_CUBES, rng)
    gas          = qrl.GasPlumeSystem(cubes, rng)
    vision       = qrl.OnboardVisionSystem(qrl.CAM_WIDTH, qrl.CAM_HEIGHT)
    fuzzy_engine = qrl.PlantFuzzyEngine(qrl.ANFIS_JSON_PATH)
    brain        = qrl.NeuralDroneBrain(qrl.NPZ_PATH)
    stabilizer   = qrl.QuadStabilizer(mj_model, mj_data, drone_body_id)
    renderer     = mujoco.Renderer(mj_model, qrl.CAM_HEIGHT, qrl.CAM_WIDTH)

    init_rerun_scene(brain)
    brain_base_rgb = build_brain_rgb_base(brain)

    # Compact OpenCV window strictly for real-time lesion toggles + Reset/Quit keys
    ctrl_win = "FlyLab Lesion Switches [R=Reset | Q=Quit]"
    cv2.namedWindow(ctrl_win)
    for tb in ("BRAIN ALL", "VISION", "CENTRAL", "DOPAMINE", "COMMAND (DN)"):
        cv2.createTrackbar(tb, ctrl_win, 1, 1, lambda _v: None)

    timestep = mj_model.opt.timestep
    sim_time = 0.0
    step_idx = 0
    current_target = qrl.VisionTarget(locked=False)
    fwd_acc, yaw_rate, alt_delta = 0.0, 0.8, 0.0
    mode_str = "SCANNING"
    prev_mode_prefix = ""

    is_inspecting = False
    inspect_until = 0.0
    inspecting_cube_idx = None
    trail_pts: list[np.ndarray] = []

    print("[FlyLab Rerun] Streaming live 3D simulation to Rerun Viewer... Press 'Q' in the Switch window to quit.")

    try:
        while True:
            t0 = time.perf_counter()

            if step_idx % qrl.VISION_INTERVAL == 0:
                # 1. Sync Lesion Trackbars
                brain.set_lesions(
                    brain_on=bool(cv2.getTrackbarPos("BRAIN ALL", ctrl_win)),
                    vis_on=bool(cv2.getTrackbarPos("VISION", ctrl_win)),
                    central_on=bool(cv2.getTrackbarPos("CENTRAL", ctrl_win)),
                    da_on=bool(cv2.getTrackbarPos("DOPAMINE", ctrl_win)),
                    dn_on=bool(cv2.getTrackbarPos("COMMAND (DN)", ctrl_win)),
                )

                # 2. FPV Render + Sensors + ANFIS + SNN
                renderer.update_scene(mj_data, camera="fpv_cam")
                cubes.append_to_scene(renderer.scene)
                rgb_frame = renderer.render()

                current_target, hud_frame = vision.detect(rgb_frame)
                green_gas, red_gas = gas.sense(mj_data.qpos[0:3])
                delta_temp = float(np.clip(3.2 * green_gas - 0.2 * red_gas, -0.4, 3.8))
                vis_conf = float(np.clip(current_target.area / qrl.CATCH_AREA_PX, 0.0, 1.0)) if current_target.is_anomaly else 0.0
                anomaly_pct = fuzzy_engine.evaluate(green_gas, delta_temp, vis_conf)

                inspect_remaining = max(0.0, inspect_until - sim_time)
                if is_inspecting and sim_time >= inspect_until:
                    is_inspecting = False
                    brain.trigger_anomaly_reward(sim_time)
                    if inspecting_cube_idx is not None:
                        cubes.respawn(inspecting_cube_idx)
                    current_target = qrl.VisionTarget(locked=False)
                    inspecting_cube_idx = None
                    rr.log("logs", rr.TextLog(f"[{sim_time:.1f}s] Inspection complete! Total inspected: {brain.anomalies_inspected}"))

                fwd_acc, yaw_rate, alt_delta, mode_str = brain.decide(
                    current_target, sim_time, is_inspecting, inspect_remaining, anomaly_pct
                )

                # 3. Stream Multimodal Frame to Rerun
                rr.set_time("sim_time", duration=sim_time)

                # Drone pose & trajectory trail
                drone_pos = mj_data.qpos[0:3].copy()
                R_drone = mj_data.xmat[drone_body_id].reshape(3, 3).astype(np.float32)
                rr.log("world/drone", rr.Transform3D(translation=drone_pos, mat3x3=R_drone))

                trail_pts.append(drone_pos.astype(np.float32))
                if len(trail_pts) > 400:
                    trail_pts.pop(0)
                if len(trail_pts) >= 2:
                    rr.log("world/trajectory", rr.LineStrips3D([np.array(trail_pts)], colors=[0, 220, 255], radii=0.015))

                # Cubes (Green = Anomaly, Red = Normal)
                act_idx = np.where(cubes.active)[0]
                if act_idx.size > 0:
                    c_pos = cubes.pos[act_idx].astype(np.float32)
                    c_half = np.full((act_idx.size, 3), qrl.CUBE_HALF, dtype=np.float32)
                    c_col = np.array([(cubes.colors[i][:3] * 255).astype(np.uint8) for i in act_idx])
                    rr.log("world/cubes", rr.Boxes3D(centers=c_pos, half_sizes=c_half, colors=c_col))

                # 3D Gas Plumes
                p_col = np.array([[50, 255, 80, 140] if cubes.is_anomaly(p // qrl.PUFFS_PER_CUBE) else [230, 60, 60, 90] for p in range(gas.n_puffs)], dtype=np.uint8)
                p_rad = 0.04 + 0.12 * np.clip(gas.age / gas.life_max, 0.0, 1.0)
                rr.log("world/gas", rr.Points3D(gas.pos.astype(np.float32), radii=p_rad.astype(np.float32), colors=p_col))

                # 3D Spiking Brain (glowing spikes + darkened lesioned neurons)
                glow = brain.glow[:, None]
                b_cols = np.where(
                    brain.silenced_mask[:, None],
                    25.0,
                    np.clip(brain_base_rgb * (0.35 + 0.9 * glow) + 255.0 * (glow ** 2) * 0.65, 0, 255)
                ).astype(np.uint8)
                b_rad = np.where(brain.silenced_mask, 2.0, 3.0 + 5.0 * brain.glow).astype(np.float32)
                rr.log("brain/neurons", rr.Points3D(brain.pos3d * np.array([1, -1, 1], dtype=np.float32), colors=b_cols, radii=b_rad))
                brain.glow *= 0.75
                brain.frame_spikes = 0

                # FPV Image + Time-Series Telemetry
                rr.log("world/drone/fpv_cam", rr.Image(cv2.cvtColor(hud_frame, cv2.COLOR_BGR2RGB)))
                rr.log("metrics/neuro/fuzzy_anomaly", rr.Scalars(anomaly_pct))
                rr.log("metrics/neuro/dopamine", rr.Scalars(brain.dopamine))
                rr.log("metrics/dn/dn_left", rr.Scalars(brain.last_dn_l))
                rr.log("metrics/dn/dn_right", rr.Scalars(brain.last_dn_r))

                mode_prefix = mode_str.split("(")[0].strip()
                if mode_prefix != prev_mode_prefix:
                    rr.log("logs", rr.TextLog(f"[{sim_time:.1f}s] {mode_str}"))
                    prev_mode_prefix = mode_prefix

                # Tiny status bar in OpenCV Lesion Switch window
                bar = np.zeros((70, 420, 3), dtype=np.uint8)
                cv2.putText(bar, mode_str[:46], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 140), 1)
                cv2.putText(bar, f"FUZZY: {anomaly_pct:4.1f}% | DA: {brain.dopamine:4.1f}% | INSPECTED: {brain.anomalies_inspected}", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 255), 1)
                cv2.imshow(ctrl_win, bar)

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
                        trail_pts.clear()

            # 4. Physics & Contact Check
            stabilizer.apply(fwd_acc, yaw_rate, alt_delta, searching=(not current_target.locked and not is_inspecting))

            if (not is_inspecting) and current_target.locked and current_target.is_anomaly and (current_target.area >= qrl.CATCH_AREA_PX):
                R_mat = mj_data.xmat[drone_body_id].reshape(3, 3)
                caught_idx = cubes.find_front_cube(mj_data.qpos[0:3], R_mat[:, 0])
                if caught_idx is not None and cubes.is_anomaly(caught_idx):
                    is_inspecting = True
                    inspecting_cube_idx = caught_idx
                    inspect_until = sim_time + qrl.INSPECT_TIME_S
                    rr.log("logs", rr.TextLog(f"[{sim_time:.1f}s] Target locked! Starting {qrl.INSPECT_TIME_S}s hover inspection..."))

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
        print("\n[FlyLab Rerun] Session ended.")


if __name__ == "__main__":
    main()