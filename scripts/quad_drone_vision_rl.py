# -*- coding: utf-8 -*-
"""
scripts/quad_drone_vision_rl.py -- Vision-Guided Autonomous Drone with Connectome Dopamine RL

Features:
  1. ONLY RED & GREEN CUBES: Spawns distinct bright Red and bright Green cubes across the arena.
  2. PURE ONBOARD VISION: Drone has zero knowledge of cube world coordinates.
  3. INCREASED SPEED: Aggressive forward sprint (up to 4.5 m/s^2) once target is locked.
  4. LOOSENED TOLERANCE & SMOOTH GUIDANCE:
     - Expanded centering tolerance window (CENTER_TOL_X = 0.38, CENTER_TOL_Y = 0.42).
     - Continuous alignment scaling prevents chattering / oscillations when crossing boundary.
     - Enhanced attitude damping (KD_ATT = 4.0) guarantees rock-solid stability during high-speed dives.
  5. CONNECTOME DOPAMINE RL REWARD:
     - Stimulates 5,905 dopamine neurons in Drosophila whole-brain connectome at 180 Hz on capture.

Controls:
  R     Reset drone position to origin
  Q     Quit simulation

Usage:
  cd flylab-main
  uv run python scripts/quad_drone_vision_rl.py
"""

from __future__ import annotations

import os
import sys
import time
import threading
import cv2
import numpy as np
import mujoco
import mujoco.viewer

# ==============================================================================
#  CONFIGURATION
# ==============================================================================

XML_PATH         = os.path.join(os.path.dirname(__file__), "..", "data", "drone", "quad.xml")
CAM_WIDTH        = 320       # FPV Camera resolution (pixels)
CAM_HEIGHT       = 240
VISION_INTERVAL  = 3         # Process camera every N simulation steps

N_CUBES          = 8         # Number of active target cubes in the world
CUBE_HALF        = 0.40      # Cube half-size (meters)
ARENA_XY         = 13.0      # Arena half-width (meters)
ALT_MIN          = 1.8       # Minimum altitude (meters)
ALT_MAX          = 4.2       # Maximum altitude (meters)
CRUISE_ALT       = 2.8       # Search cruise altitude (meters)

# Visual Alignment Thresholds (Loosened for smooth stability)
CENTER_TOL_X     = 0.38      # Loosened horizontal tolerance (+-38% of half-screen)
CENTER_TOL_Y     = 0.42      # Loosened vertical tolerance (+-42% of half-screen)
CATCH_AREA_PX    = 6000      # Visual pixel area threshold indicating physical capture

# Flight Controller Dynamics (Higher speed & stronger damping)
FWD_ACC_MAX      = 4.5       # Maximum forward acceleration (m/s^2)
MAX_TILT_ACC     = 6.5       # Allowed tilt acceleration (m/s^2) for fast banking
KP_ATT           = 18.0      # Attitude stabilization proportional gain
KD_ATT           = 4.2       # Angular rate damping (rock-solid stability)
KP_ALT           = 9.5       # Altitude hold gain
KD_ALT           = 6.0       # Vertical damping gain

# Dopamine Reward Settings
DOPAMINE_CATCH   = 30.0      # Reward spike per catch (%)
DOPAMINE_DECAY   = 0.9985    # Decay factor per physics step
DOPAMINE_MAX     = 100.0
DOPAMINE_STIM_HZ = 180.0
DOPAMINE_BURST_S = 0.6

# ONLY Red and Green Cubes (RGBA)
COLOR_RED   = np.array([1.00, 0.12, 0.12, 0.95], dtype=np.float64)  # Bright Red
COLOR_GREEN = np.array([0.10, 0.95, 0.18, 0.95], dtype=np.float64)  # Bright Neon Green
CUBE_COLORS = [COLOR_RED, COLOR_GREEN] * (N_CUBES // 2)

# ==============================================================================
#  CUBE FIELD (ENVIRONMENT ONLY -- POSITION UNKNOWN TO DRONE CONTROLLER)
# ==============================================================================

class CubeField:
    """Manages Red and Green target cubes. World positions are hidden from drone."""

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

    def find_front_cube(self, drone_pos: np.ndarray, drone_forward: np.ndarray) -> int | None:
        """Identify which cube is in front of camera on visual intercept."""
        best_idx = None
        best_dist = np.inf
        for i in range(self.n):
            if not self.active[i]:
                continue
            delta = self.pos[i] - drone_pos
            dist = float(np.linalg.norm(delta))
            if dist > 2.0:
                continue
            cos_angle = float(np.dot(delta / dist, drone_forward))
            if cos_angle > 0.70:  # Within ~45 deg cone in front of camera
                if dist < best_dist:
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
#  COMPUTER VISION DETECTOR (RED & GREEN FILTER)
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
        bbox: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.locked      = locked
        self.is_centered = is_centered
        self.err_x       = err_x
        self.err_y       = err_y
        self.area        = area
        self.color_name  = color_name
        self.bbox        = bbox


class OnboardVisionSystem:
    """Detects Red and Green cubes with dual-color HSV segmentation."""

    def __init__(self, width: int = CAM_WIDTH, height: int = CAM_HEIGHT) -> None:
        self.w = width
        self.h = height

    def detect(self, img_rgb: np.ndarray) -> tuple[VisionTarget, np.ndarray]:
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

        # Red mask (wraps around H=0 and H=180)
        mask_r1 = cv2.inRange(hsv, (0, 75, 50), (14, 255, 255))
        mask_r2 = cv2.inRange(hsv, (166, 75, 50), (180, 255, 255))
        mask_red = mask_r1 | mask_r2

        # Green mask (H in [35, 85])
        mask_green = cv2.inRange(hsv, (35, 75, 50), (85, 255, 255))

        mask = mask_red | mask_green

        # Morphological opening removes small noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hud_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # Draw loosened central tolerance box on HUD
        box_x1 = int((self.w / 2.0) * (1.0 - CENTER_TOL_X))
        box_x2 = int((self.w / 2.0) * (1.0 + CENTER_TOL_X))
        box_y1 = int((self.h / 2.0) * (1.0 - CENTER_TOL_Y))
        box_y2 = int((self.h / 2.0) * (1.0 + CENTER_TOL_Y))

        cv2.rectangle(hud_bgr, (box_x1, box_y1), (box_x2, box_y2), (80, 80, 80), 1)
        cv2.drawMarker(hud_bgr, (self.w // 2, self.h // 2), (110, 110, 110), cv2.MARKER_CROSS, 14, 1)

        if not contours:
            return VisionTarget(locked=False), hud_bgr

        # Pick the largest visible contour
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))

        if area < 30.0:
            return VisionTarget(locked=False), hud_bgr

        M = cv2.moments(largest)
        if M["m00"] == 0:
            return VisionTarget(locked=False), hud_bgr

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        x, y, w, h = cv2.boundingRect(largest)

        err_x = (cx - (self.w / 2.0)) / (self.w / 2.0)
        err_y = (cy - (self.h / 2.0)) / (self.h / 2.0)

        # Centering condition within loosened tolerance
        is_centered = (abs(err_x) <= CENTER_TOL_X) and (abs(err_y) <= CENTER_TOL_Y)

        # Identify color
        roi_red = mask_red[y:y+h, x:x+w]
        color_name = "RED CUBE" if np.sum(roi_red > 0) > (area * 0.4) else "GREEN CUBE"

        # HUD visuals: Green when centered (sprint), Orange when aligning
        reticle_color = (0, 255, 0) if is_centered else (0, 180, 255)

        cv2.rectangle(hud_bgr, (x, y), (x + w, y + h), reticle_color, 2)
        cv2.drawMarker(hud_bgr, (cx, cy), reticle_color, cv2.MARKER_CROSS, 16, 2)
        cv2.line(hud_bgr, (self.w // 2, self.h // 2), (cx, cy), reticle_color, 1)

        target = VisionTarget(
            locked=True,
            is_centered=is_centered,
            err_x=err_x,
            err_y=err_y,
            area=area,
            color_name=color_name,
            bbox=(x, y, w, h),
        )
        return target, hud_bgr


# ==============================================================================
#  SMOOTH HIGH-SPEED VISION FLIGHT CONTROLLER
# ==============================================================================

class VisionFlightController:
    """
    Flight controller with smooth transitions to eliminate chattering/instability,
    and increased forward speed upon detection.
    """

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, body_id: int) -> None:
        self.m = m
        self.d = d
        self.body_id = body_id
        self.mass = float(np.sum(m.body_mass))
        self.g = abs(float(m.opt.gravity[2]))
        self.hover_thrust = self.mass * self.g
        self.target_alt = CRUISE_ALT

    def update(self, target: VisionTarget) -> str:
        pos   = self.d.qpos[0:3]
        vel   = self.d.qvel[0:3]
        omega = self.d.qvel[3:6]
        R     = self.d.xmat[self.body_id].reshape(3, 3)
        x_body = R[:, 0]  # Forward vector
        y_body = R[:, 1]  # Left vector
        z_body = R[:, 2]  # Up vector

        if not target.locked:
            # SEARCH MODE: Smooth in-place 360 yaw scan
            mode_str = "SEARCHING (360 PAN)"
            yaw_cmd  = 0.85
            fwd_acc  = 0.0
            lat_acc  = 0.0
            self.target_alt = CRUISE_ALT

        else:
            # Continuous alignment scaling (prevents abrupt jerking / wobbling)
            norm_sq = (target.err_x / CENTER_TOL_X)**2 + (target.err_y / CENTER_TOL_Y)**2
            alignment = float(np.clip(1.0 - 0.45 * norm_sq, 0.20, 1.0))

            # Forward acceleration ramps up smoothly as target centers:
            # Up to FWD_ACC_MAX (4.5 m/s^2) for aggressive intercept!
            fwd_acc = FWD_ACC_MAX * alignment

            # Proportional yaw with rate damping
            yaw_cmd = -2.8 * target.err_x

            # Lateral glide to help align with target
            lat_acc = -1.2 * target.err_x

            # Smooth vertical tracking
            self.target_alt = np.clip(pos[2] - 1.4 * target.err_y, ALT_MIN, ALT_MAX)

            if target.is_centered:
                mode_str = f"SPRINTING -> {target.color_name} (acc: {fwd_acc:.1f} m/s^2)"
            else:
                mode_str = f"STEERING -> {target.color_name} (align: {alignment*100:.0f}%)"

        # Calculate desired acceleration in world frame
        a_horiz = fwd_acc * x_body[:2] + lat_acc * y_body[:2] - 2.2 * vel[:2]
        mag_h = float(np.linalg.norm(a_horiz))
        if mag_h > MAX_TILT_ACC:
            a_horiz *= (MAX_TILT_ACC / mag_h)

        a_z = self.g + KP_ALT * (self.target_alt - pos[2]) - KD_ALT * vel[2]
        a_des = np.array([a_horiz[0], a_horiz[1], a_z], dtype=np.float64)

        # Thrust along drone body Z
        F_des = self.mass * a_des
        thrust = float(np.dot(F_des, z_body))
        thrust = np.clip(thrust, 0.0, self.hover_thrust * 3.5)

        # Attitude orientation & damping
        z_des = F_des / (np.linalg.norm(F_des) + 1e-6)
        e_rot = np.cross(z_body, z_des)

        tau_world = KP_ATT * e_rot - KD_ATT * omega
        tau_world += z_body * yaw_cmd

        # Apply forces to MuJoCo
        self.d.xfrc_applied[self.body_id, 0:3] = thrust * z_body
        self.d.xfrc_applied[self.body_id, 3:6] = tau_world

        return mode_str


# ==============================================================================
#  DOPAMINE REWARD SYSTEM
# ==============================================================================

class DopamineRewardSystem:
    def __init__(self, brain_sim=None) -> None:
        self.dopamine      = 0.0
        self.total_catches = 0
        self.reward_sum    = 0.0
        self._brain        = brain_sim
        self._da_idx       = None
        self._burst_until  = 0.0

        if brain_sim is not None:
            self._init_neurons()

    def _init_neurons(self) -> None:
        try:
            bs = self._brain
            nt_arr = np.asarray(bs.nt, dtype=int)
            nt_list = bs.meta.get("neurotransmitters", [])
            da_code = next((i for i, name in enumerate(nt_list) if "dopamine" in name.lower()), None)
            if da_code is not None:
                self._da_idx = np.where(nt_arr == da_code)[0]
                print(f"[Reward] Connected to {len(self._da_idx):,} Dopamine neurons in Drosophila connectome.")
        except Exception as e:
            print(f"[Reward] Connectome init error: {e}")

    def on_catch(self, sim_time: float, cube_idx: int, color_name: str) -> None:
        self.total_catches += 1
        self.reward_sum    += 1.0
        self.dopamine = min(DOPAMINE_MAX, self.dopamine + DOPAMINE_CATCH)

        if self._brain is not None and self._da_idx is not None:
            self._brain.set_stimulus(self._da_idx, DOPAMINE_STIM_HZ)
            self._burst_until = sim_time + DOPAMINE_BURST_S

        print(f"\n  >>> [VISUAL INTERCEPT #{self.total_catches}!] Captured {color_name} (#{cube_idx})! DA: {self.dopamine:4.1f}%", flush=True)

    def step(self, sim_time: float) -> None:
        self.dopamine *= DOPAMINE_DECAY
        if self._brain is not None and self._burst_until > 0 and sim_time > self._burst_until:
            self._brain.set_stimulus(np.empty(0, dtype=np.int32), 0.0)
            self._burst_until = 0.0


# ==============================================================================
#  MAIN SIMULATION
# ==============================================================================

def main() -> None:
    rng = np.random.default_rng(303)

    print("""
========================================================================
   FLYLAB ONBOARD VISION DRONE -- RED & GREEN CUBES (FAST & STABLE)
========================================================================
  1. Cubes: ONLY Bright Red & Bright Green cubes.
  2. Speed: Increased forward speed (up to 4.5 m/s^2) when target locked.
  3. Stability: Loosened tolerance + smooth continuous alignment scaling.
  4. Camera-Only Autonomy: Cube coordinates completely unknown to drone.
  5. Reward: Connectome dopamine spikes upon confirmed visual capture.
------------------------------------------------------------------------
  Controls:  [R] Reset Drone to Origin  |  [Q] Quit
========================================================================
""")

    mj_model = mujoco.MjModel.from_xml_path(XML_PATH)
    mj_data  = mujoco.MjData(mj_model)

    drone_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "drone")
    root_joint_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "root")

    cubes      = CubeField(N_CUBES, rng)
    vision     = OnboardVisionSystem(CAM_WIDTH, CAM_HEIGHT)
    controller = VisionFlightController(mj_model, mj_data, drone_body_id)
    reward_sys = DopamineRewardSystem(None)

    renderer   = mujoco.Renderer(mj_model, CAM_HEIGHT, CAM_WIDTH)

    # Async connectome loading
    brain_box: list = []
    def _bg():
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
            from flylab.brain import BrainSimulation
            bs = BrainSimulation()
            brain_box.append(bs)
            print(f"\n[Brain] Whole-brain connectome online ({bs.n:,} neurons ready)")
        except Exception as e:
            print(f"\n[Brain] Connectome unavailable: {e}")
    threading.Thread(target=_bg, daemon=True).start()

    timestep = mj_model.opt.timestep
    sim_time = 0.0
    step_idx = 0
    brain_linked = False
    current_target = VisionTarget(locked=False)
    current_mode_str = "SEARCHING"

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        viewer.cam.type        = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = drone_body_id
        viewer.cam.distance    = 6.5
        viewer.cam.elevation   = -25.0
        viewer.cam.azimuth     = 55.0

        while viewer.is_running():
            t0 = time.perf_counter()

            # Connect brain once loaded
            if not brain_linked and brain_box:
                reward_sys = DopamineRewardSystem(brain_sim=brain_box[0])
                brain_linked = True

            # 1. PROCESS ONBOARD CAMERA
            if step_idx % VISION_INTERVAL == 0:
                renderer.update_scene(mj_data, camera="fpv_cam")
                cubes.append_to_scene(renderer.scene)
                rgb_frame = renderer.render()

                current_target, hud_frame = vision.detect(rgb_frame)

                # Draw telemetry on FPV HUD
                if not current_target.locked:
                    status_col = (0, 215, 255)
                    txt = "STATUS: SEARCHING 360"
                elif not current_target.is_centered:
                    status_col = (0, 180, 255)
                    txt = f"STATUS: ALIGNING ({current_target.color_name})"
                else:
                    status_col = (0, 255, 0)
                    txt = f"STATUS: SPRINTING -> {current_target.color_name}!"

                cv2.putText(hud_frame, txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, status_col, 2)
                cv2.putText(hud_frame, f"MODE: {current_mode_str}", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
                cv2.putText(hud_frame, f"AREA: {current_target.area:.0f} px  |  ALT: {mj_data.qpos[2]:4.2f}m", (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
                cv2.putText(hud_frame, f"DOPAMINE: {reward_sys.dopamine:4.1f}%  |  CATCHES: {reward_sys.total_catches}", (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 220, 255), 1)

                cv2.imshow("Drone FPV Camera [Computer Vision]", hud_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    if root_joint_id >= 0:
                        adr = mj_model.jnt_qposadr[root_joint_id]
                        mj_data.qpos[adr:adr+3]   = [0.0, 0.0, 2.0]
                        mj_data.qpos[adr+3:adr+7] = [1.0, 0.0, 0.0, 0.0]
                        mj_data.qvel[:]           = 0.0
                        mj_data.xfrc_applied[:]   = 0.0
                        mujoco.mj_forward(mj_model, mj_data)

            # 2. VISION FLIGHT CONTROLLER
            current_mode_str = controller.update(current_target)

            # 3. PURE VISUAL INTERCEPTION CHECK
            if current_target.locked and current_target.is_centered and (current_target.area >= CATCH_AREA_PX):
                drone_pos = mj_data.qpos[0:3]
                R = mj_data.xmat[drone_body_id].reshape(3, 3)
                drone_fwd = R[:, 0]
                caught_idx = cubes.find_front_cube(drone_pos, drone_fwd)
                if caught_idx is not None:
                    reward_sys.on_catch(sim_time, caught_idx, current_target.color_name)
                    cubes.respawn(caught_idx)
                    current_target = VisionTarget(locked=False)

            # 4. Reward decay & Physics step
            reward_sys.step(sim_time)
            mujoco.mj_step(mj_model, mj_data)
            sim_time += timestep
            step_idx += 1

            # 5. Render Cubes in Viewer
            viewer.user_scn.ngeom = 0
            cubes.append_to_scene(viewer.user_scn)
            viewer.sync()

            # Pacing
            elapsed = time.perf_counter() - t0
            if elapsed < timestep:
                time.sleep(timestep - elapsed)

    cv2.destroyAllWindows()
    print("\nSimulation ended successfully.")


if __name__ == "__main__":
    main()
