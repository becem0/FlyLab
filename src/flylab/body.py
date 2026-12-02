"""Neural-commanded Bitcraze Crazyflie 2 drone simulation in MuJoCo.

Descending-neuron activity provides the forward and turn commands. A separate inner
stabilizer holds altitude and attitude without planning or overriding the flight path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import mujoco

MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "models" / "bitcraze_crazyflie_2" / "crazyflie.xml"


@dataclass
class BodyState:
    """Current neural-commanded and stabilized flight state."""

    position: tuple[float, float, float] = (0.0, 0.0, 0.5)
    heading_deg: float = 0.0
    commanded_heading_deg: float = 0.0
    speed_mm_s: float = 0.0
    distance_mm: float = 0.0
    turn_bias: float = 0.0
    drive: float = 0.0
    behavior: str = "stabilized / no command"
    sim_time_s: float = 0.0


class FlyBody:
    """MuJoCo Crazyflie wrapper with neural flight commands and a stability controller."""

    def __init__(
        self,
        *,
        timestep: float = 1e-3,
        camera_res: tuple[int, int] = (720, 980),
        output_fps: int = 24,
        base_frequency: float = 12.0,
    ) -> None:
        self.timestep = timestep
        self.base_frequency = base_frequency

        # Load Bitcraze Crazyflie 2 model in MuJoCo
        if MODEL_PATH.exists():
            self.mj_model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        else:
            raise FileNotFoundError(f"Crazyflie model file not found at {MODEL_PATH}")

        self._body_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "crazyflie"
        )
        self.mj_model.opt.timestep = timestep
        self.mj_data = mujoco.MjData(self.mj_model)
        self._mass = float(np.sum(self.mj_model.body_mass))
        self._commanded_heading = 0.0

        # Offscreen Renderer setup for tracking camera
        self.camera_res = camera_res
        self.renderer = mujoco.Renderer(self.mj_model, height=camera_res[0], width=camera_res[1])

        self.reset()

        self._prev_pos = self._get_position()
        self._distance = 0.0
        self._speed = 0.0
        self.state = BodyState()
        self._last_frame: np.ndarray | None = None

    # ------------------------------------------------------------------ helpers
    def _get_position(self) -> np.ndarray:
        return np.asarray(self.mj_data.qpos[:3], dtype=float).copy()

    def _heading_deg(self) -> float:
        # Extract quaternion (w, x, y, z) from qpos[3:7]
        q = self.mj_data.qpos[3:7]
        if not np.any(q):
            return 0.0
        w, x, y, z = q
        fwd_x = 1.0 - 2.0 * (y * y + z * z)
        fwd_y = 2.0 * (x * y + w * z)
        return float(np.degrees(np.arctan2(fwd_y, fwd_x)))

    def _euler_angles(self) -> tuple[float, float, float]:
        w, x, y, z = self.mj_data.qpos[3:7]
        roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        sin_pitch = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
        pitch = np.arcsin(sin_pitch)
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return float(roll), float(pitch), float(yaw)

    @staticmethod
    def _angle_error(target: float, current: float) -> float:
        return float(np.arctan2(np.sin(target - current), np.cos(target - current)))

    def _stabilization_step(self) -> None:
        """Apply neural movement commands and stabilize altitude and attitude."""
        position = self._get_position()
        velocity = self.mj_data.qvel[:3].copy()
        roll, pitch, yaw = self._euler_angles()
        turn_strength = min(1.0, self.state.drive)
        turn_rate = np.clip(
            self.state.turn_bias * turn_strength * 3.0, -1.2, 1.2
        )
        self._commanded_heading += turn_rate * self.timestep
        self._commanded_heading = float(
            np.arctan2(np.sin(self._commanded_heading), np.cos(self._commanded_heading))
        )

        forward_acceleration = 0.55 * self.state.drive
        desired_acceleration = np.array([
            np.cos(yaw) * forward_acceleration - 0.8 * velocity[0],
            np.sin(yaw) * forward_acceleration - 0.8 * velocity[1],
            np.clip(4.0 * (0.5 - position[2]) - 2.5 * velocity[2], -2.0, 2.0),
        ])
        desired_acceleration[:2] = np.clip(desired_acceleration[:2], -1.2, 1.2)
        desired_acceleration[2] = np.clip(desired_acceleration[2], -2.0, 2.0)

        rotation = self.mj_data.xmat[self._body_id].reshape(3, 3)
        angular_velocity = rotation @ self.mj_data.qvel[3:6]
        desired_torque = np.array([
            -0.0010 * roll - 0.00025 * angular_velocity[0],
            -0.0010 * pitch - 0.00025 * angular_velocity[1],
            0.0004 * self._angle_error(self._commanded_heading, yaw)
            - 0.00012 * angular_velocity[2],
        ])
        self.mj_data.xfrc_applied[self._body_id, :3] = self._mass * (
            desired_acceleration + np.array([0.0, 0.0, 9.81])
        )
        self.mj_data.xfrc_applied[self._body_id, 3:6] = desired_torque
        self.mj_data.ctrl[:] = 0.0
        self.state.commanded_heading_deg = float(np.degrees(self._commanded_heading))

    # -------------------------------------------------------------------- drive
    def set_descending_drive(self, left_hz: float, right_hz: float, reference_hz: float = 12.0) -> None:
        """Map left/right descending activity to forward and turn commands."""
        left = max(0.0, float(left_hz))
        right = max(0.0, float(right_hz))
        total = left + right
        ref = max(1e-6, reference_hz * 2.0)
        drive = float(np.clip(total / ref, 0.0, 1.8))
        bias = 0.0 if total < 1e-6 else float(np.clip((right - left) / total, -1.0, 1.0))

        self.state.drive = drive
        self.state.turn_bias = bias
        if drive < 0.12:
            self.state.behavior = "stabilized / no command"
        elif abs(bias) > 0.35:
            self.state.behavior = "neural turn command"
        else:
            self.state.behavior = "neural forward command"

    # --------------------------------------------------------------------- step
    def step(self, n_steps: int = 1) -> bool:
        """Step the MuJoCo simulation of the Crazyflie 2 drone."""
        for _ in range(n_steps):
            self._stabilization_step()
            mujoco.mj_step(self.mj_model, self.mj_data)

        pos = self._get_position()
        delta = pos - self._prev_pos
        dt = self.timestep * n_steps
        self._speed = float(np.linalg.norm(delta[:2]) / dt * 1000.0) if dt > 0 else 0.0  # mm/s
        self._distance += float(np.linalg.norm(delta[:2]) * 1000.0)  # mm
        self._prev_pos = pos

        st = self.state
        st.position = (float(pos[0]), float(pos[1]), float(pos[2]))
        st.heading_deg = self._heading_deg()
        st.speed_mm_s = self._speed
        st.distance_mm = self._distance
        st.sim_time_s = float(self.mj_data.time)

        return True

    def latest_frame(self) -> np.ndarray | None:
        """Render the Crazyflie 2 drone tracking camera view."""
        try:
            self.renderer.update_scene(self.mj_data, camera="trackcam")
            img = self.renderer.render()
            self._last_frame = img
            return img
        except Exception:
            return self._last_frame

    def reset(self) -> None:
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        # Set initial altitude z = 0.5 meters
        self.mj_data.qpos[:3] = [0.0, 0.0, 0.5]
        self.mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self._prev_pos = self._get_position()
        self._distance = 0.0
        self._speed = 0.0
        self._commanded_heading = 0.0
        self.mj_data.ctrl[:] = 0.0
        self.mj_data.xfrc_applied[:] = 0.0
        self.state = BodyState()

    def close(self) -> None:
        pass
