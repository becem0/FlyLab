"""Interactive MuJoCo viewer for the stabilized Bitcraze Crazyflie 2 drone."""

from __future__ import annotations

import time
import mujoco
import mujoco.viewer

from flylab.body import FlyBody
from flylab.engine import DEFAULT_PRESET, EngineConfig, SimulationEngine


def main() -> None:
    print("=========================================================")
    print("  Bitcraze Crazyflie 2 Drone MuJoCo Simulation Viewer")
    print("=========================================================")
    print("\nInitializing Bitcraze Crazyflie 2 drone model...")

    drone = FlyBody()
    brain = SimulationEngine(EngineConfig(enable_body=False))
    brain.apply_preset(DEFAULT_PRESET)
    brain_steps = max(1, int(round(10.0 / brain.brain.p.dt)))
    body_steps = max(
        1,
        int(round(brain_steps * brain.brain.p.dt * 1e-3 / drone.timestep)),
    )
    cycle_seconds = brain_steps * brain.brain.p.dt * 1e-3

    print("\nDrone and connectome initialized successfully.")
    print("\nNeural flight:")
    print("  Sensory input drives the connectome; descending-neuron output commands the drone.")
    print("  The stabilizer holds altitude and attitude without choosing the path.")
    print("  Close the viewer window to exit.")
    print("\nLaunching native 3D MuJoCo viewport...\n")

    # Launch native MuJoCo passive 3D viewer
    with mujoco.viewer.launch_passive(drone.mj_model, drone.mj_data) as viewer:
        # Sync viewer camera
        viewer.cam.distance = 2.5
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 45

        step_count = 0
        while viewer.is_running():
            step_start = time.perf_counter()

            for _ in range(brain_steps):
                brain.brain.step()
            drone.set_descending_drive(*brain.descending_drive_rates_hz())
            drone.step(body_steps)

            viewer.sync()

            step_count += 1
            if step_count % 20 == 0:
                pos = drone.state.position
                print(
                    f"[Drone Telemetry] Pos: ({pos[0]:.2f}m, {pos[1]:.2f}m, {pos[2]:.2f}m) | "
                    f"Heading: {drone.state.heading_deg:.0f}° | Speed: {drone.state.speed_mm_s:.1f} mm/s | "
                    f"Command heading: {drone.state.commanded_heading_deg:.0f}° | "
                    f"Behavior: {drone.state.behavior}"
                )

            # Match each 10 ms brain/body integration chunk.
            elapsed = time.perf_counter() - step_start
            if elapsed < cycle_seconds:
                time.sleep(cycle_seconds - elapsed)

    drone.close()
    print("\nSimulation closed successfully.")


if __name__ == "__main__":
    main()
