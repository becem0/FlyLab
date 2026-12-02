"""
scripts/fly_drone_rl.py  —  Autonomous Fly Drone · Dopamine RL Reward

The fly hovers autonomously via applied forces on its thorax, seeks
randomly-placed 3D cubes, and earns a dopamine reward for every catch.

Biological basis:
  Dopamine neurons (DANs / PAM cluster) in the fly brain encode reward
  prediction error — the same function as in mammalian RL systems.
  When the fly catches a cube, we stimulate these neurons directly in
  the connectome, closing the loop: sensory event -> spike -> reward.

RL framework:
  State  : fly position, velocity, nearest-cube direction + distance
  Action : (Fx, Fy, Fz) forces applied to thorax  [PD controller now;
            swap DroneController.apply() for a neural policy later]
  Reward : +1 per catch  ->  dopamine burst in brain sim
  Decay  : dopamine level decays between catches (temporal discounting)

Controls (terminal, no Enter needed):
  R   Reset fly to origin
  Q   Quit

Usage:
  cd flylab-main
  uv run python scripts/fly_drone_rl.py
"""

from __future__ import annotations

import os
import sys
import time
import threading
import numpy as np
import mujoco
import mujoco.viewer
from flygym.compose import FlatGroundWorld
from flygym.simulation import Simulation
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    CPGController,
    PreprogrammedSteps,
    apply_locomotion_action,
    get_default_locomotion_dof_order,
    make_locomotion_fly,
    make_tripod_cpg_network,
)

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

# World
N_CUBES       = 8        # number of target cubes alive at once
CUBE_HALF     = 1.5      # cube half-size (mm) — visible at fly scale
CATCH_RADIUS  = 4.0      # mm — proximity to trigger a catch
ARENA_XY      = 35.0     # mm — arena half-width in XY
HOVER_HEIGHT  = 6.0      # mm — target altitude above ground
TIMESTEP      = 2e-4     # s  — MuJoCo physics timestep

# Autonomous PD controller (replace .apply() with a neural net for full RL)
KP_XY         = 1.8      # proportional gain  — XY navigation
KD_XY         = 0.9      # derivative gain    — XY damping
KP_Z          = 3.5      # proportional gain  — altitude hold
KD_Z          = 1.2      # derivative gain    — altitude damping
MAX_XY_FORCE  = 12.0     # N cap on lateral thrust (prevents runaway)

# Leg CPG — low amplitude gives mid-air "flying" leg animation
CPG_AMP       = 0.35     # 0 = legs hang, 1 = full walking stride
CPG_FREQ_HZ   = 7.0      # Hz tripod gait frequency in hover mode

# Reward / Dopamine
DOPAMINE_CATCH   = 28.0  # % increase per catch
DOPAMINE_DECAY   = 0.9994  # per-step decay (~6 s half-life at TIMESTEP=2e-4)
DOPAMINE_MAX     = 100.0
DOPAMINE_STIM_HZ = 180.0  # Hz to stimulate DA neurons on catch
DOPAMINE_BURST_S = 0.6    # s — duration of DA burst in brain sim

# Display
STATS_PERIOD  = 250       # simulation steps between terminal updates

# Cube colours (RGBA, 0-1) — one per cube, cycled if N_CUBES > 8
CUBE_COLORS: list[list[float]] = [
    [1.00, 0.22, 0.22, 0.95],  # red
    [1.00, 0.58, 0.08, 0.95],  # orange
    [0.95, 0.90, 0.10, 0.95],  # yellow
    [0.18, 0.88, 0.22, 0.95],  # green
    [0.08, 0.72, 1.00, 0.95],  # cyan
    [0.28, 0.32, 1.00, 0.95],  # blue
    [0.78, 0.18, 0.95, 0.95],  # purple
    [1.00, 0.38, 0.68, 0.95],  # pink
]

# ══════════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────────────────
#  Cube Field  —  visual cubes rendered via viewer.user_scn (no physics body)
# ─────────────────────────────────────────────────────────────────────────────

class CubeField:
    """
    Manages N target cubes as pure visual objects in the MuJoCo viewer scene.

    Cubes are rendered via viewer.user_scn (MjvScene geoms) so we avoid
    any XML/model modification. Catch detection is distance-based.
    """

    def __init__(self, n: int, rng: np.random.Generator) -> None:
        self.n      = n
        self.rng    = rng
        self.pos    = self._random_positions(n)   # (n, 3)  world XYZ in mm
        self.active = np.ones(n, dtype=bool)
        self.colors = [
            np.array(CUBE_COLORS[i % len(CUBE_COLORS)], dtype=np.float64)
            for i in range(n)
        ]

    def _random_positions(self, n: int) -> np.ndarray:
        xy = self.rng.uniform(-ARENA_XY, ARENA_XY, (n, 2))
        z  = self.rng.uniform(HOVER_HEIGHT - 2.0, HOVER_HEIGHT + 5.0, (n, 1))
        return np.hstack([xy, z])

    def respawn(self, i: int) -> None:
        """Move caught cube to a fresh random location."""
        self.pos[i]    = self._random_positions(1)[0]
        self.active[i] = True

    def nearest(self, fly_pos: np.ndarray) -> tuple[int, float, np.ndarray]:
        """Return (index, distance, position) of nearest active cube."""
        best_i, best_d = -1, np.inf
        for i in range(self.n):
            if self.active[i]:
                d = float(np.linalg.norm(self.pos[i] - fly_pos))
                if d < best_d:
                    best_i, best_d = i, d
        target = self.pos[best_i].copy() if best_i >= 0 else fly_pos.copy()
        return best_i, best_d, target

    def check_catches(self, fly_pos: np.ndarray) -> list[int]:
        """Return indices of cubes within CATCH_RADIUS and mark inactive."""
        caught = []
        for i in range(self.n):
            if self.active[i] and np.linalg.norm(self.pos[i] - fly_pos) < CATCH_RADIUS:
                self.active[i] = False
                caught.append(i)
        return caught

    def render(self, user_scn: mujoco.MjvScene) -> None:
        """Write current cubes into the viewer user scene (called each frame)."""
        user_scn.ngeom = 0
        for i in range(self.n):
            if not self.active[i]:
                continue
            if user_scn.ngeom >= user_scn.maxgeom:
                break
            g = user_scn.geoms[user_scn.ngeom]
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_BOX,
                np.full(3, CUBE_HALF, dtype=np.float64),
                self.pos[i].astype(np.float64),
                np.eye(3, dtype=np.float64).flatten(),
                self.colors[i],
            )
            user_scn.ngeom += 1


# ─────────────────────────────────────────────────────────────────────────────
#  Dopamine Reward System
# ─────────────────────────────────────────────────────────────────────────────

def _da_bar(level: float, width: int = 15) -> str:
    filled = round(level / DOPAMINE_MAX * width)
    return "[" + "#" * filled + "." * (width - filled) + "]"


class DopamineReward:
    """
    Tracks the RL reward signal as a biologically grounded dopamine level.

    On each catch:
      * dopamine_level  +=  DOPAMINE_CATCH   (immediate reward)
      * brain DA neurons are stimulated at DOPAMINE_STIM_HZ for DOPAMINE_BURST_S
      * dopamine_level decays toward 0 (temporal discounting)

    The dopamine signal can feed directly into a policy gradient:
        L = -log pi(a|s) * G   where G = dopamine_level
    """

    def __init__(self, brain_sim=None) -> None:
        self.dopamine      = 0.0
        self.total_catches = 0
        self.reward_sum    = 0.0
        self._brain        = brain_sim
        self._da_idx: np.ndarray | None = None
        self._burst_until  = 0.0

        if brain_sim is not None:
            self._find_da_neurons()

    def _find_da_neurons(self) -> None:
        # Use the already-loaded BrainSimulation data directly — no file I/O needed
        try:
            bs      = self._brain
            nt_arr  = np.asarray(bs.nt, dtype=int)
            nt_list = bs.meta.get("neurotransmitters", [])  # e.g. ['acetylcholine',...,'dopamine',...]
            da_code = next(
                (i for i, name in enumerate(nt_list)
                 if "dopamine" in name.lower() or name.lower() in ("da", "dopa")),
                None,
            )
            if da_code is not None:
                self._da_idx = np.where(nt_arr == da_code)[0]
                print(f"[DA] {len(self._da_idx):,} dopamine neurons (code {da_code}) ready")
            else:
                print(f"[DA] 'dopamine' not in neurotransmitter list: {nt_list}")
        except Exception as exc:
            print(f"[DA] Neuron data unavailable: {exc}")

    def catch(self, sim_time: float) -> None:
        self.total_catches += 1
        self.reward_sum    += 1.0
        self.dopamine = min(DOPAMINE_MAX, self.dopamine + DOPAMINE_CATCH)

        # Stimulate dopamine neurons in the connectome
        if self._brain is not None and self._da_idx is not None:
            self._brain.set_stimulus(self._da_idx, DOPAMINE_STIM_HZ)
            self._burst_until = sim_time + DOPAMINE_BURST_S

        bar = _da_bar(self.dopamine)
        print(
            f"\n  *** CATCH #{self.total_catches}!  "
            f"DA {bar} {self.dopamine:5.1f}%  "
            f"[t={sim_time:.1f}s]",
            flush=True,
        )

    def step(self, sim_time: float) -> None:
        self.dopamine *= DOPAMINE_DECAY
        # End DA burst
        if (self._brain is not None
                and self._burst_until > 0
                and sim_time > self._burst_until):
            self._brain.set_stimulus(np.empty(0, dtype=np.int32), 0.0)
            self._burst_until = 0.0


# ─────────────────────────────────────────────────────────────────────────────
#  Autonomous Drone Controller  (PD — replace .apply() with an RL policy)
# ─────────────────────────────────────────────────────────────────────────────

class DroneController:
    """
    PD controller that applies external forces to the thorax body.

    xfrc_applied[thorax_id] = [Fx, Fy, Fz, 0, 0, 0]  (world frame, Newtons)

    Fz  = m*g (hover) + Kp*(z_target - z) - Kd*vz
    Fxy = Kp*(target_xy - pos_xy) - Kd*vel_xy   (capped at MAX_XY_FORCE)

    To add a neural policy, override .apply() with your model's action output.
    """

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        mj_data: mujoco.MjData,
        thorax_id: int,
    ) -> None:
        self._m   = mj_model
        self._d   = mj_data
        self._tid = thorax_id
        self.mass    = float(mj_model.body_subtreemass[1]) if mj_model.nbody > 1 else 1e-6
        self.hover_f = self.mass * abs(float(mj_model.opt.gravity[2]))
        print(f"[Drone] mass={self.mass*1e6:.2f}ug  hover_force={self.hover_f*1e6:.2f}uN")

    def pos(self) -> np.ndarray:
        return self._d.xpos[self._tid].copy()

    def vel(self) -> np.ndarray:
        # cvel layout: [wx,wy,wz, vx,vy,vz]; we want linear part
        return self._d.cvel[self._tid, 3:6].copy()

    def apply(self, target: np.ndarray) -> None:
        """Compute and inject forces toward target position."""
        p  = self.pos()
        v  = self.vel()

        # XY navigation PD
        dxy = target[:2] - p[:2]
        fxy = KP_XY * dxy - KD_XY * v[:2]
        mag = float(np.linalg.norm(fxy))
        if mag > MAX_XY_FORCE:
            fxy *= MAX_XY_FORCE / mag

        # Altitude hold PD
        dz = HOVER_HEIGHT - p[2]
        fz = self.hover_f + KP_Z * dz - KD_Z * float(v[2])

        self._d.xfrc_applied[self._tid, :] = [fxy[0], fxy[1], fz, 0.0, 0.0, 0.0]


# ─────────────────────────────────────────────────────────────────────────────
#  Optional brain simulation loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_brain_background(result: list) -> None:
    """Loads BrainSimulation in a daemon thread; appends instance to result."""
    try:
        sys.path.insert(
            0, os.path.join(os.path.dirname(__file__), "..", "src")
        )
        from flylab.brain import BrainSimulation  # type: ignore

        bs = BrainSimulation()
        result.append(bs)
        print(f"\n[Brain] Loaded — {bs.n:,} neurons ready  ")
    except Exception as exc:
        print(f"\n[Brain] Not loaded ({exc})  ")


# ─────────────────────────────────────────────────────────────────────────────
#  Keyboard listener  (Windows: msvcrt / Unix: termios)
# ─────────────────────────────────────────────────────────────────────────────

_kb_flags: dict[str, bool] = {"reset": False, "quit": False}


def _key_listener() -> None:
    if sys.platform == "win32":
        import msvcrt
        while not _kb_flags["quit"]:
            if msvcrt.kbhit():
                ch = msvcrt.getwch().lower()
                if ch == "r":
                    _kb_flags["reset"] = True
                elif ch == "q":
                    _kb_flags["quit"] = True
            time.sleep(0.03)
    else:
        import tty, termios
        fd  = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            while not _kb_flags["quit"]:
                ch = sys.stdin.read(1).lower()
                if ch == "r":
                    _kb_flags["reset"] = True
                elif ch == "q":
                    _kb_flags["quit"] = True
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    rng = np.random.default_rng()

    print("""
+=======================================================+
|   FlyLab RL Demo -- Autonomous Fly Drone              |
|                                                       |
|   Fly hovers -> seeks cubes -> earns dopamine reward  |
|   R = reset position    Q = quit                      |
+=======================================================+
""")

    # ── 1. Build fly simulation ────────────────────────────────────────────
    print("[1/4] Building NeuroMechFly body in MuJoCo...")
    fly   = make_locomotion_fly(colorize=True)
    world = FlatGroundWorld()
    world.add_fly(
        fly,
        spawn_position=[0.0, 0.0, HOVER_HEIGHT],
        spawn_rotation=Rotation3D("quat", [1.0, 0.0, 0.0, 0.0]),
        add_ground_contact_sensors=True,
    )
    sim = Simulation(world, timestep=TIMESTEP)
    sim.reset()

    mj_model = sim.mj_model
    mj_data  = sim.mj_data

    # Find thorax body for camera tracking + force application
    thorax_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "nmf/c_thorax")
    if thorax_id < 0:
        for i in range(mj_model.nbody):
            name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
            if "thorax" in name.lower():
                thorax_id = i
                break
    print(f"   Thorax body id: {thorax_id}")

    # Find root joint to allow position reset
    root_jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "nmf/0")

    # ── 2. CPG — low amplitude for mid-air leg animation ──────────────────
    print("[2/4] Initialising CPG (hover leg animation)...")
    cpg = make_tripod_cpg_network(TIMESTEP, intrinsic_frequency=CPG_FREQ_HZ)
    cpg_ctrl = CPGController(
        cpg_network=cpg,
        preprogrammed_steps=PreprogrammedSteps(),
        output_dof_order=get_default_locomotion_dof_order(),
    )
    cpg.reset()
    cpg.intrinsic_amps  = np.full(6, CPG_AMP)
    cpg.intrinsic_freqs = np.full(6, CPG_FREQ_HZ)

    # ── 3. Cube field & systems ────────────────────────────────────────────
    print(f"[3/4] Spawning {N_CUBES} target cubes in +-{ARENA_XY:.0f}mm arena...")
    cubes  = CubeField(N_CUBES, rng)
    drone  = DroneController(mj_model, mj_data, thorax_id)
    reward = DopamineReward(brain_sim=None)   # brain connected later

    # Load brain asynchronously (takes ~15 s for Numba JIT + 122 MB load)
    brain_result: list = []
    threading.Thread(
        target=_load_brain_background,
        args=(brain_result,),
        daemon=True,
    ).start()

    # Keyboard listener
    threading.Thread(target=_key_listener, daemon=True).start()

    tau_ms = -TIMESTEP / np.log(DOPAMINE_DECAY) * 1e3
    print("[4/4] Launching MuJoCo viewer window...\n")
    print(f"  Hover altitude  : {HOVER_HEIGHT} mm")
    print(f"  Catch radius    : {CATCH_RADIUS} mm")
    print(f"  Arena           : {ARENA_XY*2:.0f} x {ARENA_XY*2:.0f} mm")
    print(f"  Dopamine half-life : {tau_ms * np.log(2):.0f} ms")
    print()

    sim_time        = 0.0
    step_count      = 0
    brain_connected = False

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:

        # Camera: wider to see the whole arena; tracks thorax
        viewer.cam.type        = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = thorax_id
        viewer.cam.distance    = 80.0
        viewer.cam.elevation   = -38.0
        viewer.cam.azimuth     = 55.0

        while viewer.is_running() and not _kb_flags["quit"]:
            t0 = time.perf_counter()

            # ── Connect brain sim once it finishes loading ───────────────
            if not brain_connected and brain_result:
                reward = DopamineReward(brain_sim=brain_result[0])
                brain_connected = True

            # ── Handle keyboard reset ────────────────────────────────────
            if _kb_flags["reset"]:
                _kb_flags["reset"] = False
                if root_jid >= 0:
                    adr = mj_model.jnt_qposadr[root_jid]
                    mj_data.qpos[adr:adr + 3]  = [0.0, 0.0, HOVER_HEIGHT]
                    mj_data.qpos[adr+3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
                    mj_data.qvel[:] = 0.0
                    mujoco.mj_forward(mj_model, mj_data)
                print("\r[RESET] Fly returned to origin                    ")

            # ── Fly position ─────────────────────────────────────────────
            fly_pos = drone.pos()

            # ── Find nearest cube & navigate ─────────────────────────────
            cube_i, cube_dist, cube_target = cubes.nearest(fly_pos)
            if cube_i >= 0:
                drone.apply(cube_target)
            else:
                # All caught — hover in place
                drone.apply(fly_pos)

            # ── Catch detection ──────────────────────────────────────────
            for i in cubes.check_catches(fly_pos):
                reward.catch(sim_time)
                cubes.respawn(i)

            # ── Reward step (decay + end DA burst) ───────────────────────
            reward.step(sim_time)

            # ── CPG -> leg actuators ─────────────────────────────────────
            action = cpg_ctrl.step()
            apply_locomotion_action(sim, fly.name, action)

            # ── Physics step ─────────────────────────────────────────────
            sim.step()
            sim_time  += TIMESTEP
            step_count += 1

            # ── Update cube visuals in viewer scene ───────────────────────
            cubes.render(viewer.user_scn)

            # ── Sync viewer ───────────────────────────────────────────────
            viewer.sync()

            # ── Terminal stats ────────────────────────────────────────────
            if step_count % STATS_PERIOD == 0:
                bar = _da_bar(reward.dopamine)
                print(
                    f"\r  t={sim_time:7.1f}s | "
                    f"Catches: {reward.total_catches:4d} | "
                    f"DA {bar} {reward.dopamine:5.1f}% | "
                    f"->cube {cube_dist:5.1f}mm | "
                    f"pos ({fly_pos[0]:+6.1f}, {fly_pos[1]:+6.1f}, {fly_pos[2]:5.2f})mm",
                    end="",
                    flush=True,
                )

            # ── Real-time pacing ──────────────────────────────────────────
            elapsed = time.perf_counter() - t0
            if elapsed < TIMESTEP:
                time.sleep(TIMESTEP - elapsed)

    _kb_flags["quit"] = True

    # ── Session summary ────────────────────────────────────────────────────
    print(f"\n\n{'='*58}")
    print(f"  Session complete")
    print(f"  Duration          : {sim_time:.1f} s simulated")
    print(f"  Total catches     : {reward.total_catches}")
    print(f"  Reward sum        : {reward.reward_sum:.1f}")
    rate = reward.total_catches / max(sim_time, 1e-9)
    print(f"  Catch rate        : {rate:.3f} catches/s")
    print(f"  Final dopamine    : {reward.dopamine:.1f}%")
    print(f"{'='*58}\n")


if __name__ == "__main__":
    main()
