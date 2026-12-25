"""The LIBERO-PRO simulator server: ``python -m rua_harness.benches.libero.server <fd>``.

Started by the episode side (:class:`rua_harness.benches.session.BenchSession`) with one end of a
socket pair as file descriptor ``fd`` (or kept warm by :mod:`rua_harness.benches.daemon`), in the LIBERO-PRO Python environment.  It answers the
requests of :class:`rua_harness.benches.armserver.ArmServer` (open, observe, state, reach, goto, arc,
home, gripper, wait, close).  Poses are 4x4 in the arm frame (see :mod:`.sim`); the hand's are of
the tool axes.  ``home`` returns the hand to where the episode started.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np

from ..armserver import ArmServer, main as serve_main, prepare  # noqa: F401 - prepare: for the warm server
from . import control, sim as S
from .progress import SceneProgress


class Server(ArmServer):
    floor_z = control.FLOOR_Z
    reach_where = "(the arm's base does not move)"
    #: the base cannot drive closer, and targets 30-35 deg short of straight are common: 9 of 111 moves in
    #: seven libero_test replays (7 reached them), against 10 of 401 in RoboCasa.  A motion that
    #: straightens past them gives way (arm.STRETCH_STOP)
    elbow_room = math.radians(30.0)

    def __init__(self):
        super().__init__()
        self.sim: S.LiberoSim | None = None
        self.robot: control.Robot | None = None
        self.start_tcp: np.ndarray | None = None

    def open(self, task: str, seed: int, size: int = 512, embodiment: str | None = None,
             profile=None, camera_config=None, camera_view=None, camera_seed=None) -> dict:
        t0 = time.time()
        from .profiles import resolve_profile
        options = resolve_profile(profile, task, seed, size=size, embodiment=embodiment,
                                  camera_config=camera_config, camera_view=camera_view, camera_seed=camera_seed)
        if self.sim is None or self.sim.task != task or getattr(self, "sim_options", None) != options:
            if self.sim is not None:
                self.sim.close()
            self.sim = None
            self.sim = S.LiberoSim(task, **options)
            self.sim_options = options
        facts = self.sim.reset(int(seed))
        self.robot = control.Robot(self.sim)
        self.start_tcp = self.sim.tcp()
        self.home_joints = self.sim.arm_joints()
        return {"facts": facts, "start": self.sim.proprio(), "seconds": round(time.time() - t0, 2),
                "level": self.robot.level()}

    def op_scene_progress(self, initialize=False):
        from .progress import SceneProgress

        if initialize:
            if self.sim.steps != 0:
                raise ValueError("initialize scene progress at step zero")
            self.sim.progress_telemetry = SceneProgress(self.sim)
        if self.sim.progress_telemetry is None:
            raise ValueError("scene progress has not been initialized")
        return {"progress": self.sim.progress_telemetry.measure()}

    def op_prism_telemetry(self, initialize=False):
        if initialize:
            if self.sim.steps:
                raise ValueError("PRISM requires a step-zero reference")
            # Use the existing pose and joint measurements, sampling at cell boundaries.
            self.prism_progress = SceneProgress(self.sim)
            self.prism_goals = self.sim.rs.parsed_problem["goal_state"]
            self.prism_targets = [self.sim.rs.get_object(goal[1]) for goal in self.prism_goals]
        rs = self.sim.rs
        truth = [bool(rs._eval_predicate(goal)) for goal in self.prism_goals]
        official = bool(self.sim.env.check_success())
        if all(truth) != official:
            raise ValueError(f"LIBERO BDDL goal conjunction disagrees with check_success: {self.sim.task}")
        progress = self.prism_progress.measure()
        acquired, moved, targets = [], [], []
        gripper = rs.robots[0].gripper
        if isinstance(gripper, dict):
            gripper = next(iter(gripper.values()))
        for goal, target in zip(self.prism_goals, self.prism_targets, strict=True):
            predicate, name = goal[0].lower(), goal[1]
            position = progress["body_displacement_m"].get(getattr(target, "root_body", name), 0.0)
            joints = getattr(target, "joints", ())
            slide = max((progress["slide_m"].get(joint, 0.0) for joint in joints), default=0.0)
            hinge = max((progress["hinge_rad"].get(joint, 0.0) for joint in joints), default=0.0)
            contact_geoms = getattr(target, "contact_geoms", ())
            held = bool(contact_geoms and rs._check_grasp(gripper, contact_geoms))
            if predicate in {"open", "close", "turnon", "turnoff"}:
                acquired.append(slide > 0.015 or hinge > 0.075)
                moved.append(slide > 0.03 or hinge > 0.15)
            else:
                acquired.append(held)
                moved.append(position > 0.05)
            targets.append({"name": name, "position_m": position, "slide_m": slide, "hinge_rad": hinge, "holding": held})
        return {"goals": [[goal[0].lower(), *goal[1:]] for goal in self.prism_goals],
                "goal_truth": truth, "acquired": acquired, "moved": moved, "targets": targets,
                "official_goal": official}

    def op_integration_digest(self):
        from .progress import integration_digest

        return {"digest": integration_digest(self.sim)}

    def op_checkpoint_observation(self):
        """Read native ground truth for the privileged replay verifier."""
        return {"qpos": self.sim.data.qpos.copy(), "qvel": self.sim.data.qvel.copy(),
                "obs": self.sim.observe(), "reward": float(self.sim.success), "done": self.sim.over}

    def home_goal(self) -> np.ndarray:
        return self.start_tcp.copy()


if __name__ == "__main__":
    serve_main(sys.argv[1:], Server())
