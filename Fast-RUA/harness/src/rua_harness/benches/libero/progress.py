"""Task-independent scene motion from named MuJoCo bodies and joints."""

from hashlib import sha256

import mujoco
import numpy as np


class SceneProgress:
    def __init__(self, sim):
        self.sim = sim
        model = sim.model
        roots = {model.body(arm.robot_model.root_body).id for arm in sim.rs.robots}
        robot = {0: False}
        for body in range(1, model.nbody):
            robot[body] = body in roots or robot[int(model.body_parentid[body])]
        self.bodies = [i for i in range(1, model.nbody) if not robot[i]]
        self.joints = {
            int(kind): [
                i
                for i in range(model.njnt)
                if model.jnt_type[i] == kind and not robot[int(model.jnt_bodyid[i])]
            ]
            for kind in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE)
        }
        self.positions = sim.data.xpos[self.bodies].copy()
        self.qpos = sim.data.qpos.copy()
        self.body_max = np.zeros(len(self.bodies))
        self.joint_max = {kind: np.zeros(len(joints)) for kind, joints in self.joints.items()}

    def measure(self):
        sim, model = self.sim, self.sim.model
        distance = np.linalg.norm(sim.data.xpos[self.bodies] - self.positions, axis=1)
        np.maximum(self.body_max, distance, out=self.body_max)
        bodies = {model.body(i).name: float(d) for i, d in zip(self.bodies, distance, strict=True)}
        joints = {}
        for label, kind in (
            ("slide_m", mujoco.mjtJoint.mjJNT_SLIDE),
            ("hinge_rad", mujoco.mjtJoint.mjJNT_HINGE),
        ):
            ids = self.joints[int(kind)]
            indices = model.jnt_qposadr[ids]
            delta = np.abs(sim.data.qpos[indices] - self.qpos[indices])
            peak = self.joint_max[int(kind)]
            np.maximum(peak, delta, out=peak)
            joints[label] = {model.joint(i).name: float(d) for i, d in zip(ids, delta, strict=True)}
            joints["peak_" + label] = {
                model.joint(i).name: float(d) for i, d in zip(ids, peak, strict=True)
            }
        return {
            "body_displacement_m": bodies,
            "peak_body_displacement_m": {
                model.body(i).name: float(d) for i, d in zip(self.bodies, self.body_max, strict=True)
            },
            **joints,
        }

    def update(self):
        sim, model = self.sim, self.sim.model
        np.maximum(
            self.body_max,
            np.linalg.norm(sim.data.xpos[self.bodies] - self.positions, axis=1),
            out=self.body_max,
        )
        for kind, ids in self.joints.items():
            indices = model.jnt_qposadr[ids]
            peak = self.joint_max[kind]
            np.maximum(peak, np.abs(sim.data.qpos[indices] - self.qpos[indices]), out=peak)


def integration_digest(sim):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mujoco.mj_stateSize(sim.model, spec))
    mujoco.mj_getState(sim.model, sim.data, values, spec)
    return sha256(values.tobytes()).hexdigest()
