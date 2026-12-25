"""Numeric checkpoint for the pinned LIBERO Panda / robosuite controller stack."""

from collections import OrderedDict
import random

import mujoco
import numpy as np


def scalars(value):
    return isinstance(value, (str, int, float, bool, np.generic, np.ndarray)) or value is None


def plain(value):
    if scalars(value):
        return True
    if isinstance(value, (list, tuple)):
        return all(plain(v) for v in value)
    return isinstance(value, dict) and all(isinstance(k, str) and plain(v) for k, v in value.items())


def attributes(obj, names=None):
    return {k: v for k, v in vars(obj).items() if (names is None or k in names) and plain(v)}


def tuple_tree(value):
    return tuple(tuple_tree(x) for x in value) if isinstance(value, (tuple, list)) else value


def encode_fields(v):
    if isinstance(v, np.ndarray) and (v.dtype.hasobject or v.ndim == 0 or v.dtype.kind in "US"):
        return {
            "_array_values": [encode_fields(i) for i in v.flat],
            "shape": list(v.shape),
            "dtype": v.dtype.str,
        }
    if isinstance(v, dict):
        return {k: encode_fields(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [encode_fields(x) for x in v]
    return v


def decode_fields(v):
    if isinstance(v, dict) and "_array_values" in v:
        out = np.empty(tuple(v["shape"]), dtype=np.dtype(v["dtype"]))
        for i, x in enumerate(v["_array_values"]):
            out.flat[i] = decode_fields(x)
        return out
    if isinstance(v, dict):
        return {k: decode_fields(x) for k, x in v.items()}
    if isinstance(v, list):
        return [decode_fields(x) for x in v]
    return v


def objects(sim, robot):
    rs = sim.rs
    out = {
        "env": (rs, ("cur_time", "timestep", "done", "_obs_cache", "_ep_meta")),
        "harness_arm": (robot, None),
    }
    for key, observable in rs._observables.items():
        out["observable/" + key] = (observable, None)
    for key, value in rs.object_states_dict.items():
        out["predicate/" + key] = (value, None)
    for index, arm in enumerate(rs.robots):
        prefix = f"robot{index}/"
        out[prefix] = (arm, ("torques", "_enabled_parts"))
        composite = arm.composite_controller
        out[prefix + "composite"] = (composite, ("_applied_action_dict",))
        for key, controller in composite.part_controllers.items():
            out[prefix + key] = (controller, None)
            for name in ("interpolator", "interpolator_pos", "interpolator_ori"):
                interp = getattr(controller, name, None)
                if interp is not None:
                    out[prefix + key + "/" + name] = (interp, None)
        for key, grip in arm.gripper.items():
            out[prefix + "grip/" + key] = (grip, ("current_action",))
        for name, value in vars(arm).items():
            if name.startswith("recent_"):
                for key, buf in value.items() if isinstance(value, dict) else [("", value)]:
                    out[prefix + name + "/" + key] = (buf, None)
    return out


# mj_step2 integrates qpos after computing the poses used by the controller and renderer.
# Preserve those cached values at the boundary, in addition to the full integration vector.
DERIVED = (
    "xpos",
    "xquat",
    "xmat",
    "xipos",
    "ximat",
    "xanchor",
    "xaxis",
    "geom_xpos",
    "geom_xmat",
    "site_xpos",
    "site_xmat",
    "cam_xpos",
    "cam_xmat",
    "light_xpos",
    "light_xdir",
    "subtree_com",
    "cvel",
    "cinert",
    "cdof",
    "qacc",
    "actuator_force",
    "sensordata",
)
MODEL_FIELDS = (
    "body_pos",
    "body_quat",
    "geom_rgba",
    "site_rgba",
    "site_pos",
    "site_quat",
    "cam_pos",
    "cam_quat",
    "geom_pos",
    "geom_quat",
    "mat_rgba",
)


def save(sim, robot):
    mj, rs = sim.rs.sim, sim.rs
    state = mj.get_state()
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mujoco.mj_stateSize(sim.model, spec))
    mujoco.mj_getState(sim.model, sim.data, integration, spec)
    global_np = list(np.random.get_state())
    global_np[1] = global_np[1].astype(np.int64)  # numeric wire supports signed 64-bit arrays
    return {
        "version": 1,
        "identity": [sim.task, sim.facts["seed"], sim.embodiment, sim.size, sim.profile],
        "qpos": state.qpos.copy(),
        "qvel": state.qvel.copy(),
        "time": state.time,
        "integration": integration,
        "model": {k: getattr(sim.model, k).copy() for k in MODEL_FIELDS},
        "derived": {k: getattr(sim.data, k).copy() for k in DERIVED},
        "step": sim.steps,
        "success": sim.success,
        "drawn": sim.drawn,
        "timings": dict(sim.timings),
        "rng": rs.rng.bit_generator.state,
        "global_np": global_np,
        "global_py": random.getstate(),
        "objects": {
            k: encode_fields(attributes(obj, names)) for k, (obj, names) in objects(sim, robot).items()
        },
    }


def restore(sim, robot, state):
    if state["version"] != 1 or state["identity"] != [
        sim.task,
        sim.facts["seed"],
        sim.embodiment,
        sim.size,
        sim.profile,
    ]:
        raise ValueError("incompatible LIBERO checkpoint")
    for k in MODEL_FIELDS:
        getattr(sim.model, k)[:] = state["model"][k]
    mj = sim.rs.sim
    original = mj.get_state()
    original.qpos[:], original.qvel[:], original.time = state["qpos"], state["qvel"], state["time"]
    mj.set_state(original)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(sim.model, sim.data, state["integration"], spec)
    mj.forward()
    # forward recomputes accelerations / warmstart, restore the actual integration boundary.
    mujoco.mj_setState(sim.model, sim.data, state["integration"], spec)
    for k in DERIVED:
        getattr(sim.data, k)[:] = state["derived"][k]
    for key, (obj, names) in objects(sim, robot).items():
        for field, value in decode_fields(state["objects"][key]).items():
            if field not in vars(obj) or (names is not None and field not in names):
                raise ValueError(f"unexpected checkpoint field {key}/{field}")
            before = getattr(obj, field)
            if isinstance(before, tuple):
                value = tuple(value)
            if isinstance(before, OrderedDict):
                value = OrderedDict(value)
            setattr(obj, field, value)
    sim.steps, sim.success, sim.drawn, sim.timings = (
        state["step"],
        state["success"],
        state["drawn"],
        state["timings"],
    )
    sim.rs.rng.bit_generator.state = state["rng"]
    np.random.set_state(tuple(state["global_np"]))
    random.setstate(tuple_tree(state["global_py"]))
