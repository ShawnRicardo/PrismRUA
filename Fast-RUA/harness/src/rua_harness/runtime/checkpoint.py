"""A pre-action boundary. Worker namespace bytes are decoded only in the confined worker."""

from dataclasses import dataclass
from copy import deepcopy
import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

from rua_harness.kernel.wire import HostUnpickler


class CheckpointReader(HostUnpickler):
    def find_class(self, module, name):
        if (module, name) in {
            (__name__, "TriStateCheckpoint"),
            ("rua_harness.vision.rgbd", "DepthView"),
            ("rua_harness.vision.rgbd", "_Record"),
            ("rua_harness.vision.cameras", "Camera"),
        }:
            return getattr(__import__(module, fromlist=[name]), name)
        return super().find_class(module, name)


@dataclass
class TriStateCheckpoint:
    """Versioned, trusted-host capture of one LIBERO pre-action boundary.

    `next_turn` is the one-based reply to sample next. `step` counts already
    executed control steps. `messages` includes the observation preceding
    that reply, never the reply or the later detection that selected it.
    The simulator, Python session, confined kernel and loop carry separate
    state. Native-loop clients supply history in their inference format.
    Restore into an open, matching episode between tool calls.
    """

    version: int
    task: str
    seed: int
    next_turn: int
    step: int
    messages: list
    simulator: dict
    session: dict
    kernel: dict
    loop: dict

    @classmethod
    def capture(cls, session, kernel, next_turn, messages, loop=None):
        if next_turn < 1 or session.over:
            raise ValueError("capture requires a live pre-action boundary")
        return cls(
            1,
            session.task,
            session.seed,
            next_turn,
            session.step,
            deepcopy(messages),
            session.save_simulator_checkpoint(),
            session.save_checkpoint(),
            kernel.save_checkpoint(),
            deepcopy(loop or {}),
        )

    def write(self, path):
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            try:
                pickle.dump(self, stream, protocol=5)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(stream.name, path)
            finally:
                Path(stream.name).unlink(missing_ok=True)

    @classmethod
    def read(cls, path):
        with Path(path).open("rb") as stream:
            state = CheckpointReader(stream).load()
        if type(state) is not cls or state.version != 1:
            raise ValueError("unrecognized checkpoint")
        return state

    def restore(self, session, kernel):
        if (self.version, self.task, self.seed) != (1, session.task, session.seed):
            raise ValueError("checkpoint does not identify this episode")
        session.restore_simulator_checkpoint(self.simulator)
        kernel.restore_checkpoint(self.kernel)
        session.restore_checkpoint(self.session)
        return deepcopy(self.messages), deepcopy(self.loop)
