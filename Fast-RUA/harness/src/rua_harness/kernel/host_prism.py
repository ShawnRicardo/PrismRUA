"""PRISM kernel transport carrying the failing line from the executing cell."""

import os
import signal
import socket
import subprocess
import time
import traceback
from dataclasses import dataclass
from multiprocessing.connection import Connection

from . import wire
from .host import GRACE_S, ROOT, CallFailed, CellResult, Kernel, Stop, brief

BOOT_PRISM = (
    "import sys; sys.path.insert(0, sys.argv[3]); "
    "from rua_harness.kernel.worker_prism import main; main(sys.argv[1:])"
)


@dataclass
class CellResultPrism(CellResult):
    error_line: int | None = None


class KernelPrism(Kernel):
    def start(self) -> None:
        self.close()
        self.workspace.mkdir(parents=True, exist_ok=True)
        ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.workspace),
            "LANG": "C.UTF-8",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TMPDIR": str(self.workspace),
        }
        with (self.workspace.parent / "worker.err").open("ab") as error_log:
            self.proc = subprocess.Popen(
                [self.python, "-I", "-B", "-c", BOOT_PRISM, str(theirs.fileno()), str(self.workspace),
                 str(ROOT / "src"), str(self.cpu_s), self.proxy],
                pass_fds=(theirs.fileno(),), env=env, cwd=str(self.workspace), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=error_log, start_new_session=True,
            )
        theirs.close()
        self.conn = Connection(ours.detach())
        self.executed_in_worker = False
        self.starts += 1
        deadline = time.monotonic() + 120.0
        while not self.conn.poll(1.0):
            if self.proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"the cell worker did not start (exit {self.proc.poll()}); "
                                   f"see {self.workspace.parent / 'worker.err'}")
        msg = wire.recv_untrusted(self.conn)
        if msg[0] != "ready":
            raise RuntimeError(f"the cell worker sent {msg[0]!r} instead of 'ready'")
        self.sandbox_note = str(msg[2]) if len(msg) > 2 else ""
        self.log({"kind": "worker_start", "pid": msg[1], "start": self.starts, "sandbox": self.sandbox_note})

    def run(self, code: str) -> CellResult:
        restarted = False
        if self.proc is None or self.proc.poll() is not None:
            restarted = self.starts > 0
            self.start()
        t0 = time.monotonic()
        self.executed_in_worker = True
        wire.send(self.conn, ("exec", code))
        calls: list[dict] = []
        last = t0
        interrupted_at = None
        why = ""
        stop_reason = None
        while True:
            now = time.monotonic()
            if interrupted_at is None:
                if now - last > self.idle_s:
                    why = (f"the cell was stopped after {self.idle_s:.0f} s without finishing or calling the "
                           "robot (sleeping or waiting?). Variables defined so far are kept.")
                elif now - t0 > self.total_s:
                    why = (f"the cell was stopped after running {self.total_s / 60:.0f} minutes in all. "
                           "Variables defined so far are kept.")
                if why:
                    self.log({"kind": "cell_interrupt", "why": why})
                    os.kill(self.proc.pid, signal.SIGINT)
                    interrupted_at = now
            elif now - interrupted_at > GRACE_S:
                self._kill()
                self.close()
                self.log({"kind": "worker_killed", "why": why})
                return CellResultPrism("", f"Interrupted: {why.split('. ')[0]}; the Python process did not stop "
                                  "and was restarted: all variables are lost.", stopped=stop_reason is not None,
                                  restarted=True, elapsed=now - t0, calls=calls)
            if not self.conn.poll(1.0):
                if self.proc.poll() is not None:
                    return self._died(t0, calls, restarted, stop_reason)
                continue
            try:
                msg = wire.recv_untrusted(self.conn)
            except (EOFError, OSError):
                return self._died(t0, calls, restarted, stop_reason)
            except Exception as exc:  # noqa: BLE001 - a message the host refuses to read
                self._kill()
                self.close()
                return CellResultPrism("", f"SandboxError: the cell sent something the host does not accept ({exc}); "
                                  "the Python process was restarted: all variables are lost.",
                                  restarted=True, elapsed=time.monotonic() - t0, calls=calls)
            kind = msg[0] if isinstance(msg, tuple) and msg else None
            if kind == "done":
                _, out, err, stopped, _, line = msg
                line = line if type(line) is int and line >= 1 else None
                if why and err and err.startswith("Interrupted"):
                    err = f"Interrupted: {why}"
                return CellResultPrism(str(out), None if err is None else str(err),
                                  stopped=bool(stopped) or stop_reason is not None, restarted=restarted,
                                  elapsed=time.monotonic() - t0, calls=calls, error_line=line)
            if kind != "call" or len(msg) != 5:
                continue
            _, call_id, name, args, kwargs = msg
            if stop_reason is not None:
                wire.send(self.conn, ("stop", stop_reason))
                continue
            t_call = time.monotonic()
            counters_before = self.timing()
            record = {"name": str(name), "t": round(t_call - t0, 3), "args": brief(args, kwargs)}
            try:
                value = self.dispatch(str(name), tuple(args), dict(kwargs))
                if name == "find" and isinstance(value, list):
                    record["mask_count"] = len(value)
                elif name == "gripper" and hasattr(value, "holding"):
                    record["holding"] = value.holding
                    record["gripper_goal"] = getattr(value, "goal", None)
                elif name in ("goto", "arc") and hasattr(value, "reached"):
                    record["reached"] = value.reached
                    record["dry_run"] = getattr(value, "dry_run", False)
                wire.send(self.conn, ("result", call_id, value))
            except Stop as exc:
                stop_reason = str(exc) or "the episode is over"
                record["stop"] = stop_reason
                self.stopped = True
                wire.send(self.conn, ("stop", stop_reason))
            except CallFailed as exc:
                record["error"] = f"{exc.kind}: {exc.text}"[:300]
                wire.send(self.conn, ("error", call_id, exc.kind, exc.text))
            except Exception as exc:  # noqa: BLE001 - a bug on our side must not end the episode
                text = f"robot.{name} failed inside the robot software: {type(exc).__name__}: {exc}"
                record["error"] = text[:300]
                record["traceback"] = traceback.format_exc()[-4000:]
                wire.send(self.conn, ("error", call_id, "RobotError", text))
            elapsed = time.monotonic() - t_call
            record["s"] = round(elapsed, 6)
            counters_after = self.timing()
            for key, value in counters_after.items():
                record[key] = round(max(0.0, value - counters_before.get(key, value)), 6)
            if "simulator_s" in counters_after:
                record["non_sim_s"] = round(max(0.0, elapsed - record["simulator_s"]), 6)
            if "simulator_wait_s" in counters_after:
                record["host_s"] = round(max(0.0, elapsed - record["simulator_wait_s"]), 6)
            self.log({"kind": "robot_call_timing", **record})
            calls.append(record)
            last = time.monotonic()
