"""PRISM worker with the standard sandbox and structured cell-local error lines."""

import ast
import importlib
import linecache
import os
import resource
import signal
import sys
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

from . import wire
from .sandbox import landlock, seccomp_lockdown
from .worker import MEMORY_CAP, CellTimeout, EpisodeStopped, Worker, _Capture, _cell_traceback


class WorkerPrism(Worker):
    def run_cell(self, code: str) -> tuple[str, str | None, bool, int | None]:
        """Return the usual feedback plus a line from this cell only."""
        self.cell_index += 1
        filename = f"<cell {self.cell_index}>"
        linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
        capture = _Capture()
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = capture
        error = None
        error_line = None
        stopped = False

        def on_cpu_limit(signum, frame):
            raise CellTimeout()

        signal.signal(signal.SIGPROF, on_cpu_limit)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.setitimer(signal.ITIMER_PROF, self.cpu_s)
        try:
            tree = ast.parse(code, filename, "exec")
            tail = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                tail = ast.Expression(tree.body.pop().value)
            exec(compile(tree, filename, "exec"), self.ns)
            if tail is not None:
                value = eval(compile(tail, filename, "eval"), self.ns)
                if value is not None:
                    print(repr(value))
        except CellTimeout:
            error = (f"CellTimeout: the cell used more than {self.cpu_s:.0f} s of computing time and was "
                     "stopped (robot calls do not count). Variables defined so far are kept.")
        except EpisodeStopped as exc:
            error = f"EpisodeOver: {exc}"
            stopped = True
        except KeyboardInterrupt:
            error = "Interrupted: the cell was idle too long (sleeping or waiting) and was stopped."
        except SyntaxError as exc:
            error_line = exc.lineno if exc.filename == filename else None
            error = "".join(traceback.format_exception_only(type(exc), exc)).rstrip()
        except BaseException as exc:  # noqa: BLE001 - everything the cell raises is reported
            for frame, line in traceback.walk_tb(exc.__traceback__):
                if frame.f_code.co_filename == filename:
                    error_line = line
            error = _cell_traceback(exc, filename)
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            sys.stdout, sys.stderr = old_out, old_err
        out = capture.text()
        return out, error, stopped, error_line

    def serve(self) -> None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # the host interrupts cells, never the loop
        wire.send(self.conn, ("ready", os.getpid(), self.note))
        while True:
            try:
                msg = wire.recv_trusted(self.conn)
            except (EOFError, OSError):
                return
            if msg[0] == "exec":
                t0 = time.time()
                out, err, stopped, error_line = self.run_cell(msg[1])
                wire.send(self.conn, ("done", out, err, stopped, time.time() - t0, error_line))
            elif msg[0] in ("save_checkpoint", "restore_checkpoint"):
                from . import checkpoint
                try:
                    result = checkpoint.save(self) if msg[0] == "save_checkpoint" else checkpoint.restore(self, msg[1])
                except Exception as exc:
                    wire.send(self.conn, ("checkpoint_error", str(exc)))
                else:
                    wire.send(self.conn, ("checkpoint", result))
            elif msg[0] == "quit":
                return


def main(argv: list[str]) -> None:
    fd, workspace, root = int(argv[0]), Path(argv[1]), Path(argv[2])
    cpu_s = float(argv[3]) if len(argv) > 3 else 120.0
    proxy = argv[4] if len(argv) > 4 else "rua_harness.robot.proxy"
    conn = Connection(fd)
    workspace.mkdir(parents=True, exist_ok=True)
    os.chdir(workspace)
    # libraries cells may import, loaded before confinement
    import json  # noqa: F401
    import math  # noqa: F401
    import random  # noqa: F401
    import statistics  # noqa: F401

    import numpy  # noqa: F401
    try:
        import cv2  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    from ..robot import proxy as _proxy, results  # noqa: F401
    importlib.import_module(proxy)  # the benchmark's robot, and the result types it returns

    resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_CAP, MEMORY_CAP))
    resource.setrlimit(resource.RLIMIT_NPROC, (resource.getrlimit(resource.RLIMIT_NPROC)[0],) * 2)
    read_only = sorted({sys.prefix, sys.base_prefix, sys.exec_prefix, str(root / "rua_harness"),
                        "/usr", "/lib", "/lib64", "/etc", "/dev/null", "/dev/urandom"})
    note = landlock(read_only, [str(workspace)]) + "; " + seccomp_lockdown()
    WorkerPrism(conn, workspace, cpu_s, note, proxy).serve()


if __name__ == "__main__":
    main(sys.argv[1:])
