"""Worker-private snapshots. The host transports namespace bytes without deserializing them."""

import io
import linecache
import marshal
import os
from pathlib import Path
import pickle
import random
import stat
import sys
import types

import numpy as np


def workspace_tree(root):
    files, directories = {}, []
    for path in sorted(root.rglob("*")):
        mode = path.lstat().st_mode
        name = path.relative_to(root).as_posix()
        if stat.S_ISDIR(mode):
            directories.append(name)
        elif stat.S_ISREG(mode) and path.stat().st_nlink == 1:
            files[name] = (path.read_bytes(), stat.S_IMODE(mode))
        else:
            raise ValueError(f"unsupported workspace entry: {name}")
    return directories, files


# Reconstructed functions must read the live cell globals, including later rebindings.
# This temporary binding exists only in the single-threaded confined worker during restore.
_restoring_globals = None


def _cell(value):
    return types.CellType(value)


def _function(encoded, name, defaults, closure):
    return types.FunctionType(marshal.loads(encoded), _restoring_globals, name, defaults, closure)


def _function_state(fn, state):
    fn.__dict__, fn.__kwdefaults__, fn.__annotations__, fn.__qualname__ = state


def save(worker):
    original = {id(obj): key for key, obj in worker.initial.items()}
    builtin_bindings = {
        id(obj): key for key, obj in worker.initial["__builtins__"].items() if callable(obj)
    }

    class NamespacePickler(pickle.Pickler):
        def reducer_override(self, obj):
            if isinstance(obj, types.FunctionType) and obj.__globals__ is worker.ns:
                state = (obj.__dict__, obj.__kwdefaults__, obj.__annotations__, obj.__qualname__)
                return (
                    _function,
                    (marshal.dumps(obj.__code__), obj.__name__, obj.__defaults__, obj.__closure__),
                    state,
                    None,
                    None,
                    _function_state,
                )
            if isinstance(obj, types.CellType):
                return (_cell, (obj.cell_contents,))
            return NotImplemented

        def persistent_id(self, obj):
            if id(obj) in original:
                return ("binding", original[id(obj)])
            if id(obj) in builtin_bindings:
                return ("builtin", builtin_bindings[id(obj)])
            if isinstance(obj, types.ModuleType):
                return ("module", obj.__name__)
            return None

    data = io.BytesIO()
    namespace = {k: v for k, v in worker.ns.items() if k != "__builtins__"}
    NamespacePickler(data, protocol=5).dump(namespace)
    cache = {k: v for k, v in linecache.cache.items() if k.startswith("<cell ")}
    return pickle.dumps(
        (
            data.getvalue(),
            workspace_tree(worker.workspace),
            random.getstate(),
            np.random.get_state(),
            np.get_printoptions(),
            cache,
            worker.cell_index,
            worker.call_id,
        ),
        protocol=5,
    )


def restore(worker, payload):
    class NamespaceUnpickler(pickle.Unpickler):
        def persistent_load(self, ref):
            kind, name = ref
            if kind == "binding":
                return worker.initial[name]
            if kind == "builtin":
                return worker.initial["__builtins__"][name]
            if kind == "module":
                return sys.modules[name]
            raise ValueError(f"unknown namespace binding: {kind}")

    ns, (dirs, files), py_rng, np_rng, options, cache, cell, call = pickle.loads(payload)
    global _restoring_globals
    _restoring_globals = worker.ns
    try:
        ns = NamespaceUnpickler(io.BytesIO(ns)).load()
    finally:
        _restoring_globals = None
    for name in [*dirs, *files]:
        if Path(name).is_absolute() or ".." in Path(name).parts or not Path(name).parts:
            raise ValueError("invalid workspace entry")
    # Run all workspace operations inside the original confined worker.
    for path in sorted(worker.workspace.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if stat.S_ISDIR(path.lstat().st_mode):
            path.rmdir()
        else:
            path.unlink()
    for name in dirs:
        (worker.workspace / name).mkdir(parents=True, exist_ok=True)
    for name, (data, mode) in files.items():
        path = worker.workspace / name
        path.write_bytes(data)
        os.chmod(path, mode & 0o777)
    worker.ns.clear()
    worker.ns.update(ns, __builtins__=worker.initial["__builtins__"])
    random.setstate(py_rng)
    np.random.set_state(np_rng)
    np.set_printoptions(**options)
    for key in list(linecache.cache):
        if key.startswith("<cell "):
            del linecache.cache[key]
    linecache.cache.update(cache)
    worker.cell_index, worker.call_id = cell, call
