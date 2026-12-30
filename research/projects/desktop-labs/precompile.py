"""Cache just the modules used to open the two desktop labs."""
from pathlib import Path
import os
import sys


def startup_modules(root):
    # Follow the sidecar's imports without opening a socket or audio device.
    sys.path[:0] = [str(root / "cal"), str(root / "research/projects/speaker-lab")]
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from roomcal.server import http
    import serve

    sources = set()
    for module in tuple(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and file.endswith(".py"):
            source = Path(file).resolve()
            if source.is_relative_to(root):
                sources.add(source)
    if not {Path(m.__file__).resolve() for m in (http, serve)} <= sources:
        raise RuntimeError("Startup imported a module outside the packaged apps")
    return sorted(sources)


def main():
    root = Path(sys.prefix).resolve().parent
    if root / "runtime/bin/python3" != Path(sys.executable).resolve() or not (root / "sidecar.py").is_file():
        raise RuntimeError("Use the staged Audivane Labs runtime")
    sources = startup_modules(root)
    import py_compile
    installed = Path("/usr/lib/audivane-labs")
    for source in sources:
        py_compile.compile(
            str(source), dfile=str(installed / source.relative_to(root)), doraise=True,
            invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
        )
    print(f"Cached {len(sources)} desktop startup modules")


if __name__ == "__main__":
    main()
