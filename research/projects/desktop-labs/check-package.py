#!/usr/bin/env python3
"""Smoke-test an extracted Linux package with no session or audio devices."""
from pathlib import Path
import marshal
import os
import subprocess
import sys
from tempfile import TemporaryDirectory


def check_runtime(base):
    """Run inside the extracted interpreter so bytecode and imports match."""
    assert Path(sys.prefix).resolve() == base / "runtime"
    assert all(Path(p).is_relative_to(sys.prefix) for p in sys.path)
    cached = list(base.rglob("*.pyc"))
    assert cached, "Missing precompiled startup modules"
    for path in cached:
        data = path.read_bytes()
        assert data[4:8] == b"\x03\x00\x00\x00", path
        filename = marshal.loads(data[16:]).co_filename
        assert filename.startswith("/usr/lib/audivane-labs/"), filename
    sys.path[:0] = [str(base / "cal"), str(base / "research/projects/speaker-lab")]
    from roomcal.server import http
    import circuit
    import numpy as np
    import serve
    import sofar
    import thermal

    assert http and sofar and thermal
    for asset, _ in serve.FILES.values():
        assert asset.is_file(), asset
    assert (base / "cal/roomcal/web/dist/index.html").is_file()
    assert "WASM_BASE64" not in serve.PORTABLE.read_text()
    os.environ["SPEAKER_AMP"] = str(base / "speaker-amp")
    signal = .01 * np.sin(2 * np.pi * 440 * np.arange(1024) / 48000)
    audio, _ = circuit.render(signal, "set", [10, 1000, 20000], [8, 8, 8])
    assert np.any(audio), "Silent amplifier output"
    print(f"{len(cached)} checked-hash modules, bundled imports, assets and native render OK")


def check(root):
    base = root / "usr/lib/audivane-labs"
    with TemporaryDirectory() as temp:
        env = dict(os.environ, HOME=temp, XDG_CONFIG_HOME=temp, XDG_CACHE_HOME=temp,
                   PYTHONHOME="/nonexistent", PYTHONPATH=temp, VIRTUAL_ENV=temp,
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        (Path(temp) / "numpy.py").write_text("raise RuntimeError('host import')")
        for tool in ("roomcal", "speaker-lab"):
            desktop = root / "usr/bin" / f"audivane-{tool}"
            assert desktop.is_symlink() and desktop.resolve() == base / "audivane-labs-ui"
            assert os.access(desktop, os.X_OK)
            link = Path(temp) / f"linked-{tool}"
            link.symlink_to(root / "usr/bin" / tool)
            output = subprocess.check_output([link, "--help"], cwd=temp, env=env, timeout=30)
            assert b"usage:" in output, tool
        subprocess.run([base / "runtime/bin/python3", "-I", "-B", Path(__file__).resolve(),
                        "--runtime", base], cwd=temp, env=env, check=True, timeout=60)


if __name__ == "__main__":
    if sys.argv[1] == "--runtime":
        check_runtime(Path(sys.argv[2]))
    else:
        check(Path(sys.argv[1]).resolve())
