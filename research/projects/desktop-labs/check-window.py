"""Launch unpacked Rust apps on a disposable Xvfb display, without devices."""
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile

from PIL import ImageGrab

tool = sys.argv[2]
assert tool in ("audivane-roomcal", "audivane-speaker-lab")
with tempfile.TemporaryDirectory() as temp:
    home = Path(temp)
    prefix = home / "usr"
    shutil.copytree(Path(sys.argv[1]) / "usr", prefix, symlinks=True)
    base = prefix / "lib/audivane-labs"
    executable = prefix / "bin" / tool
    assert executable.resolve() == base / "audivane-labs-ui"
    # Instrument only the private copy. A successful paint notifies the
    # test through the existing loopback server and a local FIFO.
    pipe = home / "ready"
    os.mkfifo(pipe)
    fd = os.open(pipe, os.O_RDWR | os.O_NONBLOCK)
    script = base / "sidecar.py"
    source = script.read_text()
    assert 'serve(sys.argv[1])' in source
    script.write_text(source.replace('serve(sys.argv[1])', 'serve(sys.argv[1], synthetic=True)')
        .replace('    with server:', '''
    original = server.RequestHandlerClass.do_GET
    def notify(handler):
        if handler.path == "/window-ready":
            handler.send_response(204)
            handler.end_headers()
            with open(Path.home() / "ready", "w") as f:
                f.write(str(os.getpid()))
        else:
            original(handler)
    server.RequestHandlerClass.do_GET = notify
    with server:'''))
    if tool == "audivane-roomcal":
        js = next((base / "cal/roomcal/web/dist/assets").glob("index-*.js"))
        ready = "document.body.innerText.includes('Ear measurements') && document.body.innerText.includes('Dry run')"
    else:
        js = base / "research/projects/speaker-lab/web/app.js"
        ready = "document.querySelector('#status.ready') && !document.querySelector('#portable').hidden && document.querySelector('#f3').textContent"
    other = "Speaker Lab" if tool == "audivane-roomcal" else "Roomcal"
    ready += f""" && Array.from(document.querySelectorAll('header select[aria-label="Open Audivane app"] option'))
        .some(item => item.value === '{other}') && !window.webkit?.messageHandlers?.companion"""
    with js.open("a") as f:
        f.write("""
;requestAnimationFrame(function painted() {
    if (document.documentElement.dataset.skin === 'dark' && (%s)) requestAnimationFrame(() => requestAnimationFrame(() => fetch('/window-ready')));
    else requestAnimationFrame(painted);
});
""" % ready)
    env = dict(os.environ, HOME=temp, PATH=str(prefix / "bin")+os.pathsep+os.environ["PATH"],
               XDG_DATA_HOME=temp, XDG_CONFIG_HOME=temp, XDG_CACHE_HOME=temp,
               ROOMCAL_AVDSP="/nonexistent/avdsp", PULSE_SERVER="unix:/nonexistent")
    runtime = base / "runtime/bin/python3"
    if runtime.exists():
        # Detect fallback to a host interpreter or inherited user packages.
        env.update(PYTHONHOME="/nonexistent", PYTHONPATH=temp, VIRTUAL_ENV=temp)
        (home / "numpy.py").write_text("raise AssertionError('host import')\n")
    child = subprocess.Popen([executable], env=env, cwd=temp)
    try:
        if not select.select([fd], [], [], 22)[0]:
            raise RuntimeError(f"{tool} did not paint its workspace")
        pid = int(os.read(fd, 32))
        if runtime.exists():
            assert Path(f"/proc/{pid}/exe").samefile(runtime)
        subprocess.run([executable], env=env, cwd=temp, timeout=5, check=True)
        if os.environ.get("SHOTS"):
            ImageGrab.grab().save(Path(os.environ["SHOTS"]) / (tool + ".png"))
    finally:
        os.close(fd)
        child.terminate()
        assert child.wait(timeout=28) == 0
    assert not Path(f"/proc/{pid}").exists(), "orphaned engine"
    print(tool, "window, second launch and shutdown OK")
