"""Local engine process. The desktop owns stdin and receives one private URL."""
from pathlib import Path
import os
import signal
import sys
import threading

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "research/projects/speaker-lab"


def serve(tool, *, synthetic=False):
    # Keep the one-shot readiness pipe separate from engine and library output.
    ready = os.dup(1)
    os.dup2(2, 1)
    os.environ.pop("ROOMCAL_WEB_DIST", None)
    if tool == "speaker":
        # The UI, other tools and the DSP daemon never join this group.
        os.setsid()
    # The GUI launches this script with an isolated interpreter. Only add
    # the package's own modules, never the working directory.
    sys.path[:0] = [str(ROOT / "cal"), str(LAB)]
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      SPEAKER_AMP=str(ROOT / "speaker-amp"),
                      AUDIVANE_CPUS=str(min(2, len(os.sched_getaffinity(0)))))
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    def watch_parent():
        try:
            os.read(0, 1)
        finally:
            stop.set()

    threading.Thread(target=watch_parent, daemon=True).start()
    room = None
    if tool == "roomcal":
        from roomcal.server import http
        server, room = http.make(http.default_dir(), local=True, port=0,
                                 dry_source="synthetic" if synthetic else None)
        if synthetic:
            room.command("/api/sessions", {"name": "Studio"})
        url = room.urls["local"]
    elif tool == "speaker":
        import serve as speaker
        example = ROOT / "example.json"
        fit = speaker.coupled_fit.load(example) if example.exists() else None
        server = speaker.server(0, speaker.Playback(fit=fit))
        # Wait for in-flight renders to reap their native workers. Bound an
        # idle webview connection so it cannot keep the engine alive.
        server.daemon_threads = False
        server.RequestHandlerClass = type("DesktopHandler", (speaker.Handler,), {"timeout": 10})
        url = f"http://127.0.0.1:{server.server_port}/"
    else:
        raise ValueError("Unknown desktop tool")

    with server:
        if stop.is_set():
            return
        worker = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        worker.start()
        try:
            if room:
                room.start()
            with os.fdopen(ready, "w") as stream:
                print(url, file=stream)
            stop.wait()
        finally:
            if room:
                room.shutdown()
            server.shutdown()
            worker.join()
            if tool == "speaker":
                # Cancel native renders in this private session. Let handlers
                # reap their own workers before closing the server.
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                os.killpg(os.getpid(), signal.SIGTERM)


if __name__ == "__main__":
    serve(sys.argv[1])
