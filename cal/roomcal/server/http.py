"""`roomcal ui`: the HTTP server (stdlib ThreadingHTTPServer).

Every /api and /files request needs the access key: the `roomcal_key` cookie (set by
`?k=` on any page load), an `X-Roomcal-Key` header or a `k` query parameter. The key is
kept in $XDG_CONFIG_HOME/roomcal/key (mode 0600) so links and phone bookmarks survive a
restart; `roomcal ui --new-key` makes a new one. The Host header must be an IP literal,
localhost or this machine's names (no DNS rebinding). The app itself (/, its assets) needs
no key.

An event stream starts with a `hello` naming its connection id. While a countdown runs the
stream pings every second and checks the socket every quarter second, so a closed page
drops out of the app's subscribers (and its ready acks stop counting) at once.
"""
import errno
import hmac
import ipaddress
import json
import mimetypes
import os
import re
import secrets
import select
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from .. import __version__
from . import app as A
from . import compare, ear_studio, target_library
from . import rig as RG

MAX_BODY = (1 << 20) + 4096
COOKIE = "roomcal_key"
SSE_PING_S = 15.0
SSE_PING_COUNTDOWN_S = 1.0
SSE_POLL_S = 0.25

FALLBACK_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>roomcal</title></head>
<body style="font-family:sans-serif;max-width:40em;margin:2em auto;padding:0 16px">
<h1>roomcal</h1>
<p>The web UI is not built into this copy of roomcal. Build it with
<code>scripts/build-release.sh</code>, or point <code>ROOMCAL_WEB_DIST</code> at a built
<code>web/dist</code> folder.</p>
<p>The server is running: <a href="/api/state">/api/state</a>.</p>
</body></html>
"""


def web_dist():
    """The built web UI folder: $ROOMCAL_WEB_DIST, else roomcal/web/dist in the package."""
    env = os.environ.get("ROOMCAL_WEB_DIST")
    if env:
        return env
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "dist")


def key_path():
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "roomcal", "key")


def load_key(new=False, path=None):
    """The access key kept in key_path() (mode 0600), made on first use or with new."""
    path = path or key_path()
    if not new:
        try:
            with open(path, encoding="utf-8") as fh:
                k = fh.read().strip()
            if re.fullmatch(r"[0-9a-f]{32}", k):
                os.chmod(path, 0o600)
                return k
        except (OSError, ValueError):   # missing, unreadable or not text: make a new one
            pass
    k = secrets.token_hex(16)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(k + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return k


def default_dir():
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "roomcal")


def host_names():
    h = socket.gethostname().lower()
    names = {"localhost", h, h + ".local"}
    try:
        names.add(socket.getfqdn().lower())
    except OSError:
        pass
    return names


def host_ok(host_header, names):
    """True for no Host, an IP literal, localhost or one of this machine's names."""
    if not host_header:
        return True
    h = host_header.strip().lower()
    if h.startswith("["):
        h = h[1:h.find("]")] if "]" in h else h
    elif h.count(":") == 1:
        h = h.rsplit(":", 1)[0]
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        return h in names


def lan_ipv4():
    """This machine's non-loopback IPv4 addresses (iproute2's JSON, else the default route's)."""
    ips = []
    try:
        r = subprocess.run(["ip", "-j", "-4", "addr", "show", "up"], capture_output=True, text=True, timeout=3)
        for iface in json.loads(r.stdout or "[]"):
            for a in iface.get("addr_info", []):
                ip = a.get("local")
                if a.get("family") == "inet" and ip and not ipaddress.ip_address(ip).is_loopback:
                    ips.append(ip)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    if not ips:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("192.0.2.1", 9))         # no packet is sent: this picks the default route
                ip = s.getsockname()[0]
                if not ipaddress.ip_address(ip).is_loopback:
                    ips.append(ip)
        except OSError:
            pass
    return list(dict.fromkeys(ips))


def mdns_name(timeout=1.5):
    """<hostname>.local when it resolves (bounded wait), else None."""
    name = socket.gethostname() + ".local"
    out = []

    def look():
        try:
            socket.getaddrinfo(name, None, socket.AF_INET)
            out.append(name)
        except OSError:
            pass
    t = threading.Thread(target=look, daemon=True)
    t.start()
    t.join(timeout)
    return out[0] if out else None


def make_urls(port, key, local, secure):
    sch = "https" if secure else "http"
    urls = {"local": f"{sch}://127.0.0.1:{port}/?k={key}", "lan": []}
    if not local:
        urls["lan"] = [f"{sch}://{ip}:{port}/?k={key}" for ip in lan_ipv4()]
        m = mdns_name()
        if m:
            urls["lan"].append(f"{sch}://{m}:{port}/?k={key}")
    return urls


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, app, key):
        super().__init__(addr, Handler)
        self.app, self.key, self.names = app, key, host_names()


class Handler(BaseHTTPRequestHandler):
    server_version = f"roomcal/{__version__}"

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json", headers=()):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(b)

    def json(self, code, obj, headers=()):
        return self.send(code, json.dumps(obj), "application/json", [("Cache-Control", "no-store"), *headers])

    def error(self, e):
        out = {"ok": False, "error": e.error}
        if e.detail is not None:
            out["detail"] = e.detail
        out.update(e.extra or {})
        return self.json(e.status, out)

    def _split(self):
        u = urlsplit(self.path)
        return u.path, {k: v[-1] for k, v in parse_qs(u.query).items()}

    def _key_ok(self, q):
        key = self.server.key
        given = [self.headers.get("X-Roomcal-Key"), q.get("k")]
        c = SimpleCookie()
        try:
            c.load(self.headers.get("Cookie") or "")
        except Exception:     # a malformed cookie header counts as none
            pass
        if COOKIE in c:
            given.append(c[COOKIE].value)
        return any(g and hmac.compare_digest(g, key) for g in given)

    def _cookie(self, q):
        """Set-Cookie for a page load with the right ?k=."""
        k = q.get("k")
        if k and hmac.compare_digest(k, self.server.key):
            sec = "; Secure" if isinstance(self.connection, ssl.SSLSocket) else ""
            return [("Set-Cookie", f"{COOKIE}={k}; Path=/; HttpOnly; SameSite=Strict{sec}")]
        return []

    def _guard(self, path, q):
        if not host_ok(self.headers.get("Host"), self.server.names):
            self.json(403, {"ok": False, "error": "host", "detail": "unknown Host header"})
            return False
        if (path.startswith("/api/") or path.startswith("/files/")) and not self._key_ok(q):
            self.json(403, {"ok": False, "error": "key", "detail": "open the link with ?k= that roomcal printed"})
            return False
        return True

    def _length(self, limit):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise A.ApiError(400, "invalid", "invalid content length") from exc
        if n < 0:
            raise A.ApiError(400, "invalid", "invalid content length")
        if n > limit:
            raise A.ApiError(400, "invalid", f"request body over {limit >> 20} MB")
        return n

    def _body(self):
        n = self._length(MAX_BODY)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        path, q = self._split()
        if not self._guard(path, q):
            return
        app = self.server.app
        try:
            if path == "/api/target-library":
                return self.json(200, {"names": target_library.names()})
            if path == "/api/ears":
                return self.json(200, ear_studio.state(app))
            if path == "/api/state":
                return self.json(200, app.snapshot(), self._cookie(q))
            if path == "/api/compare":
                return self.json(200, compare.read(app, q.get("designs", "")))
            if path == "/api/events":
                return self.events(q.get("level") == "1")
            m = re.match(r"^/api/measurements/(.+)/response$", path)
            if m:
                return self.json(200, app.response(unquote(m.group(1))))
            if path.startswith("/files/"):
                return self.file(app.file_path(unquote(path[len("/files/"):])))
            if path.startswith("/api/"):
                raise A.ApiError(404, "not_found", path)
            return self.static(path, q)
        except A.ApiError as e:
            return self.error(e)

    def do_HEAD(self):
        return self.do_GET()

    def do_POST(self):
        path, q = self._split()
        if not self._guard(path, q):
            return
        app = self.server.app
        try:
            if path == "/api/ears/upload":
                size = self._length(ear_studio.MAX_UPLOAD)
                self.connection.settimeout(30)
                return self.json(200, ear_studio.command(app, "upload", q, (self.rfile, size)))
            raw = self._body()
            if path == "/api/target-capture":
                return self.json(200, app.command(path, raw, q))
            if path == "/api/mic-cal":
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    try:
                        text = raw.decode("latin-1")
                    except UnicodeDecodeError:
                        raise A.ApiError(400, "invalid", "the calibration file is not text")
                return self.json(200, app.command(path, text, q))
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                raise A.ApiError(400, "invalid", "the body is not JSON")
            if path == "/api/target-library":
                return self.json(200, target_library.select(app, body))
            if path in ("/api/ears/take", "/api/ears/export"):
                if self.headers.get_content_type() != "application/json":
                    raise A.bad("Expected application/json")
                return self.json(200, ear_studio.command(app, path.rsplit("/", 1)[1], body))
            m = re.match(r"^/api/measurements/(.+?)(/delete)?$", path)
            if m and not path.endswith("/response"):
                return self.json(200, app.measurement_command(unquote(m.group(1)), bool(m.group(2)), body))
            return self.json(200, app.command(path, body, q))
        except A.ApiError as e:
            return self.error(e)
        except Exception as e:      # a bug: reported to the page, the server keeps running
            return self.json(500, {"ok": False, "error": "internal", "detail": f"{type(e).__name__}: {e}"})

    def do_DELETE(self):
        path, q = self._split()
        if not self._guard(path, q):
            return
        try:
            if path != "/api/mic-cal":
                raise A.ApiError(404, "not_found", path)
            return self.json(200, self.server.app.command(path, "", {**q, "_method": "DELETE"}))
        except A.ApiError as e:
            return self.error(e)

    def events(self, level):
        app = self.server.app
        qu = app.subscribe(level, alive=lambda: not self._peer_closed())
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.wfile.flush()
            last = time.monotonic()
            while True:
                try:
                    item = qu.get(timeout=SSE_POLL_S)
                except Exception:       # queue.Empty
                    if self._peer_closed():
                        break
                    gap = SSE_PING_COUNTDOWN_S if app.countdown_pending() else SSE_PING_S
                    if time.monotonic() - last >= gap:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        last = time.monotonic()
                    continue
                last = time.monotonic()
                if item is None:
                    break
                ev, data = item
                self.wfile.write(f"event: {ev}\ndata: {data}\n\n".encode())
                self.wfile.flush()
        except (OSError, ValueError):
            pass
        finally:
            app.unsubscribe(qu)
            app.changed()

    def _peer_closed(self):
        """True once the page closed its end: EOF on a plain socket; on TLS (which cannot
        peek) a hangup of the TCP socket under it (POLLRDHUP, Linux), else the pings find
        a closed stream."""
        sock = self.connection
        if isinstance(sock, ssl.SSLSocket):
            rdhup = getattr(select, "POLLRDHUP", 0)
            try:
                p = select.poll()
                p.register(sock.fileno(), rdhup | select.POLLHUP | select.POLLERR)
                return any(ev & (rdhup | select.POLLHUP | select.POLLERR | select.POLLNVAL)
                           for _, ev in p.poll(0))
            except (OSError, ValueError):
                return True
        try:
            return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
        except BlockingIOError:
            return False                # nothing to read: still open
        except (OSError, ValueError):
            return True

    def file(self, full):
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if full.endswith(".md"):
            ctype = "text/markdown"
        if ctype.startswith("text/") or ctype == "application/json":
            ctype += "; charset=utf-8"
        with open(full, "rb") as fh:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(os.fstat(fh.fileno()).st_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            if self.command != "HEAD":
                shutil.copyfileobj(fh, self.wfile, length=262144)

    def static(self, path, q):
        root = web_dist()
        index = os.path.join(root, "index.html")
        cookie = self._cookie(q)
        if not os.path.isfile(index):
            return self.send(200, FALLBACK_PAGE, "text/html; charset=utf-8", cookie)
        rel = path.lstrip("/")
        full = os.path.realpath(os.path.join(root, rel))
        if not rel or not full.startswith(os.path.realpath(root) + os.sep) or not os.path.isfile(full):
            full = index           # the app routes everything else itself
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        with open(full, "rb") as fh:
            body = fh.read()
        cache = "no-cache" if full == index else "public, max-age=31536000, immutable"
        return self.send(200, body, ctype, [("Cache-Control", cache), *cookie])


def bind(app, key, port, local):
    """A Server on port, or the next free one (up to 20 more); port 0: any free port."""
    host = "127.0.0.1" if local else "0.0.0.0"
    tries = [0] if port == 0 else range(port, port + 21)
    last = None
    for p in tries:
        try:
            return Server((host, p), app, key)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            last = e
    raise SystemExit(f"ports {port} to {port + 20} are taken ({last})")


def make(sessions_dir, dry_source=None, port=8790, local=False, https=None, key=None, dry_run_s=None):
    """(server, app), not started: app.start() then server.serve_forever()."""
    rig = RG.make(dry_source)
    if dry_run_s is not None and isinstance(rig, RG.DryRig):
        rig.run_s, rig.burst_s = dry_run_s, dry_run_s
    key = key or secrets.token_hex(16)
    app = A.App(sessions_dir, rig, dry=bool(dry_source), secure=bool(https))
    srv = bind(app, key, port, local)
    if https:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(https[0], https[1])
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    app.urls = make_urls(srv.server_address[1], key, local, bool(https))
    return srv, app


def main(a):
    sessions_dir = os.path.abspath(os.path.expanduser(a.dir or default_dir()))
    key = load_key(new=getattr(a, "new_key", False))
    srv, app = make(sessions_dir, a.dry_run, a.port, a.local, a.https, key=key)
    app.start()
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
    th.start()
    print(f"roomcal {__version__}, sessions in {A.home_short(sessions_dir)}"
          + ("  (dry run: no sound)" if a.dry_run else ""))
    print(f"  This computer:  {app.urls['local']}")
    for u in app.urls["lan"]:
        print(f"  Phone, same network:  {u}  (QR code on the page)")
    sys.stdout.flush()
    if not a.no_browser:
        webbrowser.open(app.urls["local"])
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    while not stop.wait(0.5):
        pass
    print("stopping: any run is stopped first", file=sys.stderr)
    app.shutdown()
    srv.shutdown()
    srv.server_close()
    th.join(5)
