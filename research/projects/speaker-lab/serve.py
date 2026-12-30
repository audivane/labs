"""Loopback-only Speaker Lab. Render requests never select local paths."""
import argparse
from copy import copy
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import numpy as np
from scipy.io import wavfile

import coupled_fit
import library
from pairs import render_pair
from lab import design, CHOICES, DEFAULT, LIMITS, Playback, RATE, HERE, ROOT, destination, wav

WEB = HERE / 'web'
PORTABLE = HERE / 'Speaker-Lab.html'
DSP = ROOT / 'dsp' / 'app'
# Resolve only these exact URLs. No request path is passed to the filesystem.
FILES = {
    '/': (WEB / 'index.html', 'text/html; charset=utf-8'),
    '/charts.js': (WEB / 'charts.js', 'text/javascript'),
    '/menu.js': (WEB / 'menu.js', 'text/javascript'),
    '/select.js': (DSP / 'src/lib/selectMenu/index.js', 'text/javascript'),
    '/menu.css': (DSP / 'src/lib/selectMenu/menu.css', 'text/css'),
    '/theme.js': (WEB / 'theme.js', 'text/javascript'),
    '/design.js': (WEB / 'design.js', 'text/javascript'),
    '/fit.js': (WEB / 'fit.js', 'text/javascript'),
    '/library.js': (WEB / 'library.js', 'text/javascript'),
    '/playback.js': (WEB / 'playback.js', 'text/javascript'),
    '/render.js': (WEB / 'render.js', 'text/javascript'),
    '/app.js': (WEB / 'app.js', 'text/javascript'),
    '/driver.js': (WEB / 'driver.js', 'text/javascript'),
    '/styles.css': (WEB / 'styles.css', 'text/css'),
    '/favicon.svg': (DSP / 'public/favicon.svg', 'image/svg+xml'),
}
for sheet in ('tokens', 'fonts', 'surfaces'):
    url = f'styles/{sheet}.css'
    FILES['/' + url] = DSP / 'src' / url, 'text/css'
for font in ('geist-latin-wght', 'ibm-plex-mono-latin-400-normal', 'ibm-plex-mono-latin-500-normal'):
    url = f'assets/fonts/{font}.woff2'
    FILES['/' + url] = DSP / 'src' / url, 'font/woff2'


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(self.timeout or 30)

    def send(self, data, mime='application/json', status=200, telemetry=None):
        if not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; media-src 'self' blob:")
        if telemetry:
            self.send_header('X-Telemetry', json.dumps(telemetry, allow_nan=False))
        self.end_headers()
        self.wfile.write(data)

    def valid(self):
        host = self.headers.get('Host')
        port = self.server.server_port
        return host in (f'127.0.0.1:{port}', f'localhost:{port}') and (
            self.headers.get('Origin') in (None, f'http://{host}'))

    def fit_info(self):
        profile = self.server.player.fit
        return dict(fit_config=design(profile['config']) if profile else None,
                    fit_peak=profile['peak'] if profile else None,
                    fit_fields=coupled_fit.HARDWARE, fit_id=self.server.fit_id)

    def destination_info(self):
        p = self.server.player
        return dict(calibrated=p.correction is not None, binaural=p.brir is not None,
                    headphone_eq=p.headphones is not None, destination=self.server.destination,
                    destination_id=self.server.destination_id)

    def check_destination(self):
        if self.headers.get('X-Destination-Id', '0') != str(getattr(self.server, 'destination_id', 0)):
            raise ValueError('Destination changed. Reload to use the current destination.')

    def set_destination(self, selection):
        # Loading a session takes time. Keep playback on the previous snapshot until ready.
        with self.server.preview_lock:
            with self.server.process_lock:
                self.check_destination()
            replacement, label = library.load(selection)
            with self.server.process_lock:
                replacement.fit = self.server.player.fit
                replacement.nam_path = self.server.player.nam_path
                self.server.player = replacement
                self.server.destination = label
                self.server.destination_id += 1
                return self.destination_info()

    def do_GET(self):
        if not self.valid():
            return self.send_error(403)
        if self.path == '/library':
            try:
                return self.send(library.catalog())
            except OSError:
                return self.send(dict(error='Cannot read the local library.'), status=400)
        if self.path == '/defaults':
            with self.server.process_lock:
                info = self.fit_info() | self.destination_info()
            return self.send(dict(config=DEFAULT, choices=CHOICES, limits=LIMITS, portable=PORTABLE.is_file(),
                                  nam=self.server.player.nam_path is not None, **info))
        if self.path == '/portable' and PORTABLE.is_file():
            return self.send(PORTABLE.read_bytes(), 'application/octet-stream')
        if self.path == '/fit':
            profile = self.server.player.fit
            if not profile:
                return self.send_error(404)
            return self.send(coupled_fit.encode(profile))
        if self.path not in FILES:
            return self.send_error(404)
        filename, mime = FILES[self.path]
        self.send(filename.read_bytes(), mime)

    def do_POST(self):
        if not self.valid():
            return self.send_error(403)
        try:
            try:
                model = self.path in ('/model', '/fit', '/native', '/destination',
                                      '/library/speaker', '/library/target', '/physical', '/library/physical')
                if not model and self.path not in ('/render', '/pair'):
                    return self.send_error(404)
                kind = 'application/json' if model else 'application/octet-stream'
                n = int(self.headers.get('Content-Length', '0'))
                if self.headers.get_content_type() != kind or not 0 < n <= (8192 if model else 12*RATE*8):
                    raise ValueError('Invalid content type or size')
                raw = self.rfile.read(n)
                if len(raw) != n:
                    raise ValueError('Incomplete request')
                if self.path == '/destination':
                    return self.send(self.set_destination(json.loads(raw)))
                if self.path == '/library/target':
                    # Rebuild the plotted design, independently of playback EQ and binaural paths.
                    c = design(json.loads(raw))
                    with self.server.preview_lock:
                        csv = Playback().model(c | dict(field='geometric'), live=True)['target_csv']
                    return self.send(library.save('target', c, csv.encode()))
                if self.path == '/fit':
                    if self.server.player.nam_path:
                        raise ValueError('Cannot fit a NAM device')
                    if not self.server.fit_lock.acquire(blocking=False):
                        raise ValueError('A fit is already running')
                    try:
                        config = json.loads(raw)
                        if not isinstance(config, dict):
                            raise ValueError('Expected a design object')
                        # Run synthetic probes without holding the interactive model lock.
                        mode = self.headers.get("X-Fit-Mode", "standard")
                        if mode == "thermal":
                            import thermal
                            workers = self.headers.get("X-Fit-Workers")
                            profile = thermal.fit(config, workers=int(workers) if workers is not None else None)
                        elif mode == "standard":
                            profile = coupled_fit.fit(config)
                        else:
                            raise ValueError("Unknown fit mode")
                        coupled_fit.encode(profile)  # Enforce the same validation and size limit as file export.
                        digest = coupled_fit.profile_id(profile)
                        with self.server.process_lock:
                            self.server.player.fit = profile
                            self.server.fit_id = digest
                            info = self.fit_info()
                    finally:
                        self.server.fit_lock.release()
                    return self.send(info)
                if self.path in ('/physical', '/library/physical'):
                    import native_fit
                    config = json.loads(raw)
                    if not isinstance(config, dict):
                        raise ValueError('Expected design settings')
                    factor = config.pop('factor', 4)
                    c = design(config)
                    with self.server.process_lock:
                        self.check_destination()
                        player = self.server.player
                        if player.nam_path is not None or player.brir is not None or player.headphones is not None:
                            raise ValueError('Offline export requires stereo playback without NAM or binaural filters.')
                        correction = player.correction
                    with self.server.render_lock:
                        data = native_fit.encode(native_fit.physical_model(c, factor=factor, correction=correction))
                    with self.server.process_lock:
                        self.check_destination()
                        if self.path == '/library/physical':
                            data = library.save('physical', c, data)
                    return self.send(data)
                if self.path in ('/native', '/library/speaker'):
                    import native_fit
                    with self.server.process_lock:
                        self.check_destination()
                        profile = self.server.player.fit
                        if not profile or self.headers.get('X-Fit-Id') != self.server.fit_id:
                            raise ValueError("Active fit changed. Reload and choose a fit.")
                        if self.server.player.brir is not None:
                            raise ValueError("Native room export cannot include a BRIR ear matrix")
                        correction = self.server.player.correction
                    c = design(json.loads(raw))
                    if self.path == '/library/speaker' and (c['tier'], c['coupling']) != ('physical', 'fitted'):
                        raise ValueError('Choose the fitted physical model to save to DSP.')
                    with self.server.render_lock:
                        data = native_fit.encode(native_fit.coefficients(
                            profile, room=True, config=c, correction=correction), live=True)
                    if self.path == '/library/speaker':
                        with self.server.process_lock:
                            self.check_destination()
                            if profile is not self.server.player.fit:
                                raise ValueError('Active fit changed. Reload and choose a fit.')
                            saved = library.save('speaker', c, data)
                        return self.send(saved)
                    return self.send(data)
                if model:
                    with self.server.preview_lock:
                        self.check_destination()
                        result = self.server.player.model(json.loads(raw), live=True)
                    return self.send(result)
                config = json.loads(self.headers.get('X-Config', '{}'))
                if not isinstance(config, dict):
                    raise ValueError('Expected design settings')
                designs = config.values() if self.path == '/pair' else (config,)
                # A pair uses one immutable fit snapshot, including its manifest ID.
                with self.server.process_lock:
                    self.check_destination()
                    if any(isinstance(d, dict) and d.get('coupling') == 'fitted' for d in designs):
                        if self.headers.get('X-Fit-Id') != self.server.fit_id:
                            raise ValueError('Active fit changed. Reload the page and choose the fit again.')
                    player = copy(self.server.player)
                x = np.frombuffer(raw, '<f4').reshape(-1, 2)
                with self.server.render_lock:
                    if self.path == '/pair':
                        return self.send(render_pair(player, x, config), 'application/zip')
                    y, stats = player.render(x, config)
                buf = io.BytesIO()
                wavfile.write(buf, RATE, y.astype('<f4'))
                self.send(buf.getvalue(), 'audio/wav', telemetry=stats)
            except (ConnectionResetError, BrokenPipeError):
                raise
            except OSError:
                error = ('Cannot access the local library. Check folder permissions and free space.'
                         if self.path.startswith('/library/') or self.path == '/destination'
                         else 'Cannot access the selected device or amplifier. Check the local lab setup.')
                self.send(dict(error=error), status=400)
            except (ValueError, RuntimeError, ArithmeticError, RecursionError) as error:
                self.send(dict(error=str(error)[:500]), status=400)
        except (ConnectionResetError, BrokenPipeError):
            pass  # A newer edit can cancel the pending preview.


def server(port, player):
    http = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    http.player = player
    http.destination = ('Roomcal' if player.correction is not None else
                        'BRIR' if player.brir is not None else '')
    http.destination_id = 0
    http.fit_lock = threading.Lock()
    http.preview_lock = threading.Lock()
    http.render_lock = threading.Lock()
    http.fit_id = coupled_fit.profile_id(player.fit) if player.fit else None
    http.process_lock = threading.Lock()
    return http


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8784)
    path = parser.add_mutually_exclusive_group()
    path.add_argument('--session', type=Path, help='Uncorrected stereo Roomcal session')
    path.add_argument('--brir', type=Path, help='Uncompensated 48 kHz LL,LR,RL,RR WAV')
    parser.add_argument('--headphones', type=Path, help='48 kHz stereo headphone correction IR')
    device = parser.add_mutually_exclusive_group()
    device.add_argument('--fit', type=Path, help='Local experimental coupled model profile')
    device.add_argument('--amp-only-nam', type=Path, help='48 kHz device without cabinet or room response')
    a = parser.parse_args()
    if 8080 <= a.port <= 8091:
        parser.error('Ports 8080 through 8091 are reserved')
    fit = None
    if a.fit:
        fit = coupled_fit.load(a.fit)
    player = Playback(destination(a.session) if a.session else None,
                      wav(a.brir, 4) if a.brir else None,
                      wav(a.headphones, 2) if a.headphones else None, a.amp_only_nam, fit)
    with server(a.port, player) as app:
        print(f'Speaker Lab  http://127.0.0.1:{app.server_port}/', flush=True)
        app.serve_forever()
