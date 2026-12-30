"""Synthetic teacher controls. No binary or measured session needed."""
import copy
import json
import sys

import numpy as np
import pytest
from scipy import signal

import coupled_fit as fit
import native_fit as native


CONFIG = {"amp": "set", "vented": True}


def stand_in(x, config):
    # Linear memory after a known static nonlinearity. Each path is different.
    y = x + .4*x*x - .2*x*x*x
    low = signal.lfilter([.7], [1, -.3], y)
    return dict(woofer=low, tweeter=(y-low) if config["crossover_hz"] else 0*x,
                volts=3*y, current=.4*y, stats=dict(solver_rate=192000, drive_peak_v=3.))


@pytest.fixture(scope="module")
def profile():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fit, "_teacher", stand_in)
        return fit.fit(CONFIG)


def test_frozen_profile_and_hardware(profile, tmp_path, monkeypatch):
    path = tmp_path / "fixture.json"
    fit.save(profile, path)
    loaded = fit.load(path)
    assert loaded["calibration"] == dict(solver_rate=192000, drive_peak_v=3.)
    assert set(loaded["source"]) == {"lab", "dsp", "custom_binary"}
    assert loaded["config"]["tier"] == "physical"
    assert loaded["config"]["coupling"] == "coupled"
    monkeypatch.setattr(fit, "_teacher", lambda *_: pytest.fail("teacher invoked in prediction"))
    for _, _, x in fit._held(.5):
        y = stand_in(x, loaded["config"])
        actual = fit.predict(loaded, x, CONFIG | {"wet": 0, "distance_m": 1., "drive_db": -42})
        for ch, pred in zip(fit.OUTPUTS, actual):
            assert fit.distill.relative(y[ch]-pred, y[ch]) < -65
        for a, b in zip(actual, fit.predict(profile, x, CONFIG)):
            np.testing.assert_array_equal(a, b)
    assert all(not out.any() for out in fit.predict(loaded, np.zeros(100), CONFIG))
    for cfg in ({"amp": "pp"}, {"primary_h": 18}, {"motor": 0}, {"vented": False},
                {"crossover_hz": 0}, {"volume_l": 5}, {"tuning_hz": 80}):
        with pytest.raises(ValueError, match="hardware"):
            fit.predict(loaded, [.1], CONFIG | cfg)
    for bad in ([.501], [-.501], [np.inf], [np.nan], [], [[0]], [1j]):
        with pytest.raises(ValueError):
            fit.predict(loaded, bad, CONFIG)


def test_bad_profile(profile, tmp_path):
    path = tmp_path / "fixture.json"
    fit.save(profile, path)
    blob = json.loads(path.read_text())
    blob["profile"]["peak"] = 1
    path.write_text(json.dumps(blob))
    with pytest.raises(ValueError, match="checksum"):
        fit.load(path)
    for key, value in (("rate", 44100), ("peak", np.inf), ("weights", {}), ("version", "old")):
        with pytest.raises(ValueError):
            fit.save(profile | {key: value}, path)


@pytest.mark.parametrize("vented", [False, True])
def test_fast_path_equals_matrix(profile, vented):
    p = copy.deepcopy(profile)
    p["config"].update(vented=vented)
    c = p["config"]
    x = np.random.default_rng(0).uniform(-.25, .25, 8192)
    expected = []
    for ch, linear, basis in fit._matrix(x, p["fir"], c):
        w = np.linspace(.1, -.2, basis.shape[1])
        expected.append(linear + basis @ w)
        p["weights"][ch] = w.tolist()
    np.testing.assert_allclose(fit.predict(p, x, c), expected, atol=1e-12)


def test_recovery_and_sidebands(profile, monkeypatch):
    monkeypatch.setattr(fit, "_teacher", stand_in)
    report = fit.evaluate(profile, CONFIG)
    json.dumps(report, allow_nan=False)
    dual, burst, noise = report["cases"]
    for ch in fit.OUTPUTS:
        for row, metric in ((dual, "sideband_dbc"), (burst, "recovery_db"), (noise, "residual_db")):
            assert row[ch]["fitted"][metric] < row[ch]["quiet"][metric] - 15


def test_disabled_tweeter(monkeypatch, tmp_path):
    config = CONFIG | {"crossover_hz": 0, "vented": False}
    monkeypatch.setattr(fit, "_teacher", stand_in)
    profile = fit.fit(config, peak=.2)
    path = tmp_path / "single.json"
    fit.save(profile, path)
    y, z = fit.predict(fit.load(path), [.1, -.2], config)
    assert y.any() and not z.any()
    model = native.coefficients(profile, room=True, correction=([1., .5], [.5]))
    assert model["room"]["tweeter"] == [[0.], [0.]]


def test_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(fit, "_teacher", stand_in)
    saved, report = tmp_path / "profile.json", tmp_path / "scores.json"
    args = ["coupled_fit.py", "--profile", str(saved), "--report", str(report)]
    monkeypatch.setattr(sys, "argv", args + ["--peak", "0.4"])
    fit.main()
    before = json.loads(report.read_text())
    assert before["fit_validate_s"] > 0 and before["peak"] == .4
    assert before["config"]["amp"] == "set" and before["config"]["vented"]
    monkeypatch.setattr(sys, "argv", args + ["--reuse"])
    fit.main()
    after = json.loads(report.read_text())
    assert after["fit_validate_s"] is None
    for a, b in zip(before["cases"], after["cases"], strict=True):
        for ch in fit.OUTPUTS:
            assert a[ch] == b[ch]


def test_local_fit_roundtrip_and_replacement(profile, monkeypatch, tmp_path):
    """Fit requests contain no audio. Failed refits preserve the last valid model."""
    import io
    import threading
    import zipfile
    import urllib.request
    from urllib.error import HTTPError

    from scipy.io import wavfile
    from serve import server

    def synthetic(config):
        if config != CONFIG:
            raise ValueError("invalid synthetic design")
        return profile

    monkeypatch.setattr(fit, 'fit', synthetic)
    with server(0, fit.lab.Playback()) as srv:
        worker = threading.Thread(target=srv.serve_forever)
        worker.start()
        url = f'http://127.0.0.1:{srv.server_port}'

        def post(path, body, headers):
            with urllib.request.urlopen(urllib.request.Request(url+path, body, headers)) as response:
                return response.read()

        try:
            content = {'Content-Type': 'application/json'}
            with pytest.raises(HTTPError) as conflict:
                with srv.fit_lock:
                    post('/fit', json.dumps(CONFIG).encode(), content)
            assert conflict.value.code == 400
            info = json.loads(post('/fit', json.dumps(CONFIG).encode(), content))
            assert info['fit_peak'] == profile['peak']
            assert info['fit_id'] == fit.profile_id(profile)
            import thermal
            headers = content | {'X-Fit-Mode': 'thermal', 'X-Fit-Workers': '2'}
            monkeypatch.setenv('AUDIVANE_CPUS', '1')
            with pytest.raises(HTTPError) as invalid:
                post('/fit', b'{}', headers)
            assert invalid.value.code == 400
            seen = []
            monkeypatch.setattr(thermal, 'fit', lambda config, workers: seen.append(workers) or profile)
            post('/fit', b'{}', headers | {'X-Fit-Workers': '1'})
            assert seen == [1]
            with pytest.raises(HTTPError):
                post('/fit', b'{}', content)
            path = tmp_path / 'browser.json'
            with urllib.request.urlopen(url+'/fit') as response:
                path.write_bytes(response.read())
            assert fit.load(path) == profile
            x = np.zeros((4800, 2), dtype='<f4')
            x[0] = [.2, -.2]
            config = profile['config'] | {'coupling':'fitted', 'wet':0}
            headers = {'Content-Type':'application/octet-stream', 'X-Config':json.dumps(config)}
            with pytest.raises(HTTPError) as stale:
                post('/render', x.tobytes(), headers | {'X-Fit-Id':'prior'})
            assert stale.value.code == 400
            data = post('/render', x.tobytes(), headers | {'X-Fit-Id':info['fit_id']})
            rate, y = wavfile.read(io.BytesIO(data))
            assert rate == fit.RATE and y.shape == x.shape and np.isfinite(y).all() and np.any(y)
            pair = {"A": config, "B": {"wet": 0}}
            pair_headers = headers | {"X-Config": json.dumps(pair), "X-Fit-Id": info["fit_id"]}
            with pytest.raises(HTTPError):
                post("/pair", x.tobytes(), pair_headers | {"X-Fit-Id": "prior"})
            data = post("/pair", x.tobytes(), pair_headers)
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                sides = json.loads(archive.read("manifest.json"))["sides"]
                assert sides["A"]["fit_id"] == info["fit_id"]
                assert "fit_id" not in sides["B"]
        finally:
            srv.shutdown()
            worker.join()


def test_native_destination(profile, monkeypatch):
    """Exercise /native in memory and compare with correction after the radiator sum."""
    from email.message import Message
    import io
    from types import SimpleNamespace
    from contextlib import nullcontext

    from serve import Handler

    def room(c, seat, side, tweeter):
        return np.array([.2*side, c["wet"], -.4 if tweeter else .1])

    monkeypatch.setattr(fit.lab, "render_room", room)
    c = profile["config"] | dict(coupling="fitted", wet=.7)
    body = json.dumps(c).encode()
    digest = fit.profile_id(profile)

    def post(player, fit_id=digest):
        request = Handler.__new__(Handler)
        request.path = "/native"
        request.server = SimpleNamespace(player=player, fit_id=digest, server_port=1234,
                                         process_lock=nullcontext(), render_lock=nullcontext())
        request.headers = Message()
        request.headers["Host"] = "localhost:1234"
        request.headers["Content-Type"] = "application/json"
        request.headers["Content-Length"] = str(len(body))
        request.headers["X-Fit-Id"] = fit_id
        request.rfile = io.BytesIO(body)
        sent = []
        request.send = lambda data, status=200: sent.append((status, data))
        request.do_POST()
        (status, data), = sent
        return status, json.loads(data) if status == 200 else data

    correction = (np.array([0., .8, -.1]), np.array([.4, .15]))
    player = fit.lab.Playback(correction=correction, fit=profile)
    assert post(player, "stale")[0] == 400
    assert post(fit.lab.Playback(brir=np.eye(4), fit=profile))[0] == 400
    status, plain = post(fit.lab.Playback(fit=profile))
    assert status == 200 and "destination" not in plain
    status, baked = post(player)
    assert status == 200 and baked["destination"] == "neutral-roomcal"
    assert baked["rate"] == 48000 and baked["version"] == "coupled-fit-1"
    assert all(baked[key] == value for key, value in plain.items() if key != "room")
    for i, side in enumerate((-1, 1)):
        for ch in fit.OUTPUTS:
            h = room(c, None, side, ch == "tweeter")
            np.testing.assert_array_equal(plain["room"][ch][i], h)
            np.testing.assert_allclose(baked["room"][ch][i], np.convolve(h, correction[i]), atol=1e-14)

    x = np.random.default_rng(42).uniform(-.25, .25, (2048, 2))
    reference, stats = player.render(x, c)
    for i, lane in enumerate(x.T):
        outputs = fit.predict(profile, lane * 10**(c["drive_db"]/20), c)
        actual = sum(np.convolve(y, baked["room"][ch][i])[:len(x)]
                     for ch, y in zip(fit.OUTPUTS, outputs, strict=True))
        np.testing.assert_allclose(actual, reference[:, i]*10**(stats["attenuation_db"]/20), atol=1e-12)
    assert fit.profile_id(profile) == digest


def test_native_limits(profile, monkeypatch):
    assert "destination" not in native.coefficients(profile)
    correction = ([1., .1], [1.])
    with pytest.raises(ValueError, match="requires room"):
        native.coefficients(profile, correction=correction)
    for bad in (([1.],), ([], [1.]), ([1.], [np.nan]), ([[1.]], [1.])):
        with pytest.raises(ValueError, match="destination filters"):
            native.coefficients(profile, room=True, correction=bad)
    monkeypatch.setattr(native.lab, "render_room", lambda *_: np.ones(3))
    monkeypatch.setattr(native, "MAX_ROOM_TAPS", 3)
    model = native.coefficients(profile, room=True)
    with pytest.raises(ValueError, match="taps"):
        native.coefficients(profile, room=True, correction=correction)
    monkeypatch.setattr(native, "MAX_LIVE_ROOM_TAPS", 2)
    with pytest.raises(ValueError, match="Desktop playback"):
        native.encode(model, live=True)
    monkeypatch.setattr(native, "MAX_PROFILE_BYTES", len(native.encode(model))-1)
    with pytest.raises(ValueError, match="64 MiB"):
        native.encode(model)


def test_native_session_cli(profile, monkeypatch, tmp_path):
    saved = tmp_path / "saved.json"
    output = tmp_path / "speaker-native.json"
    fit.save(profile, saved)
    args = ["native_fit.py", str(saved), str(output), "--session", "local-session"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        native.main()
    assert error.value.code == 2 and not output.exists()
    monkeypatch.setattr(sys, "argv", args + ["--room"])
    monkeypatch.setattr(native.lab, "destination", lambda path: ([.5], [.25]))
    monkeypatch.setattr(native.lab, "render_room", lambda *_: np.array([1., -.2]))
    native.main()
    model = json.loads(output.read_bytes())
    assert model["destination"] == "neutral-roomcal"
    assert model["room"]["woofer"] == [[.5, -.1], [.25, -.05]]
