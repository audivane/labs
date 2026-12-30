"""Checks across the driver, room, calibration and application boundary."""
import io
import json
import threading
import urllib.request
from urllib.error import HTTPError

import numpy as np
import pytest
from scipy.io import wavfile

import lab
from serve import server


def test_deep_bass_and_legacy_target(monkeypatch):
    monkeypatch.setenv('AUDIVANE_CPUS', '2')
    monkeypatch.setenv('RIGPACE_CPUS', '1')
    monkeypatch.setattr(lab.field, 'gpu_available', lambda: False)
    m = lab.Playback().model(dict(fs_hz=16, tuning_hz=16, vas_l=105, volume_l=130, qes=.45,
                                  qms=5, re_ohm=4, le_mh=1.2, sd_cm2=450, crossover_hz=0,
                                  wet=0, radius_m=0), live=True)
    assert m['compute'] == dict(render_workers=1, recovery_workers=1, field_gpu_available=False)
    f = np.asarray(m['hz'])
    db = np.asarray(m['db'])
    assert f[0] == 10 and f[-1] == 20000 and np.all(np.diff(f) > 0)
    assert all(len(m[key]) == len(f) for key in ['db', 'ohm', 'spread'])
    assert 15 < m['f3_hz'] < 16
    crossing = np.interp(np.log(m['f3_hz']), np.log(f), db)
    assert crossing == pytest.approx(max(db[f <= 200]) - 3)
    assert np.ptp(db[(f >= 20) & (f <= 100)]) < .5
    assert lab._bass_f3(f, np.zeros_like(f)) is None
    csv = lab.Playback().model({})['target_csv'].splitlines()
    assert csv[0] == 'frequency_hz,gain_db'
    assert [row.split(',')[0] for row in csv[1:]] == [f'{v:.5f}' for v in np.geomspace(20, 20000, 241)]
    # Exact legacy edge smoothing at the 20 Hz export cutoff.
    assert csv[1:4] == ['20.00000,-24.00000', '20.58401,-24.00000', '21.18507,-23.86189']


@pytest.mark.parametrize('key', ['fs_hz', 'tuning_hz'])
def test_virtual_bass_limits(key):
    assert lab.LIMITS[key][0] == 10
    assert np.isfinite(lab.physical.impedance([10, 20], lab.design({key: 10}))).all()
    with pytest.raises(ValueError, match=key):
        lab.design({key: 9.99})
    with pytest.raises(ValueError, match=key):
        lab.physical.render([0.], {key: 9.99})


def test_network():
    hz = np.geomspace(2, 20000, 401)
    for fc in (0., 1800., 4500.):
        c = lab.design({'crossover_hz': fc})
        z, low, high = lab.network(hz, c)
        np.testing.assert_allclose(1/z, low/lab.physical.impedance(hz, c) + high/8)
        assert np.all(z.real > 0)
        if not fc:
            assert np.all(low == 1) and np.all(high == 0)


def test_ideal_linear_preview_matches_render():
    p = lab.Playback()
    config = dict(wet=0, distance_m=1.05, radius_m=0)
    m = p.model(config)
    direct = lab.room(lab.design(config), lab.location(lab.design(config)), -1, False)
    assert direct.sum() == pytest.approx(1/np.linalg.norm([.9, 1.05, .2]), rel=.005)
    x = np.zeros((48000, 2))
    x[0] = .1
    y, t = p.render(x, config)
    assert t['attenuation_db'] == 0
    h = np.array(m['ir']).T * m['preview_scale'] * .5 * 10**(-12/20)
    np.testing.assert_allclose(y[:len(h)], h, atol=2e-7)
    assert np.max(np.abs(np.array(m['spread']))) == 0


def test_binaural_substitution():
    brir = np.eye(4)
    hp = np.ones((1, 2)) * .5
    p = lab.Playback(brir=brir, headphones=hp)
    with pytest.raises(ValueError):
        lab.Playback(correction=(hp, hp), brir=brir)
    x = np.zeros((30000, 2))
    x[0, 1] = .01
    y, _ = p.render(x, {})
    m = p.model(dict(radius_m=0))
    h = np.array(m['ir'][2:]).T * m['preview_scale'] * .05 * 10**(-12/20)
    np.testing.assert_allclose(y[:len(h)], h, atol=1e-7)
    np.testing.assert_allclose(y, p.render(x, dict(wet=0))[0])


def test_transformer_control():
    x = np.zeros((4096, 2))
    x[:2400, 0] = .12 * np.sin(2 * np.pi * 40 * np.arange(2400) / lab.RATE)
    player = lab.Playback()
    a, _ = player.render(x, {'amp': 'set'})
    b, _ = player.render(x, {'amp': 'set', 'primary_h': 25})
    assert np.linalg.norm(a - b) > .01 * np.linalg.norm(a) > 0
    with pytest.raises(ValueError):
        lab.design({'primary_h': 0})


def test_local_api():
    with server(0, lab.Playback()) as srv:
        worker = threading.Thread(target=srv.serve_forever)
        worker.start()
        try:
            url = f'http://127.0.0.1:{srv.server_port}'
            with urllib.request.urlopen(url+'/defaults') as r:
                assert json.load(r)['config'] == lab.DEFAULT
            bad = urllib.request.Request(url+'/model', b'{"drive_db":1000}', {'Content-Type':'application/json'})
            with pytest.raises(HTTPError) as ex:
                urllib.request.urlopen(bad)
            assert ex.value.code == 400
            bad.add_header('Origin', 'https://example.org')
            with pytest.raises(HTTPError) as ex:
                urllib.request.urlopen(bad)
            assert ex.value.code == 403
            x = np.zeros((4096, 2), dtype='<f4')
            x[0] = .02
            req = urllib.request.Request(url+'/render', x.tobytes(),
                {'Content-Type':'application/octet-stream', 'X-Config':'{"tier":"behavioral"}'})
            with urllib.request.urlopen(req) as r:
                assert json.loads(r.headers['X-Telemetry'])['peak_excursion_mm'] > 0
                rate, data = wavfile.read(io.BytesIO(r.read()))
                assert rate == 48000 and data.shape == x.shape and abs(data).max() <= .801
        finally:
            srv.shutdown()
            worker.join()


def test_render_boundaries():
    player = lab.Playback()
    x = np.zeros((24, 2))
    with pytest.raises(ValueError):
        player.render(x + .5j, {})
    with pytest.raises(ValueError, match="Physical"):
        player.render(x, {'coupling': 'coupled', 'tier': 'behavioral'})
    with pytest.raises(ValueError, match="fit"):
        player.render(x, {'coupling': 'fitted', 'tier': 'physical'})
