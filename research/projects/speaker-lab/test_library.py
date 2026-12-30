"""Loopback transfers use a private library and synthetic fixtures only."""
import json
from datetime import datetime
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
from scipy.io import wavfile

import coupled_fit
import lab
import library
import native_fit
import serve


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path))
    with serve.server(0, lab.Playback()) as srv:
        thread = threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': .05})
        thread.start()
        try:
            def call(path, data=None, *, status=200, headers=None):
                request = Request(f'http://127.0.0.1:{srv.server_port}' + path,
                                  None if data is None else json.dumps(data).encode(),
                                  {'Content-Type': 'application/json', **(headers or {})})
                try:
                    with urlopen(request) as response:
                        assert response.status == status
                        return json.load(response)
                except HTTPError as error:
                    assert error.code == status
                    if status == 400:
                        assert json.load(error)['error']
            yield call, srv, tmp_path / 'audivane/library'
        finally:
            srv.shutdown()
            thread.join()


def test_roomcal_target(api, monkeypatch):
    call, _, root = api
    config = {'radius_m': 0, 'tuning_hz': 30}
    for path in ('/library', '/library/target', '/library/speaker', '/destination'):
        call(path, None if path == '/library' else {}, status=403, headers={'Origin': 'https://example.org'})
    for data in ({'name': '../outside'}, {'wet': 5}, [], 'untrusted'):
        call('/library/target', data, status=400)
    assert not root.exists()
    monkeypatch.syspath_prepend(str(lab.ROOT / 'cal'))
    target = pytest.importorskip('roomcal.target')
    target_library = pytest.importorskip('roomcal.server.target_library')
    previous = None
    for _ in range(2):
        saved = call('/library/target', config)
        assert saved['name'] in target_library.names()
        path = root / 'target' / saved['name']
        assert path != previous and path.suffix == '.csv'
        assert not path.stat().st_mode & 0o222
        assert path.read_text() == call('/model', config)['target_csv']
        knots = target.load(path)
        assert (knots[0][0], knots[-1][0]) == (20, 20000)
        previous = path
    assert len(list(path.parent.iterdir())) == 2


def test_speaker_library_uses_native_validation(api, monkeypatch):
    from test_coupled_fit import stand_in
    call, srv, root = api
    monkeypatch.setattr(coupled_fit, '_teacher', stand_in)
    monkeypatch.setattr(lab, 'render_room', lambda *_: np.array([.1, -.2]))
    c = dict(amp='set', tier='physical', coupling='fitted')
    info = call('/fit', c)
    headers = {'X-Fit-Id': info['fit_id']}
    call('/library/speaker', c, status=400)
    call('/library/speaker', c | {'coupling': 'fixed'}, headers=headers, status=400)
    call('/library/speaker', c | {'amp': 'pp'}, headers=headers, status=400)
    assert not root.exists()
    srv.player.correction = (np.array([.5]), np.array([.3]))
    saved = call('/library/speaker', c, headers=headers)
    path = root / 'speaker' / saved['name']
    assert path.suffix == '.json' and not path.stat().st_mode & 0o222
    model = json.loads(path.read_bytes())
    assert model == call('/native', c, headers=headers)
    assert model['destination'] == 'neutral-roomcal'
    monkeypatch.setattr(native_fit, 'MAX_LIVE_ROOM_TAPS', 1)
    call('/library/speaker', c, headers=headers, status=400)
    srv.player = lab.Playback(brir=np.eye(4), fit=srv.player.fit)
    call('/library/speaker', c, headers=headers, status=400)
    assert list(path.parent.iterdir()) == [path]


def test_library_destinations_and_stale_tabs(api):
    call, srv, root = api
    assert call('/library') == []
    for kind, channels in [('brir', 4), ('hrtf', 4), ('headphone', 2)]:
        folder = root / kind
        folder.mkdir(parents=True)
        wavfile.write(folder / 'Studio.wav', 48000, np.eye(channels, dtype=np.float32))
    wavfile.write(root / 'brir/Wrong.wav', 44100, np.eye(2))
    (root / 'hrtf/ignore.sofa').touch()
    (root / 'brir/link.wav').symlink_to(root / 'hrtf/Studio.wav')
    (root / 'brir/folder.wav').mkdir()
    items = call('/library')
    assert len(items) == 4 and not srv.player.brir
    ids = {i['kind']: i['id'] for i in items if i['name'] == 'Studio.wav'}
    wrong = next(i['id'] for i in items if i['name'] == 'Wrong.wav')
    for selection in ({}, {'id': '../Studio.wav'}, {'id': ids['headphone']},
                      {'id': ids['hrtf'], 'headphone': ids['brir']}, {'id': wrong}):
        call('/destination', selection, status=400)
    for i, kind in enumerate(('brir', 'hrtf')):
        headers = {'X-Destination-Id': str(i)}
        active = call('/destination', {'id': ids[kind], 'headphone': ids['headphone']}, headers=headers)
        assert active['binaural'] and active['headphone_eq'] and not active['calibrated']
        np.testing.assert_array_equal(srv.player.brir, np.eye(4))
        np.testing.assert_array_equal(srv.player.headphones, np.eye(2))
        call('/destination', {'id': ''}, headers=headers, status=400)
        call('/model', {}, headers=headers, status=400)
    headers = {'X-Destination-Id': '2'}
    before = srv.player
    call('/destination', {'id': wrong}, headers=headers, status=400)
    assert srv.player is before
    result = call('/destination', {'id': ''}, headers=headers)
    assert not result['binaural'] and not result['headphone_eq'] and not result['destination']


def test_roomcal_destination(api, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(lab.ROOT / 'cal'))
    pytest.importorskip('roomcal.server.session')
    call, srv, _ = api
    session = tmp_path / 'roomcal/Studio'
    session.mkdir(parents=True)
    manifest = session / 'session.json'
    seat = dict(id='p01', role='seat', started=1, status='good', include=True, stale=False)
    for mid in ('../../escape', 'session'):
        manifest.write_text(json.dumps(dict(measurements=[seat | dict(id=mid)])))
        call('/destination', {'id': call('/library')[0]['id']}, status=400)
    manifest.write_text(json.dumps(dict(measurements=[seat, seat | dict(id='missing', include=False)])))
    selection = {'id': call('/library')[0]['id']}
    meta = dict(cfg=dict(fs=48000), info=dict(ir_pre_samples=4800),
                targets={ch: dict(peak_ms=0.) for ch in 'LR'})
    (session / 'p01.json').write_text(json.dumps(meta))
    ir = np.zeros(52800)
    ir[4800] = .05
    np.savez(session / 'p01.npz', ir_L=ir, ir_R=ir)
    (session / 'mic-cal.txt').symlink_to(manifest)
    call('/destination', selection, status=400)
    (session / 'mic-cal.txt').unlink()
    result = call('/destination', selection)
    assert result['calibrated'] and not result['binaural'] and 'Studio' in result['destination']
    assert all(np.isfinite(h).all() for h in srv.player.correction)


def test_no_symlinked_library_or_overwrite(api, tmp_path, monkeypatch):
    call, _, root = api
    outside = tmp_path / 'outside'
    outside.mkdir()
    root.mkdir(parents=True)
    (root / 'target').symlink_to(outside, target_is_directory=True)
    (root / 'brir').symlink_to(outside, target_is_directory=True)
    (outside / 'file.wav').touch()
    assert not call('/library')
    call('/library/target', {'radius_m': 0}, status=400)
    assert [p.name for p in outside.iterdir()] == ['file.wav']
    library_time = datetime.now()
    monkeypatch.setattr(library, 'datetime', type('Clock', (), {'now': lambda: library_time}))
    first = library.save('speaker', lab.DEFAULT, b'original')
    second = library.save('speaker', lab.DEFAULT, b'next')
    assert first != second
    assert (root / 'speaker' / first['name']).read_bytes() == b'original'


def test_physical_export_without_fit(api, monkeypatch):
    from dataclasses import asdict
    call, srv, root = api
    monkeypatch.setattr(lab, 'render_room', lambda c, seat, side, high: np.array([side, float(high)]))
    monkeypatch.setattr(native_fit, 'MAX_LIVE_ROOM_TAPS', 1)
    c = dict(tier='physical', coupling='coupled', crossover_hz=0, le_mh=.5, heat=.7)
    model = call('/physical', c)
    d, scales = lab.physical._parameters(c)
    assert model == dict(version='speaker-physical-1', rate=48000, peak=1., amp='ideal',
                         factor=4, primary_h=9.92, driver=asdict(d), scales=list(scales),
                         crossover_hz=0, tweeter='flat', shared=False,
                         room=dict(woofer=[[-1., 0.], [1., 0.]], tweeter=[[0.], [0.]]))
    assert model['driver']['le'] == .0005
    c.update(amp='pp', supply='shared', tweeter='physical', crossover_hz=1200, factor=8)
    srv.player.correction = (np.array([.25, .5]), np.array([.75]))
    saved = call('/library/physical', c)
    path = root / 'physical' / saved['name']
    assert path.suffix == '.json' and not path.stat().st_mode & 0o222
    assert not (root / 'speaker').exists() and srv.player.fit is None
    model = json.loads(path.read_bytes())
    assert model == call('/physical', c)
    assert model['shared'] is True and model['factor'] == 8 and model['tweeter'] == 'physical'
    assert model['destination'] == 'neutral-roomcal'
    np.testing.assert_allclose(model['room']['tweeter'][0], [-.25, -.25, .5])
    np.testing.assert_allclose(model['room']['tweeter'][1], [.75, .75])


def test_physical_export_validation(api, monkeypatch):
    call, srv, root = api
    c = dict(tier='physical', coupling='coupled')
    for path in ('/physical', '/library/physical'):
        call(path, c, status=403, headers={'Origin': 'https://example.org'})
        call(path, c, status=400, headers={'X-Destination-Id': '1'})
        for bad in (dict(tier='linear'), dict(coupling='fitted'), dict(coupling='fixed'),
                    dict(factor=2), dict(factor=True), dict(factor=4.), dict(supply='shared'),
                    dict(tweeter='physical', crossover_hz=0), dict(heat=3), dict(radiators_only=True)):
            call(path, c | bad, status=400)
    for player in (lab.Playback(nam_path='capture'), lab.Playback(brir=np.eye(4)),
                   lab.Playback(correction=([np.nan], [1.]))):
        srv.player = player
        call('/library/physical', c, status=400)
    srv.player = lab.Playback()
    monkeypatch.setattr(lab, 'render_room', lambda *_: np.array([np.nan]))
    call('/library/physical', c, status=400)
    monkeypatch.setattr(lab, 'render_room', lambda *_: np.ones(2))
    monkeypatch.setattr(native_fit, 'MAX_ROOM_TAPS', 1)
    call('/library/physical', c, status=400)
    assert not root.exists()


def test_physical_save_rechecks_destination(api, monkeypatch):
    call, srv, root = api

    def changed(*args):
        srv.destination_id += 1
        return np.ones(1)

    monkeypatch.setattr(lab, 'render_room', changed)
    call('/library/physical', dict(tier='physical', coupling='coupled'), status=400)
    assert srv.destination_id and not root.exists()
