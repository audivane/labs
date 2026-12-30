"""Check actual WAV contents, gain accounting, validation and privacy."""
import io
import json
import zipfile

import numpy as np
import pytest
from scipy.io import wavfile

import lab
from pairs import render_pair


def unpack(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert sorted(archive.namelist()) == ['A.wav', 'B.wav', 'manifest.json']
        manifest = json.loads(archive.read('manifest.json'))
        waves = {}
        for side in ('A', 'B'):
            rate, samples = wavfile.read(io.BytesIO(archive.read(side+'.wav')))
            assert rate == manifest['sample_rate_hz'] == 48000
            assert samples.shape == (manifest['frames'], 2)
            assert samples.dtype == np.float32 and np.isfinite(samples).all()
            assert np.max(abs(samples)) <= .5
            assert np.sqrt(np.mean(samples**2)) == pytest.approx(manifest['matched_rms'], rel=1e-6)
            waves[side] = samples
        return manifest, waves


@pytest.mark.parametrize('level', [.05, .8])
def test_downward_match_and_privacy(level):
    x = np.zeros((100, 2))
    x[0] = [1., -.25]
    outputs = [x*level, np.full_like(x, level*.75)]

    class Player:
        nam_path = '/private/source.nam'

        def __init__(self):
            self.calls = []

        def render(self, source, config):
            np.testing.assert_array_equal(source, x)
            self.calls.append(config)
            return outputs[len(self.calls)-1], {'attenuation_db': 6., 'path': self.nam_path}

    player = Player()
    designs = {'B': {'drive_db': -3.}, 'A': {'drive_db': -18.}}
    data = render_pair(player, x, designs)
    assert b'/private' not in data
    manifest, waves = unpack(data)
    assert manifest['routing'] == dict(brir=False, headphones=False, correction=False, nam=True)
    assert player.calls == [lab.design(designs[k]) for k in 'AB']
    assert np.max(abs(waves['A'])) == pytest.approx(min(level, .5))
    for i, side in enumerate('AB'):
        s = manifest['sides'][side]
        assert s['config'] == player.calls[i]
        assert s['render_attenuation_db'] == 6
        assert s['raw_rms_db'] == pytest.approx(10*np.log10(np.mean(outputs[i]**2))+6)
        assert s['raw_peak_db'] == pytest.approx(20*np.log10(abs(outputs[i]).max())+6)
        assert s['match_trim_db'] <= 0
        np.testing.assert_allclose(waves[side], outputs[i]*10**(s['match_trim_db']/20), rtol=1e-6)


def test_lab_render():
    x = np.zeros((8192, 2))
    x[0, 0] = .4
    designs = {'A': {'wet': 0}, 'B': {'wet': 0, 'vented': False, 'tier': 'behavioral'}}
    manifest, waves = unpack(render_pair(lab.Playback(), x, designs))
    assert manifest['frames'] == len(x)
    assert not np.array_equal(waves['A'], waves['B'])
    assert all(not w[:, 1].any() for w in waves.values())


@pytest.mark.parametrize('designs', [None, {}, {'A': {}}, {'A': {}, 'B': {}, 'C': {}},
                                    {'A': {}, 'B': {'path': 'unexpected'}}])
def test_validate_before_render(designs):
    with pytest.raises(ValueError):
        render_pair(None, np.ones((100, 2)), designs)


def test_reject_silence():
    designs = {'A': {}, 'B': {}}
    with pytest.raises(ValueError, match='silent'):
        render_pair(lab.Playback(), np.zeros((480, 2)), designs)
    player = lab.Playback(correction=(np.zeros(1), np.zeros(1)))
    with pytest.raises(ValueError, match='silent'):
        render_pair(player, np.ones((480, 2)), designs)
