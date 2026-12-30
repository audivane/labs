import numpy as np
import pytest

import lab
import recovery_fit as R


def test_mapping():
    c = lab.design({"amp": "set"})
    assert R.prior(c) == pytest.approx(-.212992)
    h = np.zeros(R.F.TAPS+R.F.PRE)
    h[R.F.PRE] = 5
    profile = dict(config=c, fir=dict(volts=h, woofer=h))
    assert R.check_mapping(profile) < 1e-7


def test_constrained_ridge():
    rng = np.random.default_rng(107)
    a = rng.normal(size=(200, 20))
    y = rng.normal(size=200)
    b = -.212992
    w = R.constrained(a.T @ a, a.T @ y, .01, b)
    x = np.delete(a, R.INDEX, axis=1)
    design = np.vstack([x, .1*np.diag(np.linalg.norm(x, axis=0))])
    direct = np.linalg.lstsq(design, np.pad(y-b*a[:, R.INDEX], (0, x.shape[1])), rcond=None)[0]
    np.testing.assert_allclose(w, np.insert(direct, R.INDEX, b), atol=1e-12)


def test_windows():
    for bass, carrier, level, duration in R.PROBES:
        x = R.stimulus(bass, carrier, level, duration)
        assert np.max(abs(x)) == pytest.approx(level)
        t = np.arange(len(x))/R.RATE
        y = np.sin(2*np.pi*carrier*t)
        z = y+.01*np.cos(2*np.pi*(carrier-bass)*t)
        scores = R.metrics(y, z, bass, carrier, duration)
        assert scores["sideband_dbc"] == pytest.approx(-40, abs=1e-7)
        for key, section in (("whole_db", slice(None)), ("recovery_db", slice(-19*R.RATE//10, -R.RATE//10))):
            target = y[section]
            error = z[section]-target
            assert scores[key] == pytest.approx(10*np.log10((error@error)/(target@target)))
