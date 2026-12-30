"""Cold, continuous-time model of the sealed 26 mm tweeter and crossover."""
import numpy as np


def network(f, c):
    """Return branch impedance (ohm) and on-axis pressure at 1 m (Pa/terminal V)."""
    if np.iscomplexobj(f):
        raise ValueError('Real frequencies required')
    f = np.asarray(f, dtype=float)
    if not np.isfinite(f).all() or np.any(f < 0):
        raise ValueError('Expected finite nonnegative frequencies')
    z = np.full(f.shape, np.inf, dtype=complex)
    if not c['crossover_hz']:
        return z, np.zeros_like(z)
    s = 2j*np.pi*f
    # At DC the capacitor is open. Dynamic stiffness stays finite at rest.
    stiffness = 6000 + s*(.5 + s*.00018)
    np.divide(8*2*np.pi*c['crossover_hz'], s, out=z, where=f > 0)
    z += 6.4 + s*.00005 + s*3.2**2/stiffness
    pressure = 1.184/(2*np.pi) * (np.pi*.013**2) * s**2 * 3.2/stiffness/z
    return z, pressure
