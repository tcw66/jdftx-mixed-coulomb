#!/usr/bin/env python3
"""Verify the PBE limit and linear mixing of all DTR XC adjoints."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from cider_worker import Evaluator

model = 'CIDER23X_NL_MGGA_DTR'
for invalid in (-.1, 1.1, float('nan'), float('inf')):
    try:
        Evaluator(model, invalid)
    except ValueError:
        pass
    else:
        raise AssertionError(f'Accepted invalid exchange fraction {invalid}')

shape = (10, 12, 14)
xyz = np.meshgrid(*(2*np.pi*np.arange(s)/s for s in shape), indexing='ij')
profile = .2*np.cos(xyz[0]) + .1*np.sin(xyz[1]) + .1*np.cos(xyz[2])
cell = np.array([[8., .2, .4], [.1, 9., -.2], [.3, .5, 10.]])
for ns in (1, 2):
    n = np.array([.05*(1 + profile + .07*s)/ns for s in range(ns)])
    sigma = np.array([.0003*(1 + .2*profile)/ns**2 for _ in range(2*ns-1)])
    if ns == 2:
        sigma[1] *= .3
    tau = np.array([.02*(1 + .3*profile + .05*s)/ns for s in range(ns)])
    results = {}
    for mix in (0., .25, .3, 1.):
        evaluator = Evaluator(model, mix)
        results[mix] = evaluator.evaluate(n, sigma, tau, cell, stress=True)
    from gpaw.xc.libxc import LibXC
    energy, vn, vs = np.zeros(shape), np.zeros_like(n), np.zeros_like(sigma)
    LibXC('PBE').calculate(energy, n, vn, sigma, vs)
    for actual, expected in zip(results[0.], (energy, vn, vs, np.zeros_like(tau), np.zeros((3, 3)))):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)
    for mix in (.25, .3):
        for actual, zero, one in zip(results[mix], results[0.], results[1.]):
            np.testing.assert_allclose(actual, (1-mix)*zero + mix*one, rtol=2e-11, atol=2e-11)
    print(f'DTR nspin={ns}: PBE limit and 25%/30% energy, potential, tau, stress mixing passed.', flush=True)
