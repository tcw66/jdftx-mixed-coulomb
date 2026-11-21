#!/usr/bin/env python3
"""Analytic PAW forces versus independently converged energy differences."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from contextlib import nullcontext

import numpy as np

binary, dataset = map(lambda arg: Path(arg).resolve(), sys.argv[1:3])
launcher = [sys.argv[3], '-n', '2'] if len(sys.argv) > 3 else []
env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
context = (nullcontext(os.environ['PAW_FORCE_TEST_DIR']) if 'PAW_FORCE_TEST_DIR' in os.environ
           else tempfile.TemporaryDirectory(prefix='jdftx-paw-forces-'))
with context as name:
    root = Path(name)
    root.mkdir(exist_ok=True)
    # Distorted diamond, inequivalent Cartesian components, finite k points
    # and a smooth frozen core exercise all force terms in a gapped solid.
    positions = np.array([[.137, .223, .319], [2.565, 2.565, 2.565]])

    def run(label, coords, extra='', success=True):
        directory = root / label
        directory.mkdir(exist_ok=True)
        text = f'''ion-species {dataset}
lattice Face-Centered Cubic 10.26
coords-type cartesian
symmetries none
core-overlap-check none
elec-cutoff 10
elec-n-bands 4
kpoint-folding 2 2 2
electronic-scf nIterations 150 nEigSteps 40 energyDiffThreshold 1e-12 eigDiffThreshold 0 residualThreshold 1e-10 mixFraction 0.3
electronic-minimize nIterations 500 energyDiffThreshold 1e-13
forces-output-coords cartesian
dump-name result.$VAR
dump End Forces Ecomponents
'''
        for row in coords:
            text += 'ion Si ' + ' '.join(f'{value:.16g}' for value in row) + ' 1\n'
        (directory / 'input.in').write_text(text + extra)
        proc = subprocess.run([*launcher, str(binary), '-c', '2', '-i', 'input.in', '-o', 'output.out'],
                              cwd=directory, env=env, capture_output=True, text=True, timeout=240)
        log = (directory / 'output.out').read_text() + proc.stderr
        assert (proc.returncode == 0) == success, log[-6000:]
        if not success:
            return log
        assert 'Done!' in log and 'SCF failed' not in log, log[-6000:]
        assert 'SCF: Converged' in log, log[-6000:]
        energy_text = (directory / 'result.Ecomponents').read_text()
        energy = re.findall(r'^\s*(?:F|Etot)\s*=\s*([\deE+.-]+)', energy_text, re.M)
        assert energy, energy_text
        force_text = (directory / 'result.force').read_text()
        forces = np.array([[float(v) for v in line.split()[2:5]]
                           for line in force_text.splitlines() if line.startswith('force Si ')])
        assert forces.shape == (2, 3) and np.isfinite(forces).all(), force_text
        return float(energy[-1]), forces

    energy, forces = run('base', positions)
    assert np.linalg.norm(forces[0]) > 1e-3, forces
    h = 2e-4
    numerical = np.zeros(3)
    for axis in range(3):
        plus, minus = positions.copy(), positions.copy()
        plus[0, axis] += h
        minus[0, axis] -= h
        ep, _ = run(f'plus-{axis}', plus)
        em, _ = run(f'minus-{axis}', minus)
        numerical[axis] = -(ep - em) / (2*h)
    error = np.max(abs(numerical - forces[0]))
    print('PAW analytic force:', forces[0], 'energy differences:', numerical,
          'maximum error [Ha/bohr]:', error, flush=True)
    np.testing.assert_allclose(forces[0], numerical, rtol=3e-4, atol=2e-5)
    # A common translation also tests the moving frozen core and compensation
    # centers; tolerate the small real-grid integration (egg-box) error.
    translated_energy, translated_forces = run('translated', positions + [.001, -.001, .001])
    np.testing.assert_allclose(translated_forces, forces, rtol=2e-3, atol=2e-4)
    assert abs(translated_energy - energy) < 2e-4
    optimized_energy, _ = run('relax', positions, 'ionic-minimize nIterations 1\n')
    assert optimized_energy < energy - 1e-6, (energy, optimized_energy)
    run('dynamics', positions, 'ionic-dynamics nSteps 1 dt 0.1\n')
    rejected = run('stress', positions, 'dump End Stress\n', success=False)
    assert 'PAW' in rejected and 'stress' in rejected.lower()
    print('PAW forces, translation, ionic step, dynamics and unsupported-stress checks passed.', flush=True)
