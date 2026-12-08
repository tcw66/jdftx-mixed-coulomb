#!/usr/bin/env python3
"""PAW symmetry: full/reduced SCF parity and displaced-atom ionic derivative."""
from pathlib import Path
import json
import re
import subprocess
import sys

import numpy as np

executable, helper, work = (Path(arg).resolve() for arg in sys.argv[1:])
sys.path.insert(0, str(helper.parent))
from cider_worker import Evaluator
Evaluator()  # Load compatible FFT libraries before GPAW.
from gpaw.setup_data import search_for_file

try:
    _, source = search_for_file('Si.PBE')
except FileNotFoundError:
    sys.exit(77)
work.mkdir(parents=True, exist_ok=True)
dataset = work / 'Si.PBE.xml'
dataset.write_bytes(source if isinstance(source, bytes) else source.encode())


def run(name, position, symmetry):
    prefix = work / name
    prefix.with_suffix('.in').write_text(f'''ion-species {dataset}
lattice Face-Centered Cubic 10.26
ion Si 0 0 0 1
ion Si {position} .25 .25 1
elec-ex-corr CIDER26XCSURFSCI
elec-cutoff 12 60
fftbox 32 32 32
kpoint-folding 2 2 2
elec-n-bands 6
elec-smearing Fermi .001
electronic-scf nIterations 100 energyDiffThreshold 0 residualThreshold 1e-8 eigDiffThreshold 1e-9 nEigSteps 30
symmetries {symmetry}
dump-name {prefix}.$VAR
dump End Ecomponents Forces ElecDensity KEdensity
''')
    subprocess.run([str(executable), '-i', str(prefix.with_suffix('.in')),
                    '-o', str(prefix.with_suffix('.out'))], check=True)
    output = prefix.with_suffix('.out').read_text()
    assert 'SCF: Converged' in output, name
    energy = float(re.findall(r'^\s+F\s*=\s*([-0-9.]+)', output, re.M)[-1])
    forces = np.array([line.split()[2:5] for line in
                       prefix.with_suffix('.force').read_text().splitlines()
                       if line.startswith('force ')], dtype=float)
    return energy, forces, output


reduced = run('reduced', .25, 'automatic')
full = run('full', .25, 'none')
assert 'enabled with 48 operations' in reduced[2]
assert 'Reduced to 3 k-points' in reduced[2]
energy_error = abs(reduced[0] - full[0])
assert energy_error < 2e-7, energy_error
field_errors = {}
for field in ('n', 'tau'):
    difference = np.fromfile(work / f'reduced.{field}') - np.fromfile(work / f'full.{field}')
    field_errors[field] = float(np.max(np.abs(difference)))
    assert field_errors[field] < 2e-6, field_errors

center = run('center', .26, 'automatic')
baseline = run('center-full', .26, 'none')
assert 'retaining' in center[2]  # Exercise fractional translations off the grid.
assert abs(center[0] - baseline[0]) < 2e-7
lattice_vector_length = 10.26 / np.sqrt(2)
force_error = float(np.max(np.abs(center[1] - baseline[1])) / lattice_vector_length)
assert force_error < 2e-6, force_error
plus = run('plus', .2601, 'automatic')
minus = run('minus', .2599, 'automatic')
fd = (plus[0] - minus[0]) / .0002
analytic = -center[1][1, 0]  # Covariant force: derivative of fractional x.
derivative_error = abs(fd - analytic) / lattice_vector_length
# PASDW has a residual finite-grid force error; use the existing PAW force
# accuracy target in Ha/bohr, independently of the symmetry parity checks.
assert derivative_error < 1e-5, (fd, analytic, derivative_error)
report = dict(energy_difference_Ha=energy_error, field_max_errors=field_errors,
              force_difference_Ha_per_bohr=force_error,
              ionic_derivative_error_Ha_per_bohr=derivative_error)
(work / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2), flush=True)
