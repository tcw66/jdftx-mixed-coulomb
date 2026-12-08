#!/usr/bin/env python3
"""Matched standard-GPAW silicon PAW SCF, with absolute reference alignment."""
from pathlib import Path
import json
import re
import subprocess
import sys

import numpy as np

executable, helper, work = map(Path, sys.argv[1:4])
sys.path.insert(0, str(helper.parent))
from cider_worker import Evaluator
worker = Evaluator(*sys.argv[4:6])  # initialize compatible FFT libraries before GPAW
from gpaw import GPAW, PW, FermiDirac, Mixer
from gpaw.setup_data import SetupData, search_for_file
from ciderpress.gpaw.cider_paw import CiderMGGAPASDW
from ase import Atoms
from ase.units import Bohr, Hartree

try:
    _, xml = search_for_file('Si.PBE')
except FileNotFoundError:
    print('Standard GPAW Si.PBE dataset unavailable; skipping matched SCF.')
    sys.exit(77)
work.mkdir(parents=True, exist_ok=True)
dataset = work / 'Si.PBE.xml'
dataset.write_bytes(xml if isinstance(xml, bytes) else xml.encode())
data = SetupData('Si', 'PBE', readxml=False)
data.read_xml(source=dataset.read_bytes())
cell = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 10.26 / 2
atoms = Atoms('Si2', scaled_positions=[[0, 0, 0], [.25, .25, .25]], cell=cell*Bohr, pbc=True)
atoms.calc = GPAW(mode=PW(12*Hartree), xc=CiderMGGAPASDW(worker.xc.cider_kernel),
                  setups={'Si': data}, kpts={'size': (2, 2, 2), 'gamma': True}, nbands=6,
                  occupations=FermiDirac(.001*Hartree), mixer=Mixer(.1, 6, 50),
                  convergence={'energy': 1e-7, 'density': 1e-7}, symmetry='off',
                  txt=str(work/'gpaw.out'))
gpaw_energy = atoms.get_potential_energy()
eigenvalues = np.array([atoms.calc.get_eigenvalues(kpt=k)
                       for k in range(len(atoms.calc.get_ibz_k_points()))])
gpaw_gap = float(eigenvalues[:, 4].min() - eigenvalues[:, 3].max())
reference = atoms.calc.wfs.setups.Eref
assert tuple(atoms.calc.density.finegd.N_c) == (32, 32, 32)
source = f'''ion-species {dataset}
lattice Face-Centered Cubic 10.26
ion Si 0 0 0 1
ion Si .25 .25 .25 1
elec-ex-corr {worker.model_name}{(' ' + str(worker.xmix)) if worker.model_name != 'CIDER26XCSURFSCI' else ''}
elec-cutoff 12 60
fftbox 32 32 32
kpoint-folding 2 2 2
elec-n-bands 6
elec-smearing Fermi .001
electronic-scf nIterations 100 energyDiffThreshold 0 residualThreshold 1e-6 eigDiffThreshold 1e-9 nEigSteps 30 mixFraction .3
dump-name {work}/silicon.$VAR
dump End Ecomponents Forces EigStats
'''
(work/'silicon.in').write_text(source)
subprocess.run([str(executable), '-i', str(work/'silicon.in'), '-o', str(work/'jdftx.out')], check=True)
output = (work/'jdftx.out').read_text().rsplit('Start date and time:', 1)[-1]
assert 'SCF: Converged' in output
native = float(re.findall(r'^\s+F\s*=\s*([-0-9.]+)', output, re.M)[-1])
aligned = (native-reference)*Hartree
error = abs(aligned-gpaw_energy)/len(atoms)
native_gap = float(re.findall(r'HOMO-LUMO gap:\s*([-+0-9.]+)', output)[-1])*Hartree
gap_error = abs(native_gap-gpaw_gap)
report = dict(gpaw_energy_eV=gpaw_energy, jdftx_absolute_energy_Ha=native,
              dataset_reference_energy_Ha=reference, jdftx_aligned_energy_eV=aligned,
              error_meV_per_atom=1000*error, gpaw_gap_eV=gpaw_gap,
              jdftx_gap_eV=native_gap, gap_difference_meV=1000*gap_error)
(work/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2), flush=True)
# Solver and radial/reciprocal quadrature differ; this is a finite-cutoff
# cross-code regression, not a promise of identical publication benchmarks.
assert error < .001, f'Silicon PAW cross-code difference {1000*error:.6g} meV/atom exceeds 1 meV/atom'
assert gap_error < .005, f'Silicon PAW cross-code gap difference {1000*gap_error:.6g} meV exceeds 5 meV'
