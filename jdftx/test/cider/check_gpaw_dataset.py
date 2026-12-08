#!/usr/bin/env python3
"""GPAW Gaussian/rational-mesh import: radial identities and full adjoints."""
from pathlib import Path
import subprocess
import sys
import tempfile

helper, data_check, orbital_check = map(Path, sys.argv[1:])
sys.path.insert(0, str(helper.parent))
from cider_worker import Evaluator
Evaluator()
from gpaw.setup_data import search_for_file
try:
    _, source = search_for_file('Si.PBE')
except FileNotFoundError:
    sys.exit(77)
with tempfile.TemporaryDirectory(prefix='jdftx-cider-gpaw-') as directory:
    work = Path(directory)
    dataset = work/'Si.PBE.xml'
    dataset.write_bytes(source if isinstance(source, bytes) else source.encode())
    subprocess.run([str(data_check), str(dataset)], check=True)
    (work/'input.in').write_text(f'''ion-species {dataset}
lattice Face-Centered Cubic 10.26
ion Si .013 .021 .007 1
ion Si .25 .25 .25 1
elec-ex-corr CIDER26XCSURFSCI
elec-cutoff 8 100
elec-n-bands 6
elec-smearing Fermi .001
electronic-scf nIterations 0
''')
    subprocess.run([str(orbital_check), '-i', str(work/'input.in')], check=True)
