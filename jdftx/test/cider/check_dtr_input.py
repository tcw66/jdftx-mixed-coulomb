#!/usr/bin/env python3
"""Exercise the native DTR default and reject invalid mixing fractions."""
from pathlib import Path
import subprocess
import sys
import tempfile

executable, dataset = (Path(arg).resolve() for arg in sys.argv[1:])
with tempfile.TemporaryDirectory(prefix='jdftx-dtr-input-') as directory:
    root = Path(directory)
    for label, fraction, valid in [('default', '', True), ('negative', '-.1', False),
                                   ('above-one', '1.1', False), ('nan', 'nan', False),
                                   ('infinity', 'inf', False)]:
        source = root / f'{label}.in'
        output = root / f'{label}.out'
        source.write_text(f'''lattice Face-Centered Cubic 10.26
ion-species {dataset}
ion Si 0 0 0 1
ion Si .25 .25 .25 1
elec-ex-corr CIDER23X_NL_MGGA_DTR {fraction}
elec-cutoff 8 100
elec-n-bands 6
electronic-scf nIterations 0
''')
        result = subprocess.run([str(executable), '-n', '-i', str(source), '-o', str(output)],
                                capture_output=True, text=True)
        text = output.read_text() + result.stderr
        if valid:
            assert result.returncode == 0, text[-4000:]
            assert 'CIDER23X_NL_MGGA_DTR 0.25' in text
            assert '0.75 PBE exchange + 0.25 CIDER exchange + PBE correlation' in text
        else:
            assert result.returncode != 0 and 'xmix' in text, text[-4000:]
        print(f'DTR input {label}: passed', flush=True)
