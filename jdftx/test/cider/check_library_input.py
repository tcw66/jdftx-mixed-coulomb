#!/usr/bin/env python3
"""Initialize native named GPAW datasets from a separate calculation directory."""
from pathlib import Path
import subprocess
import sys
import tempfile

executable = str(Path(sys.argv[1]).resolve())
with tempfile.TemporaryDirectory(prefix='jdftx-cider-library-') as directory:
    root = Path(directory)
    for element, valence, model, bands in (
            ('Si', 4, 'CIDER26XCSURFSCI', 6),
            ('Ag', 17, 'CIDER23X_NL_MGGA_DTR 0.30', 12)):
        source, output = root / f'{element}.in', root / f'{element}.out'
        source.write_text(f'''lattice Face-Centered Cubic 10.26
ion-species CIDER/$ID_PBE.xml
ion {element} 0 0 0 1
elec-ex-corr {model}
elec-cutoff 8 100
elec-n-bands {bands}
electronic-scf nIterations 0
''')
        result = subprocess.run([executable, '-n', '-i', str(source), '-o', str(output)],
                                cwd=root, capture_output=True, text=True, timeout=90)
        text = output.read_text() + result.stderr
        assert result.returncode == 0, text[-6000:]
        assert f'/CIDER/{element}_PBE.xml' in text
        assert f'valence={valence},' in text
        assert 'Dry run successful' in text
        print(f'PASS: native CIDER {element} ({valence} valence) initialization')
