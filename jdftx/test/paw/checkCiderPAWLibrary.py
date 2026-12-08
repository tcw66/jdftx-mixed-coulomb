#!/usr/bin/env python3
"""Check packaged dataset integrity, native parsing, and radial-grid equivalence."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

checker, library = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
manifest = json.loads((library / 'manifest.json').read_text())
entries = manifest['datasets']
assert len(entries) == 101 and len({e['element'] for e in entries}) == 83
assert next(e for e in entries if e['file'] == 'Ag_PBE.xml')['valence'] == 17
assert next(e for e in entries if e['file'] == 'Ag_PBE_11.xml')['valence'] == 11
assert next(e for e in entries if e['file'] == 'Si_PBE.xml')['sha256'] == (
    '0aa19879151436256932482c79ff59c80b803145982514b8041ed41d84e02d82')


def run(path, parse_only=False):
    result = subprocess.run([str(checker), str(path)] + (['--parse-only'] if parse_only else []),
                            env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=120)
    if result.returncode:
        raise RuntimeError(f'{path}:\n{result.stdout}')
    return result.stdout


def check(entry):
    path = library / entry['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], path
    run(path, True)


with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(check, entries))

# The two rational grid encodings describe identical physics. Exercise the
# integration weights and full on-site PBE energy/derivative checks with both.
original = library / 'Si_PBE.xml'
root = ET.fromstring(original.read_bytes())
grid = root.find('radial_grid')
assert grid.get('eq') == 'r=a*i/(n-i)'
a, n = float(grid.get('a')), float(grid.get('n'))
replacement = ('<radial_grid ' + ' '.join(f'{key}="{value}"' for key, value in
    dict(grid.attrib, eq='r=a*i/(1-b*i)', a=format(a/n, '.17g'), b=format(1/n, '.17g')).items()) + '/>')
with tempfile.TemporaryDirectory(prefix='cider-paw-library-') as tmp:
    converted = Path(tmp) / 'Si_PBE.xml'
    converted.write_text(re.sub(r'<radial_grid\b[^>]*/>', lambda _: replacement,
                               original.read_text(), count=1))
    energies = [float(re.search(r'Onsite reference energy (\S+)', run(path)).group(1))
                for path in (original, converted)]
    assert abs(energies[0] - energies[1]) < 1e-9, energies
print(f'PASS: {len(entries)} dataset hashes and native imports; equivalent-grid on-site energies {energies}')
