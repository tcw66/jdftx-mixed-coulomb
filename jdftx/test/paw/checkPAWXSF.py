#!/usr/bin/env python3
"""Synthetic end-to-end createXSF checks; no PAW datasets or Octave required."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

script = Path(__file__).resolve().parents[2] / 'scripts/createXSF'
with tempfile.TemporaryDirectory(prefix='paw-xsf-') as directory:
    root = Path(directory)
    log = root/'run.out'
    log.write_text('''Executable jdftx with command-line: -i test.in
coords-type Lattice
dump-name test.$VAR
ion Si 0 0 0 0
Initializing the Grid
R =
[ 1 0.333333 0 ]
[ 0 1.23457 0 ]
[ 0 0 1 ]
Chosen fftbox size [ 4 4 4 ]
''')
    primitive = np.array([[1, 1/3, 0], [0, 1.23456789, 0], [0, 0, 1]])
    shape = (4, 4, 4)
    k = [0.25, 0, 0]
    psi = np.full(shape, 1+2j)
    bloch = psi*np.exp(2j*np.pi*0.25*np.arange(4)/4)[:, None, None]
    metadata = dict(format='JDFTx-PAW-2', states=1, bands=1, fft_grid=shape,
                    lattice_columns_bohr=primitive.T.tolist(), kpoints_reciprocal=[k],
                    basis_sizes=[1], wavefunction_offsets_bytes=[0],
                    outputs=dict(wavefunctions=True, real_space_wavefunctions=True,
                                 eigenvalues=False, overlap=False, momenta=False))
    prefix = str(root/'state.paw')
    Path(prefix+'.Gvectors').write_text('0 0 0\n')
    np.array([1+2j], dtype='<c16').tofile(prefix+'.wfns')
    psi.astype('<c16').tofile(prefix+'.q0.b0.rs')

    def check(arguments, expected, atoms=1):
        output = root/'orbital.xsf'
        subprocess.run([str(script), str(log), str(output), *arguments], check=True)
        text = output.read_text()
        lines = text.splitlines()
        expected_lattice = primitive @ np.diag([atoms, 1, 1])
        np.testing.assert_allclose(np.loadtxt(lines[2:5]), expected_lattice.T * 0.529177210903, rtol=1e-10)
        assert lines[5] == 'PRIMCOORD'
        assert int(lines[6].split()[0]) == atoms
        start = next(i for i, line in enumerate(lines) if line.startswith(' BEGIN_DATAGRID_3D_'))
        dimensions = tuple(map(int, lines[start+1].split()))
        values = np.array([float(line) for line in lines[start+6:-2]]).reshape(dimensions, order='F')
        np.testing.assert_allclose(values, expected, atol=1e-11, rtol=1e-11)

    padded = bloch
    for axis, phase in enumerate(k):
        padded = np.concatenate((padded, np.take(padded, [0], axis=axis)*np.exp(2j*np.pi*phase)), axis=axis)
    for reciprocal in [True, False]:
        metadata['outputs']['wavefunctions'] = reciprocal
        Path(prefix+'.json').write_text(json.dumps(metadata))
        for component, expected in [('real', padded.real), ('imag', padded.imag),
                                     ('abs', abs(padded)), ('density', abs(padded)**2)]:
            check(['--paw', prefix, '--bloch', '--component', component], expected)

    wp = str(root/'wannier')
    wm = dict(format='JDFTx-PAW-Wannier-1', orbitals=1, basis_size=1, fft_grid=shape,
              reciprocal_wavefunctions=True, real_space_wavefunctions=True,
              lattice_columns_bohr=(primitive @ np.diag([2, 1, 1])).T.tolist(),
              primitive_lattice_columns_bohr=primitive.T.tolist(),
              translation_supercell=[0.5, 0.5, 0.5], supercell_kpoint=k)
    Path(wp+'.mlwfCAE.header').write_text('1 1\nGT\n0 0 0\n')
    np.array([1+2j], dtype='<c16').tofile(wp+'.mlwfCAE')
    bloch.astype('<c16').tofile(wp+'.0.mlwfAE')
    for reciprocal in [True, False]:
        wm['reciprocal_wavefunctions'] = reciprocal
        Path(wp+'.mlwfCAE.json').write_text(json.dumps(wm))
        check(['--paw-wannier', wp, '--component', 'imag'], padded.imag, atoms=2)
    failure = subprocess.run([str(script), str(log), str(root/'bad.xsf'), '--paw', prefix,
                              '--band', '1'], capture_output=True)
    assert failure.returncode != 0
print('PAW XSF: reciprocal/real-space Bloch and Wannier exports, components, phases and invalid selection passed')
