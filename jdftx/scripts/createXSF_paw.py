#!/usr/bin/env python3
"""AE backend for createXSF; structure files are extracted by its awk parser."""
import argparse
import itertools
from pathlib import Path

import numpy as np
from read_paw import PAWExport
from read_paw_wannier import PAWWannierExport


def boundary_values(field, kpoint):
    """Write x-fastest XSF data including Bloch-correct boundary planes."""
    values = field
    for axis, k in enumerate(kpoint):
        edge = np.take(values, [0], axis=axis) * np.exp(2j*np.pi*k)
        values = np.concatenate((values, edge), axis=axis)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('structure', type=Path)
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--paw', help='Bloch export prefix, including .paw')
    mode.add_argument('--paw-wannier', help='Wannier dump prefix before .$VAR')
    parser.add_argument('--state', type=int, default=0)
    parser.add_argument('--band', type=int, default=0)
    parser.add_argument('--orbital', type=int, default=0)
    parser.add_argument('--bloch', action='store_true')
    parser.add_argument('--component', choices=['real', 'imag', 'abs', 'density'], default='real')
    args = parser.parse_args()
    if args.paw:
        data = PAWExport(args.paw)
        if not 0 <= args.band < data.bands:
            parser.error('Band index outside exported range')
        data._check_state(args.state)
        if data.outputs['wavefunctions']:
            gs, coefficients = data.wavefunction(args.state)
            shape = np.array(data.metadata.get('fft_grid') or (2*np.max(abs(gs), axis=0)+1))
            grid = np.zeros(tuple(shape), dtype=complex)
            indices = gs % shape
            grid[tuple(indices.T)] = coefficients[args.band]
            psi = np.fft.ifftn(grid) * np.prod(shape)
        else:
            if not data.outputs['real_space_wavefunctions']:
                parser.error('Export contains no AE wavefunctions')
            shape = tuple(data.metadata['fft_grid'])
            psi = np.fromfile(data.prefix + f'.q{args.state}.b{args.band}.rs',
                              dtype=data.complex_dtype).reshape(shape)
        if args.bloch:
            psi = data._bloch_phase(psi[None], args.state)[0]
        lattice = np.array(data.metadata['lattice_columns_bohr']).T
        k = data.metadata['kpoints_reciprocal'][args.state] if args.bloch else [0, 0, 0]
        primitive = lattice
    else:
        if args.bloch or args.state or args.band:
            parser.error('--bloch, --state and --band apply only to --paw')
        data = PAWWannierExport(args.paw_wannier)
        psi = data.real_space(args.orbital)
        lattice = np.array(data.metadata['lattice_columns_bohr']).T
        primitive = np.array(data.metadata['primitive_lattice_columns_bohr']).T
        k = data.metadata['supercell_kpoint']
    root = args.structure
    steps, atoms, cartesian = np.loadtxt(root/'dimensions', dtype=int)
    names = (root/'ionNames').read_text().split()
    positions = np.loadtxt(root/f'ionpos.{steps}', ndmin=2)
    source_lattice = np.loadtxt(root/'lattice.0')
    for step in range(1, steps + 2):
        if (root/f'lattice.{step}').exists():
            source_lattice = np.loadtxt(root/f'lattice.{step}')
    # The output log prints only six significant digits; metadata is full precision.
    if not np.allclose(source_lattice, primitive, atol=1e-5, rtol=5e-6):
        parser.error('Output structure lattice does not match AE export metadata')
    if not cartesian:
        positions = positions @ primitive.T
    fractional = positions @ np.linalg.inv(lattice).T
    if args.paw_wannier:
        # Enumerate primitive translations inside the supercell, including skew cells.
        supercell = np.linalg.solve(primitive, lattice)
        bounds = np.ceil(np.sum(abs(supercell), axis=1)).astype(int) + 1
        translations = []
        for offset in itertools.product(*(range(-b, b+1) for b in bounds)):
            f = np.linalg.solve(supercell, offset)
            if np.all(f >= -1e-8) and np.all(f < 1-1e-8):
                translations.append(f)
        fractional = np.concatenate([(fractional + f + data.metadata['translation_supercell']) % 1 for f in translations])
        names *= len(translations)
    positions = fractional @ lattice.T
    # Boundary samples must include the Bloch phase before choosing a real field.
    values = boundary_values(psi, k)
    values = {'real': lambda: values.real, 'imag': lambda: values.imag,
              'abs': lambda: abs(values), 'density': lambda: abs(values)**2}[args.component]()
    angstrom = 0.529177210903
    with args.output.open('w') as out:
        out.write('CRYSTAL\nPRIMVEC\n')
        np.savetxt(out, lattice.T * angstrom, fmt='%.12g')
        out.write(f'PRIMCOORD\n{len(names)} 1\n')
        for name, pos in zip(names, positions * angstrom):
            out.write(name + ' ' + ' '.join(f'{x:.12g}' for x in pos) + '\n')
        out.write('BEGIN_BLOCK_DATAGRID_3D\n AE_orbital\n BEGIN_DATAGRID_3D_' + args.component + '\n')
        out.write(' '.join(map(str, values.shape)) + '\n0 0 0\n')
        np.savetxt(out, lattice.T * angstrom, fmt='%.12g')
        np.savetxt(out, values.ravel(order='F'), fmt='%.12e')
        out.write(' END_DATAGRID_3D\nEND_BLOCK_DATAGRID_3D\n')


if __name__ == '__main__':
    main()
