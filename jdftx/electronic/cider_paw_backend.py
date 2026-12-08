"""PAW/PASDW adapter for the JDFTx CiderPress worker (GPL v3 or later).

Uses the CiderPress implementation, Copyright (C) 2024 The President and
Fellows of Harvard College, original author Kyle Bystrom.
"""
import hashlib
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from ciderpress.gpaw.cider_fft import _CiderBase
from ciderpress.gpaw.cider_paw import CiderPASDW_MPRoutines
from gpaw.setup_data import SetupData
from gpaw.utilities import pack_density, unpack_hermitian
from gpaw.xc import XC


class AtomicMatrices(dict):
    pass


class PASDWGrid(CiderPASDW_MPRoutines, _CiderBase):
    def __init__(self, kernel, comm):
        _CiderBase.__init__(self, kernel, world=comm)
        self.pasdw_ovlp_fit = True
        self.pasdw_store_funcs = False
        self.cut_xcgrid = False
        self.interpolate_dn1 = False
        self.atom_slices_s = None
        self.setup_cache = {}
        self.setup_key = None
        self.position_key = None

    def _initialize_atomic_kernel(self):
        # The all-electron spheres require much tighter Gaussians than the
        # smooth FFT grid. Match CiderMGGAPASDW's production default exactly.
        cutoff, count = self.encut, self.Nalpha
        while cutoff < 8000.0:
            cutoff *= self.lambd
            count += 1
        self.initialize_paw_kernel(self.cider_kernel, count, cutoff)

    def get_D_asp(self):
        return self.input_matrices

    def set_atoms(self, atoms, nspin, reinitialize=False):
        key = (nspin, *(hashlib.sha256(a['xml']).hexdigest() for a in atoms))
        if key != self.setup_key:
            if nspin != 1:
                raise NotImplementedError('JDFTx native PAW currently supports unpolarized densities only')
            self.setups = []
            self.channel_orders = []
            for atom in atoms:
                digest = hashlib.sha256(atom['xml']).hexdigest()
                if digest not in self.setup_cache:
                    tree = ET.fromstring(atom['xml'])
                    data = SetupData(tree.find('atom').get('symbol'), 'PBE', readxml=False)
                    data.read_xml(source=atom['xml'])
                    setup = data.build(XC('PBE'), max(2, 2 * max(data.l_j)), None)
                    offsets = np.cumsum([0] + [2 * l + 1 for l in data.l_j])
                    self.setup_cache[digest] = (setup, offsets)
                setup, offsets = self.setup_cache[digest]
                self.setups.append(setup)
                order = []
                for j, m in atom['channels']:
                    j = int(j)
                    order.append(int(offsets[j] + m + setup.l_j[j]))
                if sorted(order) != list(range(setup.ni)):
                    raise ValueError('Incomplete or inconsistent native PAW channel mapping')
                self.channel_orders.append(np.asarray(order))
            self.atom_partition = SimpleNamespace(rank_a=np.zeros(len(atoms), dtype=int), comm=self.world)
            self.input_matrices = AtomicMatrices()
            self.input_matrices.partition = self.atom_partition
            self.atomdist = SimpleNamespace(to_work=lambda x: x)
            self.dens = SimpleNamespace(nt_sg=np.zeros((nspin, 1)), setups=self.setups)
            self._initialize_atomic_kernel()
            self.setup_key = key
            self.position_key = None
        elif reinitialize:
            self._initialize_atomic_kernel()
            self.position_key = None
        positions = np.asarray([a['position'] for a in atoms])
        position_key = tuple(positions.ravel())
        if position_key != self.position_key:
            self.spos_ac = positions
            self.atom_slices_s = None
            self.position_key = position_key
        for i, (atom, order) in enumerate(zip(atoms, self.channel_orders)):
            matrix = np.zeros_like(atom['density'])
            matrix[np.ix_(order, order)] = atom['density']
            self.input_matrices[i] = pack_density(matrix)[None, :]

    def atomic_results(self):
        # GPAW subtracts a dataset reference XC constant. JDFTx's native PAW
        # energy is absolute, so restore that constant exactly once here.
        energy = sum(float(self.E_a_tmp[a]) + self.setups[a].xc_correction.e_xc0
                     for a in self.input_matrices)
        potentials = []
        for a, order in enumerate(self.channel_orders):
            matrix = unpack_hermitian(self.dH_asp_tmp[a][0])
            potentials.append(np.ascontiguousarray(matrix[np.ix_(order, order)]))
        return energy, potentials
