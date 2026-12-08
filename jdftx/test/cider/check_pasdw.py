#!/usr/bin/env python3
"""Matched frozen-input CiderPress PAW reference and independent adjoint checks."""
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from cider_worker import Evaluator

worker = Evaluator(*sys.argv[4:6])  # also establishes the classic-GPAW compatibility alias
from cider_paw_backend import AtomicMatrices
from ciderpress.gpaw.calculator import get_cider_functional
from ciderpress.gpaw.cider_fft import CIDERPW_GRAD_MODE_FORCE
from gpaw.grid_descriptor import GridDescriptor
from gpaw.mpi import world
from gpaw.setup_data import SetupData
from gpaw.utilities import pack_density, unpack_hermitian
from gpaw.xc.libvdwxc import nulltimer

xml = Path(sys.argv[2]).read_bytes()
tree = ET.fromstring(xml)
states = list(tree.find('valence_states'))
channels = [(j, m) for j, state in enumerate(states)
            for m in range(-int(state.get('l')), int(state.get('l')) + 1)]
# Deliberately change channel order to test the transport mapping.
channels = channels[::-1]
ni = len(channels)
rng = np.random.default_rng(794)
random = rng.normal(size=(ni, ni))
density = .05 * np.eye(ni) + .0005 * random @ random.T
atom = dict(xml=xml, position=np.array([.317, .439, .527]), channels=channels, density=density)
slab = len(sys.argv) > 3 and sys.argv[3] == 'slab'
shape = (20, 22, 48) if slab else (20, 22, 24)
cell = np.array([[10., .3, .2], [.1, 11., -.2], [.3, .2, 12.]])
if slab:
    cell[2,2] = 24.
coords = np.meshgrid(*(2*np.pi*np.arange(size)/size for size in shape), indexing='ij')
profile = .1*np.sin(coords[0])+.07*np.cos(coords[1])+.05*np.sin(coords[2])
n = (.025 * (1 + profile))[None]
if slab:
    n *= np.exp(-((coords[2]-np.pi)/.6)**2)[None]
    n += 1e-7
from gpaw.xc.gga import get_gradient_ops, calculate_sigma
gd = GridDescriptor(shape, cell, pbc_c=True, comm=world)
gradients = get_gradient_ops(gd, 2, np)
sigma, grad = calculate_sigma(gd, gradients, n)
tau = (.02*(1 + .2*profile))[None]
if slab:
    tau *= np.exp(-((coords[2]-np.pi)/.6)**2)[None]
result = worker.evaluate(n, sigma, tau, cell, atoms=[atom])
energy0 = result[0].mean()*np.linalg.det(cell) + worker.atomic_energy
potential0 = worker.atomic_potentials[0].copy()
force0 = worker.atomic_forces[0].copy()

# Reference: the upstream PAW functional's complete calc_cider routine, with
# identical unmodified dataset, packed density matrix, grid, and inputs.
data = SetupData(tree.find('atom').get('symbol'), 'PBE', readxml=False)
data.read_xml(source=xml)
from gpaw.xc import XC
setup = data.build(XC('PBE'), max(2, 2*max(data.l_j)), None)
offsets = np.cumsum([0]+[2*l+1 for l in data.l_j])
order = np.array([offsets[j]+m+data.l_j[j] for j,m in channels])
mapped = np.zeros_like(density); mapped[np.ix_(order,order)] = density
D = AtomicMatrices({0: pack_density(mapped)[None]})
partition = SimpleNamespace(rank_a=np.array([0]), comm=world)
D.partition = partition
dist = SimpleNamespace(to_work=lambda value:value)
# Construct the reference independently, including its exchange/PBE mixing.
full_xc = worker.model_name == 'CIDER26XCSURFSCI'
reference = get_cider_functional(worker.model_name, xmix=worker.xmix,
                                xkernel=None if full_xc else 'GGA_X_PBE',
                                ckernel=None if full_xc else 'GGA_C_PBE')
reference.nspin = 1
reference.world = world
reference.aux_gd = GridDescriptor(shape, cell, pbc_c=True, comm=world)
reference.timer = nulltimer
reference.dens = SimpleNamespace(D_asp=D, nt_sg=n, setups=[setup])
reference._hamiltonian = SimpleNamespace(setups=[setup], atomdist=dist)
reference.spos_ac = np.array([atom['position']])
rho = np.concatenate((n[:,None],grad,tau[:,None]),axis=1)
dedrho = np.zeros_like(rho)
eref = np.zeros(shape)
forces = reference.calc_cider(eref,rho,dedrho,grad_mode=CIDERPW_GRAD_MODE_FORCE)
eref_total = eref.mean()*np.linalg.det(cell) + reference.E_a_tmp[0] + setup.xc_correction.e_xc0
href = unpack_hermitian(reference.dH_asp_tmp[0][0])[np.ix_(order,order)]
np.testing.assert_allclose(result[0],eref,rtol=0,atol=2e-12)
np.testing.assert_allclose(energy0,eref_total,rtol=0,atol=2e-10)
from ciderpress.gpaw.cider_fft import add_gradient_correction as add_rho_gradient_correction
add_rho_gradient_correction(gradients, dedrho, dedrho[:,0])
np.testing.assert_allclose(result[1],dedrho[:,0],rtol=0,atol=2e-10)
np.testing.assert_array_equal(result[2], 0)
np.testing.assert_allclose(result[3],dedrho[:,4],rtol=0,atol=2e-10)
np.testing.assert_allclose(potential0,href,rtol=0,atol=2e-10)
np.testing.assert_allclose(force0,forces[0],rtol=0,atol=2e-10)
print(f'Matched CiderPress PAW reference: energy error {abs(energy0-eref_total):.3e} Ha',flush=True)

# Frozen parity and the optional synthetic derivative are separate checks.
# Native orbital and ionic derivatives also run through checkPAW/checkPAWForces.
if slab or (len(sys.argv) > 3 and sys.argv[3] == 'frozen'):
    sys.exit(0)

def energy():
    r=worker.evaluate(n,sigma,tau,cell,atoms=[atom])
    return r[0].mean()*np.linalg.det(cell)+worker.atomic_energy

h=2e-5
direction=rng.normal(size=(ni,ni));direction=.5*(direction+direction.T)*.01
atom['density']=density+h*direction;plus=energy()
atom['density']=density-h*direction;minus=energy()
atom['density']=density
fd=(plus-minus)/(2*h);analytic=np.sum(potential0*direction)
print(f'PAW atomic-matrix derivative: FD {fd:.12g}, analytic {analytic:.12g}',flush=True)
np.testing.assert_allclose(fd,analytic,rtol=2e-5,atol=3e-6)
# Ionic finite differences of the complete native PAW functional are checked
# by ciderPAWForces, on a denser FFT grid. The coarse reconstruction grid above
# intentionally exercises exact agreement with the upstream production path.
