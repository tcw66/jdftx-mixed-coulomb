# CiderPress functionals in JDFTx

The CiderPress interface is enabled in the default build and supports native
PAW/PASDW reconstruction of
`CIDER26XCSURFSCI`, the packaged full exchange-correlation model for solids,
surfaces, adsorption, and molecules. See the
[CiderPress model guide](https://cider-dft.github.io/CiderPress/usage/production_models.html)
and the [solids/surfaces study](https://arxiv.org/abs/2608.21525).
The full-XC model is checked against SHA-256
`e141a998359da9a64f3c5d06b4804e06762ab2e53dc6409979ff3eb0eacd793e`.

## Use the local build

```bash
cd examples/cider
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ../../build/jdftx -i silicon-paw.in -o silicon-paw.out
```

Use `jdftx_gpu` for CUDA or `mpirun -n N` for MPI. CIDER itself runs on the CPU
in a persistent process owned by JDFTx's head rank. The standard `build/`
executables include both CIDER models; the earlier `build-cider/` directory
is retained for its validation records.

For the full-XC model, select:

```text
ion-species CIDER/$ID_PBE.xml
elec-ex-corr CIDER26XCSURFSCI
```

The bundled `CIDER` library contains unmodified GPAW PBE PAW XML from
`gpaw-data 1.0.1`: 101 datasets covering 83 elements, including alternative
valence configurations. CMake prepares it automatically and installs it beside
SG15 and GBRV. It uses the GPAW datasets supported by CiderPress; these are PBE
atomic datasets, not potentials generated with a CIDER model. The collection's
`README`, `LICENSE`, and `manifest.json` record provenance and XML hashes.
For example, `Ag_PBE.xml` includes 17 valence electrons;
`CIDER/Ag_PBE_11.xml` selects the 11-electron alternative explicitly.
The optional JTH set remains available as `PAW/$ID_PBE.xml`.
All 101 files pass native parsing; this does not establish benchmark agreement
or convergence for every element. The frozen core includes AE and pseudo
kinetic-energy densities required by the CIDER backend.
The example uses modest settings; converge cutoffs, FFT grids, k-meshes, slabs,
and vacuum for production energies.

The model already contains its full XC baseline. No extra PBE or exact
exchange is added. The old `silicon.in` is a norm-conserving example; that
approximation does not reproduce PAW reconstruction.

## DTR exchange and PBE mixing

The same interface supports the packaged `CIDER23X_NL_MGGA_DTR` model:

```text
elec-ex-corr CIDER23X_NL_MGGA_DTR 0.25
```

The optional fraction defaults to 0.25 and must be finite and in [0,1].
The complete composition is `(1-xmix) E_x(PBE) + xmix E_x(DTR) + E_c(PBE)`.
CiderPress evaluates all three terms together, including their smooth-grid and
atomic PAW derivatives. JDFTx adds no further PBE or Hartree-Fock exchange.
`exchange-parameters` does not set this learned-exchange fraction.

For the silicon-gap-calibrated composition from the
[DTR study](https://arxiv.org/abs/2303.00682), use:

```text
elec-ex-corr CIDER23X_NL_MGGA_DTR 0.30
```

The packaged DTR YAML is checked against SHA-256
`93312ddde97a8b8e88a9f875df221a44f65a1a1b7c955a55d9214bd449e363ea`.
PAW symmetry reduction, MPI, CUDA orbital operations, and fixed-cell ionic
forces use the same machinery as the full-XC model. The PAW restrictions below
apply to both models. DTR can be evaluated for slabs, but the full-XC surface
model has more direct adsorption and surface-energy benchmarks. Keep the
fraction identical across bulk, slab, and molecular references when comparing
energies. The 30% silicon gap is a calibrated property; it does not establish
surface-energy or work-function accuracy.

`silicon-dtr-paw.in` supplies a 25% PAW example. Changing the fraction changes
the functional; select it explicitly in calculations intended for comparison.

## PAW implementation

JDFTx sends the original PAW XML, fractional atom positions, and physical
on-site density matrices to CiderPress. The adapter calls the upstream
`CiderPASDW_MPRoutines` and `FastPASDWCiderKernel`, including overlap fitting,
all-electron and pseudo density/gradient/kinetic-energy-density reconstruction,
nonlocal feature augmentation, and the atomic XC energy and its adjoints.
It preserves the production defaults (`pasdw_ovlp_fit=True`,
`interpolate_dn1=False`, `cut_xcgrid=False`). Channel ordering and packed-matrix
conventions are explicitly mapped between the codes.

The smooth XC density excludes electronic compensation charges and includes
the dataset's pseudo frozen core. Electrostatics retains compensation charges.
Smooth core tau comes from the dataset. CiderPress supplies the complete atomic XC
correction for the selected composition, replacing the native PBE one-center XC correction; native kinetic,
electrostatic, and zero-potential contributions remain. JDFTx propagates atomic
XC matrix derivatives through its projectors, cancels the smooth XC coupling
to compensation charges, and includes explicit PASDW position derivatives.
The smooth-density gradient and its adjoint use GPAW's production two-neighbor
finite-difference stencil. The kinetic-density orbital operator remains native.

JDFTx reports absolute frozen-core PAW energies. GPAW subtracts dataset reference
atomic energies. To compare total energies, use
`E_JDFTx - sum(E_reference_atom)` versus GPAW's energy, in the same units.
The adapter restores GPAW's subtracted atomic XC reference exactly once.

## Build and runtime

```bash
cmake --preset unified -S jdftx
cmake --build build --target jdftx jdftx_gpu checkCider checkPAW checkPAWForces -j8
ctest --test-dir build -R '^cider' --output-on-failure
```

For CUDA, also configure `EnableCUDA=ON` and the appropriate compiler and GPU
architecture, and build `jdftx_gpu`, `checkPAW_gpu`, and `checkPAWForces_gpu`.
The local build uses CUDA 12.6 and architecture 89. CIDER is enabled by
default; configure with `-DEnableCider=OFF` to omit it. The default evaluator
is the checkout's `.venv-cider/bin/python` when present, otherwise CMake's
detected Python. `-DCiderPython=/path/to/python` overrides that choice.

The tested runtime is Python 3.12, CiderPress 0.5.0, **MPI-enabled GPAW 25.7.0**,
NumPy 2.4.6, and SciPy 1.17.1. **Build CiderPress with `BUILD_WITH_MPI=ON` for
PAW.** Its serial and MPI paths differ in overlap fitting and finite-grid FFT
behavior; PAW rejects the serial backend. CiderPress 0.5's MPI communicator
bridge is incompatible with GPAW 26's changed C API; this combination is
rejected before entering C code. GPAW must be built with LibXC support.

For an isolated runtime, install CiderPress into a virtual environment with:

```bash
python -m venv --system-site-packages .venv-cider
.venv-cider/bin/python -m pip install interpolation pyscf 'cmake<3.31'
.venv-cider/bin/python -m pip install --upgrade scikit-learn pandas h5py
CMAKE_CONFIGURE_ARGS='-DBUILD_WITH_MPI=ON -DBUILD_FFTW=OFF' \
  .venv-cider/bin/python -m pip install --no-build-isolation /home/tyler/apps/CiderPress
```

Build GPAW 25.7.0 in that environment with MPI and LibXC enabled, using its
normal `GPAW_CONFIG` site configuration. The tested local configuration is
`build-cider/gpaw25-mpi-siteconfig.py`; it uses the same MPI as JDFTx and
CiderPress and LibXC from `CiderPress/ciderpress/lib/deps`. It does not alter the
base Python installation. GPAW supplies numerical routines and dataset parsing;
the worker does not run GPAW's SCF solver.

The worker removes inherited MPI launcher variables and creates its own
single-rank communicator. It loads system FFTW before other numerical
extensions to avoid conflicting FFT symbols. `JDFTX_CIDER_PYTHON` and
`JDFTX_CIDER_WORKER` override runtime locations. Installation includes both
Python files in `share/jdftx`. Python errors terminate the calculation with a
traceback. Head-rank memory, dataset transport, and CPU convolution limit
scaling; this is an experimental interface.

## Validation and limits

`ciderPAWReference` compares a frozen nonorthogonal cell directly with upstream
`CiderMGGAPASDW.calc_cider`: XC energy, density/tau potentials, atomic matrix
potentials, and explicit forces agree within the test tolerances (energy error
was zero in the local run). `ciderPAWSurfaceReference` repeats this comparison
for a slab-shaped cell with vacuum density. It is a frozen-input XC check,
not a surface-energy or adsorption benchmark.

`ciderPAWHamiltonian` and `ciderPAWForces` differentiate JDFTx's complete PAW
energy, including augmentation, overlap, and projector terms. Both are repeated
on two MPI ranks and on CUDA. The local orbital derivative error was below
2e-7 Ha and the force error below 1e-5 Ha/bohr using density cutoff 100 Ha.
Coarser FFT grids can increase force errors in the upstream PASDW discretization;
converge the density grid independently of the orbital cutoff.

PAW supports automatic spatial symmetry and time-reversal k-point reduction.
The complete XC density and kinetic density, their returned potentials, and
the on-site PAW potentials use matching symmetry projections. Automatic symmetry
retains only operations whose fractional translations map FFT grid nodes to
FFT grid nodes; a displaced geometry may therefore use fewer operations.
Explicit manual operations with incompatible translations are rejected; increase
or specify `fftbox` to make those translations commensurate. Use `symmetries none`
to compare against the full k-point mesh. The norm-conserving CIDER path still
disables symmetry and time-reversal reduction for its Fourier-gradient and
stress discretization.

`ciderPAWSymmetryHamiltonian` checks the orbital derivative with 48 operations
and a reduced k-mesh. `ciderPAWSymmetry` compares full and reduced SCF energies,
densities, and kinetic densities; it also compares forces for a displaced
geometry and differentiates its converged energy. It uses the standard GPAW
Si dataset and skips if that dataset is unavailable.

`ciderPAWSiliconReference` runs separate self-consistent GPAW and JDFTx silicon
calculations using the same standard GPAW Si dataset, lattice, 12 Ha orbital
cutoff, 2x2x2 k-mesh, and 32x32x32 density grid. It aligns atomic references and
requires agreement within 1 meV/atom. The local difference was approximately
0.25 meV/atom. Inputs, both solver logs, and `comparison.json` are retained in
`build-cider/test/cider-paw-silicon-reference`. The test skips if standard GPAW
Si setup data is unavailable. `ciderPAWGPAWDataset` also checks its radial
identities, Gaussian compensation normalization, and complete native orbital
derivatives. The existing norm-conserving grid, spin, stress,
and SCF-force tests are retained.

The DTR tests independently construct upstream PAW functionals at 25% and
30% mixing and compare frozen bulk-like and vacuum/slab grids. Energy,
density/tau potentials, atomic matrices, and explicit forces use the same tight
matching tolerances as the full-XC model. `ciderDTRComposition` checks the pure
PBE limit and the linear mixing of energy and every grid adjoint for one and
two spin channels. Native DTR Hamiltonian and force derivatives are tested on
CPU, two MPI ranks, and CUDA. Separate self-consistent GPAW/CiderPress silicon
comparisons test both fractions with the standard GPAW dataset. Local energy
differences were below 0.07 meV/atom and sampled-gap differences below 0.5 meV
for both DTR fractions in the matched 12 Ha, 2x2x2 reference tests.

A synthetic arbitrary atomic-matrix finite difference exposes an upstream DTR
PASDW residual: approximately 2.3e-5 Ha at 25% and 2.8e-5 Ha at 30% per unit of the frozen
test perturbation. Increasing the FFT grid or tightening Gaussian interpolation
does not remove it. The DTR frozen tests therefore assert exact upstream-output
parity; complete native Hamiltonian and ionic derivatives have their own
finite-difference tests. The production defaults and the existing full-XC
atomic-matrix derivative tolerance are retained.

These checks establish reconstruction agreement and finite-cutoff silicon
agreement. They do **not** certify identical published cohesive, surface, or
adsorption energies. That requires the publication's exact datasets, structures,
convergence settings, and reference calculations; radial/reciprocal quadrature
and SCF solvers still differ between codes.

Native PAW currently requires unpolarized scalar wavefunctions, PBE datasets,
and all-PAW species. PAW stress, lattice optimization, vibrations, DFPT,
noncollinear/spin-polarized PAW, solvation, Berry fields, and DFT+U remain
unsupported. Ultrasoft augmentation and mixed PAW/norm-conserving species are
rejected. Norm-conserving CIDER supports collinear spin and cell stress.
