/* Native PAW integration. GNU GPL v3 or later; see SpeciesInfo.h. */
#include <electronic/SpeciesInfo.h>
#include <electronic/PAW.h>
#include <electronic/Everything.h>
#include <electronic/ColumnBundle.h>
#include <electronic/SpeciesInfo_internal.h>
#include <core/SphericalHarmonics.h>
#include <stdexcept>

static void symmetrizePAWMatrices(const Everything& e, const SpeciesInfo& sp,
    std::vector<matrix>& matrices)
{
	const PAW& paw = *sp.paw;
	size_t isp=0;
	while(e.iInfo.species[isp].get()!=&sp) ++isp;
	const auto& map=e.symm.getAtomMap()[isp];
	const size_t nsym=e.symm.getMatrices().size();
	if(nsym==1) return;
	std::vector<matrix> result(sp.atpos.size(),zeroes(paw.channels.size(),paw.channels.size()));
	for(size_t s=0;s<nsym;s++)
	{
		matrix rotation=zeroes(paw.channels.size(),paw.channels.size());
		int offset=0;
		for(int l=0;l<=paw.lMax;l++)
			for(const auto& state:paw.states) if(state.l==l)
			{
				const int count=2*l+1;
				rotation.set(offset,offset+count,offset,offset+count,e.symm.getSphericalMatrices(l,false)[s]);
				offset+=count;
			}
		for(size_t a=0;a<sp.atpos.size();a++)
			result[map[a][s]]+=(1./nsym)*rotation*matrices[a]*dagger(rotation);
	}
	matrices=std::move(result);
}

// Reconstruction is called only for k points owned by this MPI rank. None of
// its radial transforms may invoke MPI collectives: ranks may own different
// numbers of k points, or no k points at all.
struct PAWReconstruction
{
	double dG;
	int nGrid;
	std::vector<RadialFunctionG> functions;
	PAWReconstruction(const PAW &paw, double spacing, int count)
	    : dG(spacing), nGrid(count), functions(paw.states.size())
	{
		RadialFunctionR radial = paw.grid;
		for (size_t s = 0; s < paw.states.size(); s++)
		{
			const auto &st = paw.states[s];
			for (size_t r = 0; r < radial.f.size(); r++)
				radial.f[r] = radial.r[r] <= paw.radius + 1e-8 ? st.ae[r] - st.ps[r] : 0.;
			std::vector<double> samples(nGrid);
			threadLaunch(
			    +[](size_t first, size_t last, const RadialFunctionR *f, int l, double dg, double *values)
			    {
				    for (size_t i = first; i < last; i++)
					    values[i] = f->transform(l, i * dg);
			    },
			    nGrid, &radial, st.l, dG, samples.data());
			functions[s].init(st.l, samples, dG);
		}
	}
	~PAWReconstruction()
	{
		for (auto &f : functions)
			f.free();
	}
};

void SpeciesInfo::readPAW(istream &input)
{
	try
	{
		paw = std::make_shared<PAW>(input);
	}
	catch (const std::exception &ex)
	{
		die("%s\n", ex.what());
	}
	if (!e->exCorr.supportsPAW() || !e->exCorrDiff.empty())
		die("PAW requires internal PBE or a supported CIDER functional without alternate functionals.\n");
	if (e->eInfo.spinType != SpinNone)
		die("PAW currently requires unpolarized scalar wavefunctions.\n");
	if (e->latticeMinParams.nIterations || e->vibrations || e->iInfo.computeStress ||
	    e->pertInfo.solverParams.nIterations ||
	    e->pertInfo.phononGrid.isNonzero())
		die("PAW does not yet support stress, lattice optimization, vibrations, or response.\n");
	if (!plusU.empty() || e->eVars.fluidParams.fluidType != FluidNone || e->berryPhase)
		die("PAW does not yet support DFT+U, solvation, or Berry-phase electric fields.\n");
	for (const auto &item : e->dump)
		if (item.second == DumpStress)
			die("PAW stress output is not implemented.\n");

	Z = paw->valence;
	atomicNumber = paw->atomicNumber;
	coreRadius = paw->radius;
	Citations::add("Projector augmented wave", "P. E. Blochl, Phys. Rev. B 50, 17953 (1994)");
	if (paw->sourceXML.find("name=\"gpaw-") != std::string::npos)
		Citations::add("GPAW PAW datasets", "J. Enkovaara et al., J. Phys.: Condens. Matter 22, 253202 (2010)");
	else if (paw->sourceXML.find("atompaw") != std::string::npos)
		Citations::add("JTH PAW datasets",
		               "F. Jollet, M. Torrent and N. Holzwarth, Comput. Phys. Commun. 185, 1246 (2014)");
	const double dg = e->gInfo.dGradial;
	const int ng = int(ceil(e->gInfo.GmaxSphere / dg)) + 5, ngloc = int(ceil(e->gInfo.GmaxGrid / dg)) + 5;
	const int nl = paw->lMax + 1;
	VnlRadial.resize(nl);
	Mnl.resize(nl);
	Qint.resize(nl);
	std::vector<std::vector<int>> indices(nl);
	std::vector<std::vector<RadialFunctionR>> psi(nl);
	RadialFunctionR radial = paw->grid;
	for (size_t i = 0; i < paw->states.size(); i++)
	{
		const auto &st = paw->states[i];
		indices[st.l].push_back(i);
		VnlRadial[st.l].emplace_back();
		radial.f = st.projector;
		radial.transform(st.l, dg, ng, VnlRadial[st.l].back());
		if (st.n && st.occupation > 0.)
		{
			radial.f = st.ps;
			psi[st.l].push_back(radial);
			atomEigs.resize(nl);
			atomEigs[st.l].push_back(st.energy);
		}
	}
	for (int l = 0; l < nl; l++)
	{
		int count = indices[l].size();
		if (!count)
			continue;
		Mnl[l] = zeroes(count, count);
		Qint[l] = zeroes(count, count);
		for (int i = 0; i < count; i++)
			for (int j = 0; j < count; j++)
			{
				const auto &a = paw->states[indices[l][i]];
				const auto &b = paw->states[indices[l][j]];
				std::vector<double> diff(radial.r.size());
				for (size_t r = 0; r < diff.size(); r++)
					if (radial.r[r] <= coreRadius + 1e-8)
						diff[r] = a.ae[r] * b.ae[r] - a.ps[r] * b.ps[r];
				Mnl[l].set(i, j, paw->kinetic(indices[l][i], indices[l][j]));
				Qint[l].set(i, j, paw->moment(diff));
			}
	}
	// Smooth density augmentation carries compensation multipoles, not the sharp
	// AE-minus-PS products. The latter are retained independently for observables.
	for (size_t i = 0; i < paw->states.size(); i++)
		for (size_t j = 0; j <= i; j++)
		{
			const auto &a = paw->states[i];
			const auto &b = paw->states[j];
			std::vector<double> diff(radial.r.size());
			for (size_t r = 0; r < diff.size(); r++)
				if (radial.r[r] <= coreRadius + 1e-8)
					diff[r] = a.ae[r] * b.ae[r] - a.ps[r] * b.ps[r];
			for (int l = abs(a.l - b.l); l <= a.l + b.l; l += 2)
			{
				double q = paw->moment(diff, l);
				radial.f = paw->shape[l];
				for (double &x : radial.f)
					x *= q;
				QijIndex key = {a.l, a.p, b.l, b.p, l};
				if(a.l < b.l || (a.l == b.l && a.p < b.p)) key = {b.l, b.p, a.l, a.p, l};
				radial.transform(l, dg, ngloc, Qradial[key]);
			}
		}
	// Smooth ionic potential has tail -Z/r, handled by the existing Coulomb code.
	radial = paw->grid;
	radial.f = paw->ionicPotential;
	for (size_t r = 0; r < radial.r.size(); r++)
		if (radial.r[r])
			radial.f[r] += Z / radial.r[r];
	radial.transform(0, dg, ngloc, VlocRadial);
	radial = paw->grid;
	radial.f = paw->corePS;
	if(e->exCorr.usesCider())
	{
		// Use the supplied PAW core fields directly. setCore estimates tau from
		// nCore before we can replace it; that norm-conserving approximation can
		// fail for valid PAW core profiles (for example the GPAW Ag setup).
		radial.transform(0, dg, ngloc, nCoreRadial);
		bool hasCore = std::any_of(paw->corePS.begin(), paw->corePS.end(), [](double x) { return x!=0.; });
		if(hasCore && (paw->coreTauPS.empty() || paw->coreTauAE.empty()))
			die("CIDER PAW requires the dataset's AE and pseudo core kinetic-energy densities.\n");
		if(!paw->coreTauPS.empty())
		{
			radial = paw->grid;
			radial.f = paw->coreTauPS;
			radial.transform(0, dg, ngloc, tauCoreRadial);
		}
	}
	// Core-free datasets (notably H) have an identically zero radial core.
	// setCore's tail truncation requires a nonzero integrated density.
	else if(std::any_of(radial.f.begin(),radial.f.end(),[](double value) { return value!=0.; }))
		setCore(radial);
	setPsi(psi);
	paw->rho.assign(atpos.size(), zeroes(paw->channels.size(), paw->channels.size()));
	for (matrix &rho : paw->rho)
		for (size_t i = 0; i < paw->channels.size(); i++)
		{
			const auto &st = paw->states[paw->channels[i].state];
			rho.set(i, i, st.occupation / (2 * st.l + 1));
		}
	paw->potential = paw->rho;
	paw->ciderPotential.assign(atpos.size(), zeroes(paw->channels.size(), paw->channels.size()));
	paw->ciderForces.resize(atpos.size());
	logPrintf("  PAW: frozen-core all-electron valence reconstruction and ionic forces enabled; XC from selected functional.\n");
}

void SpeciesInfo::pawAccumulateDensity(const QuantumNumber &q, const diagMatrix &f, const matrix &projections)
{
	if (!paw)
		return;
	int n = paw->channels.size();
	for (size_t a = 0; a < atpos.size(); a++)
	{
		matrix p = projections(a * n, (a + 1) * n, 0, projections.nCols());
		paw->rho[a] += q.weight * paw->phaseMatrix(p * f * dagger(p), true);
	}
}

double SpeciesInfo::pawEnergyAndPotential(const ExCorr &xc)
{
	if (!paw)
		return 0.;
	double energy = 0.;
	// The one-center functional is evaluated in each atom's own coordinates.
	// Its kinetic, electrostatic, zero-potential and AE-minus-PS XC corrections
	// depend on positions only through rho = P f P^dagger. The derivative stored
	// here is propagated through moving projectors by
	// augmentDensitySphericalGrad -> accumNonlocalForces, together with the
	// generalized-overlap derivative. Translating compensation densities,
	// smooth core/ionic potentials and ion-ion terms uses the usual grid/local
	// and pair force paths; adding another on-site force would double count it.
	for (size_t a = 0; a < atpos.size(); a++)
	{
		energy += paw->energyAndPotential(paw->rho[a], xc, paw->potential[a]);
		if(xc.usesCider()) paw->potential[a] += paw->ciderPotential[a];
	}
	// rho is a symmetry projection of the representative-k orbital matrices.
	// Apply its self-adjoint projection to the complete one-center gradient.
	if(xc.usesCider()) symmetrizePAWMatrices(*e,*this,paw->potential);
	return energy;
}

ColumnBundle SpeciesInfo::pawReconstruct(const ColumnBundle &c, const Basis &target) const
{
	ColumnBundle result(c.nCols(), target.nbasis, &target, c.qnum, isGpuEnabled());
	result.zero();
	if (!paw)
		return result;
	const int n = paw->channels.size();
	matrix proj = (*getV(c)) ^ c;
	const double dg = e->gInfo.dGradial;
	int ng = int(ceil(target.gInfo->GmaxSphere / dg)) + 5;
	if (!paw->reconstruction || paw->reconstruction->dG != dg || paw->reconstruction->nGrid < ng)
		paw->reconstruction = std::make_shared<PAWReconstruction>(*paw, dg, ng);
	ColumnBundle delta(n * atpos.size(), target.nbasis, &target, c.qnum, isGpuEnabled());
	int channel = 0;
	for (const auto &ch : paw->channels)
	{
		const RadialFunctionG &radialG = paw->reconstruction->functions[ch.state];
		// Fourier (-i)^l and physical-projection i^l cancel in JDFTx conventions.
		callPref(Vnl)(target.nbasis, n * target.nbasis, atpos.size(), ch.l, ch.m, c.qnum->k,
		              target.iGarr.dataPref(), e->gInfo.G, atposManaged.dataPref(), radialG,
		              delta.dataPref() + channel * target.nbasis);
		channel++;
	}
	result = (1. / e->gInfo.detR) * delta * proj;
	return result;
}

matrix SpeciesInfo::pawMomentum(const ColumnBundle &c, int dir) const
{
	matrix result = zeroes(c.nCols(), c.nCols());
	if (!paw)
		return result;
	matrix proj = (*getV(c)) ^ c;
	matrix correction = paw->phaseMatrix(paw->momentumCorrection()[dir]);
	return dagger(proj) * (tiledBlockMatrix(correction, atpos.size()) * proj);
}

void SpeciesInfo::pawSymmetrizeDensity()
{
	if (!paw)
		return;
	for (matrix &r : paw->rho)
	{
		mpiWorld->allReduceData(r, MPIUtil::ReduceSum);
		for (size_t i = 0; i < r.nData(); i++)
			r.data()[i] = r.data()[i].real();
	}
	symmetrizePAWMatrices(*e,*this,paw->rho);
}

matrix SpeciesInfo::pawOverlap(const vector3<> &dk) const
{
	matrix result = zeroes(paw->channels.size(), paw->channels.size());
	vector3<> cart = dk * e->gInfo.G;
	double length = cart.length();
	vector3<> direction = length ? cart * (1. / length) : vector3<>();
	RadialFunctionR radial = paw->grid;
	for (const auto &pair : paw->pairs)
	{
		int l = int(sqrt(double(pair.lm))), m = pair.lm - l * (l + 1);
		for (size_t r = 0; r < radial.f.size(); r++)
			radial.f[r] = pair.ae[r] - pair.ps[r] + pair.hat[r];
		complex x = pair.gaunt * cis(-0.5 * M_PI * l) * Ylm(l, m, direction) * radial.transform(l, length);
		result.data()[result.index(pair.i, pair.j)] += x;
		if (pair.i != pair.j)
			result.data()[result.index(pair.j, pair.i)] += x;
	}
	return paw->phaseMatrix(result);
}
