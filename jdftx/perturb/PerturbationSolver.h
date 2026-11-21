/*-------------------------------------------------------------------
Copyright 2022 Brandon Li

This file is part of JDFTx.

JDFTx is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

JDFTx is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with JDFTx.  If not, see <http://www.gnu.org/licenses/>.
-------------------------------------------------------------------*/

#ifndef PERTURB_PERTURBATIONSOLVER_H_
#define PERTURB_PERTURBATIONSOLVER_H_


#include <core/ScalarFieldArray.h>
#include <electronic/ColumnBundle.h>
#include <perturb/LinearSolver.h>
#include <map>

struct PerturbationGradient {
	std::vector<ColumnBundle> X; //!< First order change in unnormalized wfns
	const ElecInfo* eInfo;
	const class PerturbationInfo* pInfo;

	void init(const Everything& e);
	PerturbationGradient& operator*=(double alpha);
};

void axpy(double alpha, const PerturbationGradient& x, PerturbationGradient& y); //!< accumulate operation: Y += alpha*X
double dot(const PerturbationGradient& x, const PerturbationGradient& y); //!< inner product
double dot(const std::vector<ColumnBundle>& x, const std::vector<ColumnBundle>& y, PerturbationInfo* pInfo, ElecInfo *eInfo);
PerturbationGradient clone(const PerturbationGradient& x); //!< create a copy
void randomize(PerturbationGradient& x); //!< initialize with random numbers
ScalarField randomRealSpaceVector(ColumnBundle& ref, const  GridInfo* gInfo);

class PerturbationSolver : LinearSolvableIndefinite<PerturbationGradient>
{
public:
	PerturbationSolver(Everything& e);
	
	void hessian(PerturbationGradient& Av, const PerturbationGradient& v) override;
	void precondition(PerturbationGradient& v) override;
	void Ksqrt(PerturbationGradient& v) override;
	void solvePerturbation();
	std::vector<complex> solvePhononKBatch(const std::vector<std::shared_ptr<class AtomPerturbation>>& modes);
	void reportPhononCache() const; //!< Log per-q cache usage on the group head
	void releasePhononResponse(); //!< Release q response storage once force contractions are complete
	void setResponseSymmetries(const std::vector<SpaceGroupOp>& operations);
	void setBandCoarseSpace(std::vector<ColumnBundle>&& space);
	void clearBandCoarseSpace();
	complex forceResponse(); //!< Contract the current response with the selected displacement
	
	void calcdGradTau(); //!< Get derivative of Grad E w.r.t. external perturbations (local potential, charge density, or atomic position)
	
	void getGrad(std::vector<ColumnBundle> *grad, std::vector<ColumnBundle> Y); //!< Get gradient of E w.r.t Y, used for finite difference tests.
	
	void computeIncommensurateWfns(); //!< Compute occupied offset states in the fixed ground-state potential
	void computeMetallicGroundStates(bool updateDensity=true); //!< Converge empty source bands; optionally retain a fixed NSCF density

	
	void getdn(ScalarFieldArray& dn, const std::vector<ColumnBundle>* dC, const std::vector<ColumnBundle>* C = 0); //!< Derivative of density w.r.t. wavefunctions

	void getdnInc(const std::vector<ColumnBundle>* dC, const std::vector<ColumnBundle>* C, complexScalarFieldArray& dnpq, complexScalarFieldArray& dnmq); //!< Derivative of density w.r.t. wavefunctions, incommensurate case
	
	void getdnatom(ScalarFieldArray& dnatom); //!< Derivative of density w.r.t. atomic positions
	
	
    void updateExcorrCache(); //!< Update cache variables for calculation of LDA and GGA derivatives
	void updateHC(); //!< Update HC, OC, and density augmentation derivative. Run whever ionic positions change. 
	void updateNonlocalDerivs(); //!< Update Vnl derivatives, run when atom perturbation is applied.
	
	//! Apply Hamiltonian to arbitrary wavefunction, unlike in ElecVars::applyHamiltonian does not have to be eVars.C
	void applyH(const QuantumNumber& qnum, const diagMatrix& Fq, ColumnBundle& HCq, const ColumnBundle& Cq, const ColumnBundle* localH=nullptr);
	void applyHBatched(const std::vector<const ColumnBundle*>& input,std::vector<ColumnBundle>& output);
	
	//! Derivative of H operator w.r.t. Vscloc
	void dH_Vscloc(const QuantumNumber& qnum, ColumnBundle& HCq, const ColumnBundle& Cq, const ScalarFieldArray& dVscloc, const std::vector<matrix>* VdagCq = 0);
	
	//! Derivative of H operator w.r.t. wavefunctions
	void dHpsi(const QuantumNumber& qnum, ColumnBundle& HCq, const ColumnBundle& Cq, const ScalarFieldArray& dVscloc, const std::vector<matrix>* VdagCq = 0);
	//! Derivative of H operator w.r.t. wavefunctions for incommensurate perturbations
	void dHpsi(const QuantumNumber& qnum, ColumnBundle& HCq, const ColumnBundle& Cq, const complexScalarFieldArray& dVscloc);
	
	//! Derivative of H operator w.r.t. external perturbations (local potential, charge density, or atomic position)
	void dHtau(const QuantumNumber& qnum, ColumnBundle& HCq, const ColumnBundle& Cq, const ScalarFieldArray& dVscloc);
	//! Derivative of H operator w.r.t. incommensurate external perturbations (local potential, charge density)
	void dHtau(const QuantumNumber& qnum, ColumnBundle& HCq, const ColumnBundle& Cq, int qsign);
	
	//! Derivative of Vscloc w.r.t density
	void getdVsclocPsi(const ScalarFieldArray dn, ScalarFieldArray& dVscloc);
	//! Derivative of Vscloc w.r.t density, incommensurate
	void getdVsclocPsi(const complexScalarFieldArray dn, complexScalarFieldArray& dVscloc, vector3<>* q);
	//! Derivative of Vscloc w.r.t external perturbations
	void getdVsclocTau(ScalarFieldArray& dVscloc, ScalarFieldArray* dn = 0);
	//! Derivative of Vscloc w.r.t external perturbations, incommensurate
	void getdVsclocTau(complexScalarFieldArray& dVscloc, int qsign);
	
	//! Derivative of nXC w.r.t core density
	ScalarFieldArray getdnXC(const ScalarField dnCore) const;
	
	//! Copy of ElecVars::get_nTot for any n
	ScalarField get_nTot(const ScalarFieldArray n) const { return n.size()==1 ? clone(n[0]) : n[0]+n[1]; }
	complexScalarField get_nTot(const complexScalarFieldArray n) const { return n.size()==1 ? clone(n[0]) : n[0]+n[1]; }

private:
	struct FrozenOrbitals { ManagedArray<complex> values; ManagedArray<double> fillings; };
	std::map<const ColumnBundle*,FrozenOrbitals> frozenOrbitals;
	bool frozenOrbitalsReady=false, bandDiagonalChecked=false, bandDiagonalReady=false;
	void prepareFrozenOrbitals();
	bool timeReversalChecked=false;
	void prepareTimeReversal();
	int responseSigns() const;
	bool screeningEnabled=true;
	PerturbationGradient* bareHessianCapture=nullptr;
	void solveNestedResponse();
	PerturbationGradient screeningSource(const complexScalarFieldArray& potential);
	bool solveIndependentBands(const PerturbationGradient& rhs,const SolverParams& parameters);
	ColumnBundle bareBandOperator(const ColumnBundle& X,int k,const std::vector<int>& bands);
	ColumnBundle bareBandPrecondition(const ColumnBundle& X,int k,int sign,const std::vector<int>* bands=nullptr);
	// Fixed-q recycling supplies guesses and an outer preconditioner. The
	// original coupled residual and source-based inner budgets remain decisive.
	std::vector<ColumnBundle> bandCoarseSpace;
	std::vector<matrix> bandCoarseInverse;
	struct DielectricRecycle { complexScalarFieldArray source,response; };
	std::vector<DielectricRecycle> dielectricRecycle[2]; //!< Separate charge / magnetic maps, sharing one byte budget
	vector3<> recycleQ;
	std::vector<size_t> recycleGenerations;
	bool recycleReady=false;
	size_t dielectricRecycleLimit=0;
	void prepareResponseRecycling();
	bool predictScreeningPotential(complexScalarFieldArray& potential);
	void preconditionScreeningError(complexScalarFieldArray& error);
	void recordScreeningResponse();
	std::vector<SpaceGroupOp> responseSymmetries, kSymmetries;
	std::vector<double> kCharacters, responseWeights;
	std::vector<int> kRepresentatives, kOperations;
	std::vector<std::vector<int>> densitySymmetryMaps;
	bool kReductionActive=false;
	bool physicalResponse=false; //!< Full-mesh dC stores the physical metallic response after expansion
	void prepareKReduction();
	void expandKResponse();
	void symmetrizeResponseDensity(complexScalarFieldArray& density) const;
	double responseWeight(int k) const;
	bool activeResponse(int k) const { return pInfoInKBatch(k) && responseWeight(k)>0.; }
	bool pInfoInKBatch(int k) const;
	bool streamedUnprojected=false; //!< Apply Gamma charge projection after summing all streamed k batches
	// The phonon driver creates one solver per q and keeps the ground state
	// fixed across its displacement solves. Other callers always refresh data.
	bool groundCachesReady=false;
	const class AtomPerturbation* barePotentialAtom=nullptr;
	vector3<> barePotentialQ;
	complexScalarFieldArray barePotentialPlus, barePotentialMinus;
	bool barePotentialReady=false;
	std::map<const class AtomPerturbation*, PerturbationGradient> sourceCache;
	const PerturbationGradient* cachedSource=nullptr;
	const PerturbationGradient& sourceGradient() const;
	size_t sourceCacheBytes=0;
	int sourceCacheHits=0,sourceBuilds=0,barePotentialBuilds=0;
	void cacheSource();
	bool usePhononCache() const;
	// Smearing DFPT: explicit density-matrix response within the stored bands,
	// coupled to Sternheimer response in their orthogonal complement.
	bool metallic() const;
	void setupMetallicResponse();
	void metallicProject(std::vector<ColumnBundle>& X) const;
	ColumnBundle metallicMap(const ColumnBundle& X, int k, int sign) const;
	void metallicHessian(PerturbationGradient& Av, const PerturbationGradient& v);
	void metallicSource();
	std::vector<matrix> metallicWeights;
	std::vector<diagMatrix> metallicEnergies, metallicSqrtF;
	// Only band-space data survive streamed batches. A reconstructed frozen
	// IBZ offset has a deterministic gauge, so its validated normalization and
	// eigenrotation can be reapplied without another PW Gram/Hamiltonian build.
	struct FrozenOffset {
		matrix rotation,weights;
		diagMatrix energies;
		double residual=INFINITY;
	};
	std::vector<FrozenOffset> frozenOffsets;
	vector3<> frozenOffsetsQ;
	double metallicMu=0., metallicDOS=0.;
	bool metallicReady=false;

	Everything& e;
	class ElecVars& eVars;
	ElecInfo& eInfo;
	IonInfo& iInfo;
	PerturbationInfo& pInfo;
};

complexScalarFieldTilde ionicDerivative(const complexScalarFieldTilde& V, const vector3<>& q, const vector3<>& dir);

void init(std::vector<ColumnBundle>& Y, int nbundles, int ncols, const Basis* basis, const ElecInfo* eInfo);

#endif /* PERTURB_PERTURBATIONSOLVER_H_ */
