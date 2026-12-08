/*-------------------------------------------------------------------
Copyright 2014 Ravishankar Sundararaman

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

#include <wannier/WannierMinimizer.h>
#include <core/WignerSeitz.h>
#include <core/ScalarFieldIO.h>
#include <core/Blip.h>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sys/stat.h>

namespace {
// This is a cache identity, not a security hash. Read the source files once
// on the head so a new SCF gauge invalidates U and M0 even at the same mesh.
void fingerprintFile(uint64_t& hash,const string& filename)
{
	std::ifstream file(filename.c_str(),std::ios::binary);
	if(!file) die("Cannot fingerprint Wannier SCF input '%s'.\n",filename.c_str());
	char buffer[65536];
	while(file) {
		file.read(buffer,sizeof(buffer));
		for(std::streamsize i=0;i<file.gcount();i++) { hash^=static_cast<unsigned char>(buffer[i]); hash*=1099511628211ULL; }
	}
	if(!file.eof()) die("Cannot read Wannier SCF input '%s'.\n",filename.c_str());
	hash^=255; hash*=1099511628211ULL; // separate file byte streams
}
bool olderThan(const string& checkpoint,const string& source)
{
	struct stat a,b;
	if(stat(checkpoint.c_str(),&a) || stat(source.c_str(),&b)) return false;
	return a.st_mtim.tv_sec<b.st_mtim.tv_sec || (a.st_mtim.tv_sec==b.st_mtim.tv_sec && a.st_mtim.tv_nsec<b.st_mtim.tv_nsec);
}
}

void WannierMinimizer::checkCheckpoint(int iSpin)
{
	if(mpiWorld->isHead()) {
		if(checkpointState.empty()) {
			uint64_t hash=14695981039346656037ULL;
			fingerprintFile(hash,e.eVars.wfnsFilename);
			if(!e.eVars.eigsFilename.empty()) fingerprintFile(hash,e.eVars.eigsFilename);
			if(!e.eInfo.initialFillingsFilename.empty()) fingerprintFile(hash,e.eInfo.initialFillingsFilename);
			ostringstream identity;
			identity << "JDFTx-Wannier-state-v1 " << std::hex << hash << std::dec << std::setprecision(17)
				<< ' ' << nBands << ' ' << int(e.eInfo.spinType) << ' ' << e.cntrl.Ecut;
			for(int d=0;d<3;d++) identity << ' ' << e.gInfo.S[d];
			for(int i=0;i<3;i++) for(int j=0;j<3;j++) identity << ' ' << e.gInfo.R(i,j);
			for(const auto& k:kMesh) for(int d=0;d<3;d++) identity << ' ' << k.point.k[d];
			checkpointState=identity.str();
		}
		const string rotations=wannier.getFilename(Wannier::FilenameDump,"mlwfU",&iSpin);
		const string overlaps=wannier.getFilename(Wannier::FilenameDump,"mlwfM0",&iSpin);
		std::ifstream metadata(wannier.getFilename(Wannier::FilenameDump,"mlwfState",&iSpin).c_str());
		if(metadata) {
			std::string state; int centers=0;
			std::getline(metadata,state); metadata >> centers;
			checkpointCompatible=checkpointState==state.c_str() && centers==nCenters;
		} else {
			// Legacy checkpoints have no content identity. A newer SCF source
			// proves they are stale; valid old checkpoints are upgraded on save.
			checkpointCompatible=!olderThan(rotations,e.eVars.wfnsFilename) && !olderThan(overlaps,e.eVars.wfnsFilename);
		}
		if(wannier.loadRotations && !checkpointCompatible) {
			logPrintf("Wannier restart invalidated: SCF state or checkpoint dimensions changed; recomputing rotations and overlaps.\n");
			if(!wannier.minParams.nIterations) die("Changed SCF state requires nonzero wannier-minimize nIterations to relocalize.\n");
		}
		if(nFrozen) {
			std::string filename(wannier.frozenUfilename.c_str());
			bool compatible=!olderThan(wannier.frozenUfilename,e.eVars.wfnsFilename);
			const std::string suffix=".mlwfU";
			if(filename.size()>=suffix.size() && filename.substr(filename.size()-suffix.size())==suffix) {
				std::ifstream frozenState(filename.substr(0,filename.size()-suffix.size())+".mlwfState");
				if(frozenState) { std::string state; std::getline(frozenState,state); compatible=checkpointState==state.c_str(); }
			}
			if(!compatible) die("Frozen Wannier rotations belong to a different SCF state; regenerate the frozen manifold first.\n");
		}
	}
	mpiWorld->bcast(checkpointCompatible);
}

WannierMinimizer::WannierMinimizer(const Everything& e, const Wannier& wannier, bool needSuperOverride)
: e(e), wannier(wannier), sym(e.symm.getMatrices()),
	nCenters(wannier.nCenters), nFrozen(wannier.nFrozen), nBands(e.eInfo.nBands),
	nSpins(e.eInfo.nSpins()), qCount(e.eInfo.qnums.size()/nSpins),
	nSpinor(e.eInfo.spinorLength()),
	rSqExpect(nCenters), rExpect(nCenters), pinned(nCenters, false), rPinned(nCenters),
	needSuper(needSuperOverride || wannier.saveWfns || wannier.saveWfnsRealSpace || wannier.numericalOrbitalsFilename.length()),
	nPhononModes(0)
{
	//Create supercell grid:
	logPrintf("\n---------- Initializing supercell grid for Wannier functions ----------\n");
	const Supercell& supercell = *(e.coulombParams.supercell);
	gInfoSuper.R = supercell.Rsuper;
	gInfoSuper.GmaxRho = e.gInfo.Gmax;
	if(needSuper) gInfoSuper.initialize(true, sym);

	//Determine and output the band ranges:
	for(int iSpin: wannier.iSpinArr)
	{	std::vector<double> eMin(nBands, DBL_MAX), eMax(nBands, -DBL_MAX);
		for(int q=e.eInfo.qStart; q<e.eInfo.qStop; q++) if(e.eInfo.qnums[q].index()==iSpin)
			for(int b=0; b<nBands; b++)
			{	eMin[b] = std::min(eMin[b], e.eVars.Hsub_eigs[q][b]);
				eMax[b] = std::max(eMax[b], e.eVars.Hsub_eigs[q][b]);
			}
		mpiWorld->allReduceData(eMin, MPIUtil::ReduceMin);
		mpiWorld->allReduceData(eMax, MPIUtil::ReduceMax);
		if(mpiWorld->isHead())
		{	string fname = wannier.getFilename(Wannier::FilenameDump, "mlwfBandRanges", &iSpin);
			logPrintf("Dumping '%s' ... ", fname.c_str()); logFlush();
			FILE* fp = fopen(fname.c_str(), "w");
			for(int b=0; b<nBands; b++)
				fprintf(fp, "%+10.5lf %+10.5lf\n", eMin[b], eMax[b]);
			fclose(fp);
			logPrintf("done.\n"); logFlush();
		}
	}
	
	//Create a list of kpoints:
	const std::vector<QuantumNumber>& qnums = e.eInfo.qnums;
	kMesh.resize(supercell.kmeshTransform.size());
	for(size_t ik=0; ik<kMesh.size(); ik++)
	{	KmeshEntry& ki = kMesh[ik];
		//Initialize kpoint:
		const Supercell::KmeshTransform& src = supercell.kmeshTransform[ik];
		//--- Copy over base class KMeshTransform:
		(Supercell::KmeshTransform&)ki.point = src;
		//--- Initialize base class QuantumNumber:
		ki.point.k = (~sym[src.iSym].rot) * (src.invert * qnums[src.iReduced].k) + src.offset;
		ki.point.weight = 1./kMesh.size();
		ki.point.spin = 0;
		kpoints.insert(ki.point);
	}
	
	//Determine overall Bloch wavevector of supercell (if any)
	if(needSuper || wannier.saveAEWfns || wannier.saveAEWfnsRealSpace)
	{	qnumSuper.weight = 1.;
		qnumSuper.spin = 0.;
		qnumSuper.k = kMesh[0].point.k * supercell.super;
		for(int l=0; l<3; l++)
			qnumSuper.k[l] -= floor(0.5+qnumSuper.k[l]);
		if(qnumSuper.k.length_squared()>symmThresholdSq)
		{	logPrintf("WARNING: k-mesh does not contain Gamma point. Orbitals will not be strictly periodic on supercell,\n"
				"\tbecause of an overall Bloch wave-vector: ");
			qnumSuper.k.print(globalLog, " %lf ");
		}
	}
	
	//Determine distribution amongst processes:
	kDivision.init(kMesh.size(), mpiWorld);
	kDivision.myRange(ikStart, ikStop);
	
	//Initialized pinned arrays:
	for(int n=nFrozen; n<nCenters; n++)
	{	pinned[n] = wannier.trialOrbitals[n-nFrozen].pinned;
		rPinned[n] = e.gInfo.R * wannier.trialOrbitals[n-nFrozen].xCenter;
	}
	

	for(const auto& target: wannier.fixedCenters)
	{	const int n=target.first;
		if(n<nFrozen || n>=nCenters) die("Fixed-center index %d must refer to an optimized Wannier function (range %d to %d).\n",n,nFrozen,nCenters-1);
		if(pinned[n]) die("A Wannier function cannot have both soft pinning and a hard center constraint.\n");
		if(wannier.localizationMeasure==Wannier::LM_RealSpace) die("Hard center constraints currently support FiniteDifference and TruncatedDC only.\n");
		rPinned[n] = e.gInfo.R*target.second; //Choose a continuous center branch about the target.
	}

	//Check phonon supercell validity:
	if(wannier.phononSup.length_squared())
	{	//--- Check that supercell is diagonal in lattice directions:
		int superOffDiag = 0.;
		for(int j1=0; j1<3; j1++)
			for(int j2=0; j2<3; j2++)
				if(j1 != j2)
					superOffDiag += std::pow(supercell.super(j1,j2), 2);
		if(e.eInfo.qnums[0].k.length_squared() || superOffDiag)
			die("Phonon matrix elements require a Gamma-centered uniform kpoint mesh.\n");
		//--- Check that phonon supercell tiles the Wannier supercell:
		for(int j=0; j<3; j++)
		{	if(!wannier.phononSup[j] || supercell.super(j,j) % wannier.phononSup[j])
			{	die("Wannier supercell count %d is not a multiple of phonon supercell count %d for lattice direction %d.\n",
					supercell.super(j,j), wannier.phononSup[j], j);
			}
		}
		//--- Count phonon modes:
		nPhononModes = 0;
		invsqrtM.clear();
		string fname = wannier.getFilename(Wannier::FilenameInit, "phononBasis");
		if(mpiWorld->isHead())
		{	std::ifstream ifs(fname.c_str());
			if(ifs.is_open())
			{	while(!ifs.eof())
				{	string line; getline(ifs, line);
					trim(line);
					if(!line.length()) continue;
					istringstream iss(line);
					string spName; int atom; vector3<> disp; double M;
					iss >> spName >> atom >> disp[0] >> disp[1] >> disp[2] >> M;
					if(!iss.fail())
					{	nPhononModes++;
						invsqrtM.push_back(1./sqrt(M*amu));
					}
				}
			}
		}
		mpiWorld->bcast(nPhononModes);
		invsqrtM.resize(nPhononModes);
		mpiWorld->bcastData(invsqrtM);
		if(!nPhononModes) die("Error reading phonon modes from '%s'\n", fname.c_str());
		logPrintf("Found %d phonon modes in '%s'\n", nPhononModes, fname.c_str());
	}
}

void WannierMinimizer::initTransformDependent()
{
	//Initialize common basis:
	double kMaxSq = 0;
	for(const Kpoint& kpoint: kpoints)
		kMaxSq = std::max(kMaxSq, e.gInfo.GGT.metric_length_squared(kpoint.k));
	double GmaxEff = sqrt(2.*e.cntrl.Ecut) + sqrt(kMaxSq);
	double EcutEff = 0.5*GmaxEff*GmaxEff * (1.+symmThreshold); //add some margin for round-off error safety
	basis.setup(e.gInfo, e.iInfo, EcutEff, vector3<>());
	basisWrapper = std::make_shared<ColumnBundleTransform::BasisWrapper>(basis);
	
	//Initialize supercell basis (if necessary):
	if(needSuper)
	{	basisSuper.setup(gInfoSuper, e.iInfo, e.cntrl.Ecut, qnumSuper.k);
		basisSuperWrapper = std::make_shared<ColumnBundleTransform::BasisWrapper>(basisSuper);
	}
	
	//Initialize transforms:
	for(const Kpoint& kpoint: kpoints)
	{	const Basis& basisC = e.basis[kpoint.iReduced];
		const vector3<>& kC = e.eInfo.qnums[kpoint.iReduced].k;
		const matrix3<int>& super = e.coulombParams.supercell->super;
		transformMap[kpoint] = std::make_shared<ColumnBundleTransform>(kC, basisC, kpoint.k, *basisWrapper, nSpinor, sym[kpoint.iSym], kpoint.invert);
		if(needSuper)
			transformMapSuper[kpoint] = std::make_shared<ColumnBundleTransform>(kC, basisC, qnumSuper.k, *basisSuperWrapper, nSpinor, sym[kpoint.iSym], kpoint.invert, super);
	}
	
	//Read numerical trial orbitals if provided:
	if(wannier.numericalOrbitalsFilename.length())
	{	logPrintf("\n--- Initializing numerical trial orbitals ---\n");
		
		//Read the header:
		string fname = wannier.numericalOrbitalsFilename + ".header";
		std::ifstream ifs(fname.c_str());
		if(!ifs.is_open()) die("Could not open '%s' for reading.\n", fname.c_str());
		string comments;
		//--- Line 1:
		int nCols; size_t colLength;
		ifs >> nCols >> colLength;
		getline(ifs, comments);
		logPrintf("%d orbitals with %lu basis elements each.\n", nCols, colLength);
		//--- Line 2:
		matrix3<> GT;
		for(int i=0; i<3; i++)
			for(int j=0; j<3; j++)
				ifs >> GT(i,j);
		getline(ifs, comments);
		//--- Basis elements:
		std::vector< vector3<int> > iGarr(colLength);
		vector3<int> hlfSin;
		for(vector3<int>& iG: iGarr)
		{	ifs >> iG[0] >> iG[1] >> iG[2];
			for(int k=0; k<3; k++) hlfSin[k] = std::max(hlfSin[k], abs(iG[k]));
		}
		ifs.close();
		
		//Create input grid:
		GridInfo gInfoIn;
		for(int k=0; k<3; k++)
		{	gInfoIn.S[k] = 2*(2*hlfSin[k] + 1);
			while(!fftSuitable(gInfoIn.S[k])) gInfoIn.S[k] += 2; 
		}
		gInfoIn.R = 2*M_PI * inv(~GT);
		gInfoIn.initialize(true);
		
		//Create input basis:
		Basis basisIn;
		std::vector<int> indexIn(colLength);
		for(size_t i=0; i<colLength; i++)
			indexIn[i] = gInfoIn.fullGindex(iGarr[i]);
		basisIn.setup(gInfoIn, e.iInfo, indexIn);
		
		//Read the wavefunctions:
		fname = wannier.numericalOrbitalsFilename;
		logPrintf("Reading numerical orbitals from '%s' ... ", fname.c_str()); logFlush();
		ColumnBundle Cin(nCols, colLength*nSpinor, &basisIn, &qnumSuper);
		Cin.read(fname.c_str());
		logPrintf("done.\n"); logFlush();
		
		//Convert wavefunctions to supercell basis:
		logPrintf("Converting numerical orbitals to supercell basis ... "); logFlush();
		//--- offset in input
		Cin = translate(Cin, -wannier.numericalOrbitalsOffset);
		//--- resample band-by-band"
		logSuspend();
		BlipResampler resample(gInfoIn, gInfoSuper);
		logResume();
		ColumnBundle C(nCols, basisSuper.nbasis*nSpinor, &basisSuper, &qnumSuper, isGpuEnabled());
		for(int b=0; b<nCols; b++)
			for(int s=0; s<nSpinor; s++)
				C.setColumn(b,s, J(resample(Cin.getColumn(b,s))));
		logPrintf("done.\n"); logFlush();
		
		//Split supercell wavefunction into kpoints:
		logPrintf("Dividing supercell numerical orbitals to k-points ... "); logFlush();
		for(size_t ik=0; ik<kMesh.size(); ik++) if(isMine_q(ik,0) || isMine_q(ik,1))
		{	const KmeshEntry& ki = kMesh[ik];
			const ColumnBundleTransform& transform = *(transformMap.find(ki.point)->second);
			const ColumnBundleTransform& transformSuper = *(transformMapSuper.find(ki.point)->second);
			//Collect in k-dependent unit-cell basis:
			const Basis& basisC = e.basis[ki.point.iReduced];
			ColumnBundle temp(nCols, basisC.nbasis*nSpinor, &basisC, 0, isGpuEnabled());
			temp.zero();
			transformSuper.gatherAxpy(1., C,0,1, temp);
			//Transfer to common unit-cell basis:
			auto Ck = std::make_shared<ColumnBundle>(nCols, basis.nbasis*nSpinor, &basis, &ki.point, isGpuEnabled());
			Ck->zero();
			transform.scatterAxpy(1./ki.point.weight, temp, *Ck,0,1);
			numericalOrbitals[ki.point] = Ck;
		}
		logPrintf("done.\n"); logFlush();
	}
}

void WannierMinimizer::initRotations(int iSpin)
{
	//Load initial rotations if necessary:
	bool rotationsLoaded = false;
	if(wannier.loadRotations && checkpointCompatible)
	{	//Read U
		string fname = wannier.getFilename(Wannier::FilenameDump, "mlwfU", &iSpin);
		bool Uexists = (fileSize(fname.c_str()) > 0);
		mpiWorld->bcast(Uexists); //Ensure MPI consistency of file check (avoid occassional NFS errors)
		if(Uexists)
		{	logPrintf("Reading initial rotations from '%s' ... ", fname.c_str()); logFlush();
			MPIUtil::File fp; mpiWorld->fopenRead(fp, fname.c_str());
			for(auto& ke: kMesh)
			{	ke.U.init(nBands, nCenters);
				mpiWorld->freadData(ke.U, fp);
			}
			mpiWorld->fclose(fp);
			logPrintf("done.\n"); logFlush();
			logPrintf("NOTE: ignoring trial orbitals since we are resuming a previous WannierMinimize.\n");
			rotationsLoaded = true;
		}
		else
		{	logPrintf("NOTE: no initial rotations in '%s'; using trial orbitals for first run.\n", fname.c_str());
			logFlush();
		}
	}
	
	//Load frozen rotations if necessary:
	std::vector<matrix> Ufrozen(kMesh.size());
	if(nFrozen)
	{	//Read U
		logPrintf("Reading frozen rotations from '%s' ... ", wannier.frozenUfilename.c_str()); logFlush();
		MPIUtil::File fp; mpiWorld->fopenRead(fp, wannier.frozenUfilename.c_str());
		for(size_t ik=0; ik<kMesh.size(); ik++)
		{	Ufrozen[ik].init(nBands, nFrozen);
			mpiWorld->freadData(Ufrozen[ik], fp);
		}
		mpiWorld->fread(rPinned.data(), sizeof(vector3<>), nFrozen, fp);
		mpiWorld->fclose(fp);
		logPrintf("done.\n"); logFlush();
	}
	
	// Independently audit the actual trial projections when derivative checks are requested.
	// pawOverlap(0) integrates AE-minus-PS radial products, independently of O().
	bool auditPAW = wannier.minParams.fdTest;
	for(auto sp: e.iInfo.species) if(sp->atpos.size() && !sp->isPAW()) auditPAW = false;
	double pawProjectionError=0., pawTrialMetricError=0., pawProjectionCorrection=0.;
	size_t pawProjectionCount=0;
	//Compute / check the initial rotations:
	ostringstream ossErr;
	for(size_t ik=0; ik<kMesh.size(); ik++) if(isMine_q(ik,iSpin))
	{	KmeshEntry& ke = kMesh[ik];
		string kString;
		{	ostringstream kOss;
			kOss << " at k = [ " << ke.point.k[0] << ' ' << ke.point.k[1] << ' ' << ke.point.k[2] << " ]\n";
			kString = kOss.str();
		}
		
		//Compute projections if needed:
		matrix CdagG, CdagGortho;
		if(wannier.useProjectionThresholds or (not rotationsLoaded))
		{	ColumnBundle trial = trialWfns(ke.point);
			ColumnBundle bloch = getWfns(ke.point, iSpin);
			CdagG = bloch ^ O(trial);
			if(auditPAW)
			{
				matrix smooth = e.gInfo.detR * (bloch ^ trial);
				matrix reference = smooth, gram = e.gInfo.detR * (trial ^ trial);
				for(auto sp: e.iInfo.species) if(sp->atpos.size())
				{
					auto projectors = sp->getV(trial);
					matrix pc = (*projectors) ^ bloch, pg = (*projectors) ^ trial;
					matrix q = sp->pawOverlap(vector3<>());
					for(size_t atom=0; atom<sp->atpos.size(); atom++)
					{
						int first=atom*q.nRows(), last=first+q.nRows();
						matrix ca=pc(first,last,0,pc.nCols()), ga=pg(first,last,0,pg.nCols());
						reference += dagger(ca)*q*ga;
						gram += dagger(ga)*q*ga;
					}
				}
				pawProjectionError=std::max(pawProjectionError,nrm2(CdagG-reference)/std::max(1.,nrm2(reference)));
				pawTrialMetricError=std::max(pawTrialMetricError,nrm2((trial ^ O(trial))-gram)/std::max(1.,nrm2(gram)));
				pawProjectionCorrection=std::max(pawProjectionCorrection,nrm2(reference-smooth)/std::max(1e-30,nrm2(reference)));
				pawProjectionCount++;
			}
			if(wannier.useProjectionThresholds)
				CdagGortho = CdagG * orthoMatrix(trial ^ O(trial)); //orthonormalized version of projections
		}
		std::vector<double> pTot(nBands);
		if(wannier.useProjectionThresholds)
			for(int b=0; b<nBands; b++)
			{	for(int iCenter=0; iCenter<nCenters; iCenter++)
					pTot[b] += CdagGortho(b, iCenter).norm();
			}
		
		//Identify whether each band contributes fully, partially or is excluded completely
		std::vector<int> bFull, bPartial, bExcluded;
		const std::vector<double>& eigs = e.eVars.Hsub_eigs[ke.point.iReduced + iSpin*qCount];
		if(wannier.outerWindow or wannier.useProjectionThresholds)
		{	for(int b=0; b<wannier.nBandsSemiCore; b++)
				bExcluded.push_back(b); //exclude semi-core bands entirely if ignoreSemicore is set
			for(int b=wannier.nBandsSemiCore; b<nBands; b++)
			{	const double& Eb = eigs[b];
				bool withinOuter = true, withinInner = false;
				if(wannier.outerWindow) withinOuter = (wannier.eOuterMin <= Eb) and (Eb <= wannier.eOuterMax);
				if(wannier.innerWindow) withinInner = (wannier.eInnerMin <= Eb) and (Eb <= wannier.eInnerMax);
				if(wannier.useProjectionThresholds)
				{	withinOuter = withinOuter and (pTot[b] > wannier.projectionOuter);
					withinInner = withinInner or (pTot[b] > wannier.projectionInner);
				}
				if(withinOuter)
				{	if(withinInner) bFull.push_back(b);
					else bPartial.push_back(b);
				}
				else bExcluded.push_back(b);
			}
		}
		else
		{	//Fixed set of bands:
			int bStart = wannier.bStart + wannier.nBandsSemiCore;
			int bStop = bStart + nCenters;
			for(int b=0; b<nBands; b++)
			{	if((bStart <= b) and (b < bStop))
					bFull.push_back(b);
				else
					bExcluded.push_back(b);
			}
		}
		
		//Check band counts within inner and outer window
		ke.nFixed = bFull.size();
		ke.nIn = ke.nFixed + bPartial.size();
		if(ke.nFixed > nCenters)
		{	ossErr << "Number of bands within inner window = " << ke.nFixed
				<< " exceeds nCenters = " << nCenters << kString;
			break;
		}
		if(ke.nIn < nCenters)
		{	ossErr << "Number of bands within outer window = " << ke.nIn
				<< " less than nCenters = " << nCenters << kString;
			break;
		}
		int nFree = nCenters - ke.nFixed;
		if(nFree == 0) ke.nIn = nCenters; //partial contributions irrelevant, since all bands fixed by full contributions
		
		//Create permutation to sort bands by contribution: full, partial and then excluded
		matrix permute = zeroes(nBands, nBands);
		int iBandOut = 0;
		for(int b: bFull) permute.set(b, iBandOut++, 1.0);
		for(int b: bPartial) permute.set(b, iBandOut++, 1.0);
		for(int b: bExcluded) permute.set(b, iBandOut++, 1.0);
		
		//Check compatibility of frozen window with band range:
		if(nFrozen)
		{	if(ke.nFixed < nFrozen)
			{	ossErr << "Number of bands within " << (wannier.innerWindow ? "inner window" : "fixed band range")
					<< " = " << ke.nFixed << " less than nFrozen = " << nFrozen << kString;
				break;
			}
			const double tol = 1e-6 * nFrozen;
			Ufrozen[ik] = dagger(permute) * Ufrozen[ik]; //apply permutation
			if(bExcluded.size() && nrm2(Ufrozen[ik](ke.nIn,nBands, 0,nFrozen)) > tol)
			{	ossErr << "Frozen rotations are incompatible with current outer window" << kString;
				break;
			}
		}
		
		//Initial rotation of bands (after permutation) to get to Wannier subspace:
		const double tol = 1e-6 * nCenters; //tolerance for checking unitarity etc.
		//--- Create fixed part of U1 (if any):
		ke.U1 = zeroes(nBands, ke.nIn);
		if(ke.nFixed > 0)
		{	matrix U1fixed = eye(ke.nFixed);
			if(nFrozen)
			{	//Rotate the fixed subspace so that the frozen centers come first:
				matrix UfrozenNZ = Ufrozen[ik](0,ke.nFixed, 0,nFrozen); //drop the zero rows (should be zero, else SVD check below will fail)
				U1fixed.set(0,ke.nFixed, 0,nFrozen, UfrozenNZ);
				//fill in the null space of UfrozenNZ using an SVD
				matrix U, Vdag; diagMatrix S;
				UfrozenNZ.svd(U, S, Vdag);
				if(nrm2(S(0,nFrozen)-eye(nFrozen))>tol)
				{	ossErr << "Frozen rotations are incompatible with current outer window" << kString;
					break;
				}
				if(nFrozen<ke.nFixed)
					U1fixed.set(0,ke.nFixed, nFrozen,ke.nFixed, U(0,ke.nFixed, nFrozen,ke.nFixed));
			}
			ke.U1.set(0,ke.nFixed, 0,ke.nFixed, U1fixed);
		}
		if(rotationsLoaded)
		{	//Factorize U (nBands x nCenters) into U1 (nBands x nIn) and U2 (nIn x nIn):
			ke.U = dagger(permute) * ke.U; //work with permuted bands (sorted by full, partial, excluded)
			//--- check unitarity:
			if(nrm2(dagger(ke.U) * ke.U - eye(nCenters)) > tol)
			{	ossErr << "Initial rotations U are not unitary" << kString;
				break;
			}
			//--- check compatibility with frozen rotations:
			if(nFrozen && nrm2(ke.U(0,nBands, 0,nFrozen) - Ufrozen[ik])>tol)
			{	ossErr << "Initial rotations U are incompatible with frozen rotations" << kString;
				break;
			}
			//--- determine the free columns of U1:
			if(nFree > 0)
			{	matrix U1free = ke.U(0,ke.nIn, 0,nCenters);
				//project out the fixed columns (if any):
				if(ke.nFixed > 0)
				{	matrix U1fixed = ke.U1(0,ke.nIn, 0,ke.nFixed);
					U1free -= U1fixed*(dagger(U1fixed) * U1free);
					//SVD to find the remaining non-null columns:
					matrix U, Vdag; diagMatrix S;
					U1free.svd(U, S, Vdag);
					if(nrm2(S(0,nFree)-eye(nFree))>tol || nrm2(S(nFree,nCenters))>tol)
					{	ossErr << "Initial rotations are incompatible with current inner window" << kString;
						break;
					}
					U1free = U(0,ke.nIn, 0,nFree); //discard null subspace
				}
				ke.U1.set(0,ke.nIn, ke.nFixed,nCenters, U1free);
			}
			//--- check U1:
			if(nrm2((dagger(ke.U1) * ke.U1)(0,nCenters, 0,nCenters) - eye(nCenters)) > tol)
			{	ossErr << "Initial rotations U1 are not unitary" << kString;
				break;
			}
			if(bExcluded.size() && nrm2(ke.U1(ke.nIn,nBands, 0,nCenters))>tol)
			{	ossErr << "Initial rotations are incompatible with current outer window / band selection" << kString;
				break;
			}
			//--- calculate and check U2:
			ke.U2 = eye(ke.nIn);
			ke.U2.set(nFrozen,nCenters, nFrozen,nCenters,
				dagger(ke.U1(0,nBands, nFrozen,nCenters)) * ke.U(0,nBands, nFrozen,nCenters));
			if(nrm2(dagger(ke.U2) * ke.U2 - eye(ke.nIn)) > tol)
			{	ossErr << "Initial rotations U2 are not unitary" << kString;
				break;
			}
			//--- Compute extra linearly indep columns of U1 (if necessary):
			if(ke.nIn > nCenters)
			{	matrix U, Vdag; diagMatrix S;
				matrix(ke.U1(0,ke.nIn, 0,ke.nIn)).svd(U, S, Vdag);
				ke.U1.set(0,ke.nIn, 0,ke.nIn, U*Vdag);
			}
		}
		else
		{	//Determine from trial orbitals:
			CdagG = dagger(permute) * CdagG;
			int nNew = nCenters - nFrozen; //number of new centers
			//--- Pick up best linear combination of remaining bands (if any)
			if(nFree > 0)
			{	//Create overlap matrix with contribution from fixed bands projected out:
				matrix CdagGFree;
				if(ke.nFixed > 0)
				{	//SVD the fixed band contribution to the trial space:
					matrix U, Vdag; diagMatrix S;
					matrix(CdagG(0,ke.nFixed, 0,nNew)).svd(U, S, Vdag);
					//Project out the fixed bands (use only the zero singular values)
					CdagGFree = CdagG * dagger(Vdag(nNew-nFree,nNew, 0,nNew));
				}
				else CdagGFree = CdagG;
				//Truncate to non-zero rows:
				int nPartial = ke.nIn - ke.nFixed;
				matrix CdagGFreeNZ = zeroes(nPartial, nPartial);
				if(nPartial > 0)
					CdagGFreeNZ.set(0,nPartial, 0,nFree, CdagGFree(ke.nFixed,ke.nIn, 0,nFree));
				//SVD to get best linear combinations first:
				matrix U, Vdag; diagMatrix S;
				CdagGFreeNZ.svd(U, S, Vdag);
				//Convert left space from non-zero to all bands:
				matrix Upad = zeroes(nBands, nPartial);
				if(nPartial > 0)
					Upad.set(ke.nFixed,ke.nIn, 0,nPartial, U);
				//Include this combination in U1:
				ke.U1.set(0,nBands, ke.nFixed,ke.nIn, Upad * Vdag);
			}
			
			//Optimal initial rotation within Wannier subspace:
			matrix WdagG = dagger(ke.U1(0,nBands, nFrozen,nCenters)) * CdagG;
			ke.U2 = eye(ke.nIn);
			bool isSingular = false;
			ke.U2.set(nFrozen,nCenters, nFrozen,nCenters, WdagG * invsqrt(dagger(WdagG) * WdagG, 0, 0, &isSingular));
			if(isSingular)
			{	ossErr << "Trial orbitals are linearly dependent / do not cover desired subspace" << kString;
				break;
			}
		}
		
		//Restore permutation, so that U1 starts from original band order:
		ke.U1 = permute * ke.U1;
		
		//Make initial rotations exactly unitary:
		bool isSingular = false;
		ke.U1 = fixUnitary(ke.U1, &isSingular);
		ke.U2 = fixUnitary(ke.U2, &isSingular);
		if(isSingular)
		{	ossErr << "Initial rotations are singular" << kString;
			break;
		}
		ke.U = ke.U1 * ke.U2;
	}
	if(auditPAW)
	{
		mpiWorld->allReduce(pawProjectionError,MPIUtil::ReduceMax);
		mpiWorld->allReduce(pawTrialMetricError,MPIUtil::ReduceMax);
		mpiWorld->allReduce(pawProjectionCorrection,MPIUtil::ReduceMax);
		mpiWorld->allReduce(pawProjectionCount,MPIUtil::ReduceSum);
		logPrintf("PAW trial metric audit: %zu k points; projection error %.3le; Gram error %.3le; augmentation fraction %.3le\n",
			pawProjectionCount,pawProjectionError,pawTrialMetricError,pawProjectionCorrection);
		if(pawProjectionError>1e-9 || pawTrialMetricError>1e-9)
			ossErr << "PAW trial projections or normalization do not match the AE metric.\n";
	}
	mpiWorld->checkErrors(ossErr);
	suspendOperatorThreading();
	
	//Broadcast initial rotations:
	for(size_t ik=0; ik<kMesh.size(); ik++)
	{	KmeshEntry& ke = kMesh[ik];
		mpiWorld->bcast(ke.nIn, whose_q(ik,iSpin));
		mpiWorld->bcast(ke.nFixed, whose_q(ik,iSpin));
		if(!isMine_q(ik,iSpin))
		{	ke.U1 = zeroes(nBands, ke.nIn);
			ke.U2 = zeroes(ke.nIn, ke.nIn); //truncated to nCenters x nCenters after minimization
			ke.U = zeroes(nBands, ke.nIn); //truncated to nBands x nCenters after minimization
		}
		mpiWorld->bcastData(ke.U1, whose_q(ik,iSpin));
		mpiWorld->bcastData(ke.U2, whose_q(ik,iSpin));
		mpiWorld->bcastData(ke.U, whose_q(ik,iSpin));
		if(!isMine(ik)) //No longer need sub-matrices on this process
		{	ke.U1 = matrix();
			ke.U2 = matrix();
			if(!ke.mpi) ke.U = matrix(); //No longer need U on this process either
		}
	}
}
