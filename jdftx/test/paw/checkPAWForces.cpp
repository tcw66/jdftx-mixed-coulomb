// Full PAW ionic derivative, including the generalized-overlap Pulay term.
#include <electronic/Everything.h>
#include <electronic/ElecMinimizer.h>
#include <commands/parser.h>

int main(int argc,char** argv)
{
	InitParams ip("PAW force functional derivative regression");
	initSystemCmdline(argc,argv,ip);
	{
		Everything e;
		parse(readInputFile(ip.inputFilename),e,ip.printDefaults);
		e.setup();
		// No SCF cancellation can hide a missing term: differentiate the full
		// energy of a fixed trial subspace, reorthonormalized in the moving PAW
		// metric. Diagonalize its Hsub so the existing eigenvalue-weighted
		// overlap force is also the derivative of this constrained trial energy.
		e.eVars.elecEnergyAndGrad(e.ener,nullptr,nullptr,true);
		e.eVars.setEigenvectors();
		e.eVars.elecEnergyAndGrad(e.ener,nullptr,nullptr,true);
		e.iInfo.ionicEnergyAndGrad();
		const auto force=e.iInfo.forces;
		const auto original=e.eVars.C;
		std::vector<std::vector<vector3<>>> positions;
		for(auto sp:e.iInfo.species) positions.push_back(sp->atpos);
		const double h=2e-5;
		double maximumError=0.;
		for(size_t isp=0;isp<positions.size();isp++)
		for(size_t atom=0;atom<positions[isp].size();atom++)
		for(int axis=0;axis<3;axis++) {
			double energy[2];
			for(int sign=0;sign<2;sign++) {
				for(size_t s=0;s<positions.size();s++) {
					e.iInfo.species[s]->atpos=positions[s];
					if(s==isp) {
						vector3<> dr; dr[axis]=(sign ? h : -h);
						e.iInfo.species[s]->atpos[atom]+=e.gInfo.invR*dr;
					}
					e.iInfo.species[s]->sync_atpos();
				}
				e.iInfo.update(e.ener);
				e.eVars.C=original;
				for(int k=e.eInfo.qStart;k<e.eInfo.qStop;k++) e.eVars.orthonormalize(k);
				energy[sign]=e.eVars.elecEnergyAndGrad(e.ener,nullptr,nullptr,true);
			}
			const double actual=(e.gInfo.invRT*force[isp][atom])[axis];
			const double expected=-(energy[1]-energy[0])/(2*h);
			const double error=fabs(actual-expected);
			logPrintf("PAW force species %zu atom %zu axis %d: analytic %.12le numerical %.12le error %.3le\n",
				isp,atom,axis,actual,expected,error);
			maximumError=std::max(maximumError,error);
			if(!std::isfinite(actual) || !std::isfinite(expected) || error>2e-5)
				die("PAW ionic force functional derivative mismatch.\n");
		}
		logPrintf("PAW force functional derivatives passed; maximum error %.3le Ha/bohr.\n",maximumError);
	}
	finalizeSystem();
}
