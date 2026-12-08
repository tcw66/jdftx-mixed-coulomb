/* Check the complete JDFTx grid/gradient/MPI path against energy differences. */
#include <electronic/Everything.h>
#include <core/Util.h>

void check(int ns, ExCorrType model)
{
	Everything e;
	e.eInfo.spinType = ns==1 ? SpinNone : SpinZ;
	GridInfo& g=e.gInfo;
	g.R=matrix3<>(8.,.2,.4, .1,9.,-.2, .3,.5,10.);
	g.S=vector3<int>(12,14,16); g.initialize();
	e.exCorr=ExCorr(model); e.exCorr.setup(e);
	if(!e.exCorr.needsKEdensity() || !e.exCorr.hasEnergy() || !e.exCorr.supportsPAW())
		die("Incorrect CIDER capabilities.\n");
	ScalarFieldArray n(ns),tau(ns),dn(ns),dt(ns),vn,vt;
	for(auto* arr:{&n,&tau,&dn,&dt}) nullToZero(*arr,g);
	for(int s=0;s<ns;s++) for(int x=0;x<g.S[0];x++) for(int y=0;y<g.S[1];y++) for(int z=0;z<g.S[2];z++)
	{
		int i=(x*g.S[1]+y)*g.S[2]+z;
		double a=2*M_PI*x/g.S[0], b=2*M_PI*y/g.S[1], c=2*M_PI*z/g.S[2];
		n[s]->data()[i]=.05*(1.+.25*cos(a+.2*s)+.15*sin(b-.3*s)+.1*cos(c))/ns;
		tau[s]->data()[i]=.02*(1.+.15*sin(a)+.1*cos(b+s))/ns;
		dn[s]->data()[i]=.002*(.3+cos(a-b+.4*s)*sin(c+.2))/ns;
		dt[s]->data()[i]=.003*(.2+sin(a+c+.3*s))/ns;
	}
	matrix3<> stress;
	double energy=e.exCorr(n,&vn,IncludeTXC(),&tau,&vt,&stress);
	double energyOnly=e.exCorr(n,nullptr,IncludeTXC(),&tau);
	if(fabs(energy-energyOnly)>1e-10) die("CIDER energy-only mismatch.\n");
	const double h=1e-4;
	for(bool kinetic:{false,true})
	{
		auto plusN=clone(n),minusN=clone(n),plusT=clone(tau),minusT=clone(tau);
		for(int s=0;s<ns;s++)
			if(kinetic) { plusT[s]+=h*dt[s]; minusT[s]-=h*dt[s]; }
			else { plusN[s]+=h*dn[s]; minusN[s]-=h*dn[s]; }
		double fd=(e.exCorr(plusN,nullptr,IncludeTXC(),&plusT)-e.exCorr(minusN,nullptr,IncludeTXC(),&minusT))/(2*h);
		double analytic=0;
		for(int s=0;s<ns;s++) analytic+=g.dV*dot(kinetic ? vt[s] : vn[s],kinetic ? dt[s] : dn[s]);
		logPrintf("CIDER nspin=%d %s derivative: FD %.12g analytic %.12g\n",ns,kinetic ? "tau" : "density",fd,analytic);
		if(fabs(fd-analytic)>2e-7+2e-5*fabs(fd)) die("CIDER full potential derivative failed.\n");
	}
	const matrix3<> original=g.R;
	for(int i=0;i<3;i++) for(int j=i;j<3;j++)
	{
		matrix3<> strain(1.,1.,1.); strain(i,j)+=h;
		g.R=strain*original; g.update();
		double plus=e.exCorr(n,nullptr,IncludeTXC(),&tau);
		strain(i,j)-=2*h; g.R=strain*original; g.update();
		double minus=e.exCorr(n,nullptr,IncludeTXC(),&tau);
		g.R=original; g.update();
		double fd=(plus-minus)/(2*h), analytic=stress(i,j)+(i==j ? energy : 0.);
		logPrintf("CIDER nspin=%d stress %d%d: FD %.12g analytic %.12g\n",ns,i,j,fd,analytic);
		if(fabs(fd-analytic)>3e-6+2e-5*fabs(fd)) die("CIDER full stress derivative failed.\n");
	}
	logPrintf("CIDER nspin=%d energy: %.12g\n",ns,energy);
}
int main(int argc,char** argv)
{
	initSystem(argc,argv);
	for(auto model:{ExCorrCIDER26XCSURFSCI,ExCorrCIDER23X_NL_MGGA_DTR})
	{
		check(1,model); check(2,model);
	}
	logPrintf("CIDER full grid energy, potential, tau, and stress checks passed.\n");
	finalizeSystem();
	return 0;
}
