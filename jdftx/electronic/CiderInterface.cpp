/* CiderPress grid interface. Distributed under the GNU GPL, version 3 or later. */
#include <electronic/CiderInterface.h>
#ifdef CIDER_ENABLED
#include <core/Util.h>
#include <electronic/Everything.h>
#include <electronic/PAW.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <spawn.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits.h>
extern char** environ;

void CiderInterface::send(const void* buffer, size_t size) const
{
	const char* ptr = static_cast<const char*>(buffer);
	while(size)
	{
		ssize_t count = ::send(socketFd, ptr, size, MSG_NOSIGNAL);
		if(count < 0 && errno == EINTR) continue;
		if(count <= 0) die_alone("CiderPress worker write failed: %s\n", strerror(errno));
		ptr += count; size -= count;
	}
}
void CiderInterface::receive(void* buffer, size_t size) const
{
	char* ptr = static_cast<char*>(buffer);
	while(size)
	{
		ssize_t count = ::recv(socketFd, ptr, size, 0);
		if(count < 0 && errno == EINTR) continue;
		if(count <= 0) die_alone("CiderPress worker terminated or read failed. See worker stderr.\n");
		ptr += count; size -= count;
	}
}
void CiderInterface::checkStatus() const
{
	int32_t status; receive(&status, sizeof(status));
	if(status)
	{
		int32_t length; receive(&length, sizeof(length));
		if(length <= 0 || length > 1048576) die_alone("Invalid CiderPress worker error message.\n");
		string message(length, '\0'); receive(&message[0], length);
		die_alone("CiderPress evaluation failed:\n%s\n", message.c_str());
	}
}
CiderInterface::CiderInterface(const char* model, double xmix) : socketFd(-1), workerPid(-1)
{
	if(!mpiWorld->isHead()) return;
	int sockets[2];
	if(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets))
		die_alone("Cannot create CiderPress worker socket: %s\n", strerror(errno));
	const char* python = getenv("JDFTX_CIDER_PYTHON");
	if(!python) python = CIDER_PYTHON;
	const char* script = getenv("JDFTX_CIDER_WORKER");
	string installedScript;
	if(!script)
	{
		char executable[PATH_MAX];
		ssize_t length = readlink("/proc/self/exe", executable, sizeof(executable)-1);
		if(length > 0)
		{
			executable[length] = '\0';
			installedScript = string(executable);
			installedScript = installedScript.substr(0, installedScript.find_last_of('/')) + "/../share/jdftx/cider_worker.py";
		}
		script = !installedScript.empty() && access(installedScript.c_str(), R_OK)==0 ? installedScript.c_str() : CIDER_WORKER;
	}
	posix_spawn_file_actions_t actions;
	posix_spawn_file_actions_init(&actions);
	posix_spawn_file_actions_adddup2(&actions, sockets[1], STDIN_FILENO);
	posix_spawn_file_actions_adddup2(&actions, sockets[1], STDOUT_FILENO);
	posix_spawn_file_actions_addclose(&actions, sockets[0]);
	posix_spawn_file_actions_addclose(&actions, sockets[1]);
	char mixing[64]; snprintf(mixing,sizeof(mixing),"%.17g",xmix);
	char* argv[] = { const_cast<char*>(python), const_cast<char*> ("-u"), const_cast<char*>(script),
		const_cast<char*>("--model"),const_cast<char*>(model),const_cast<char*>("--xmix"),mixing,nullptr };
	pid_t pid;
	int status = posix_spawnp(&pid, python, &actions, nullptr, argv, environ);
	posix_spawn_file_actions_destroy(&actions);
	close(sockets[1]);
	if(status) { close(sockets[0]); die_alone("Cannot launch CiderPress Python worker: %s\n", strerror(status)); }
	socketFd = sockets[0]; workerPid = pid;
	checkStatus();
}
CiderInterface::~CiderInterface()
{
	if(socketFd >= 0) close(socketFd); // EOF tells the persistent worker to exit
	if(workerPid >= 0) { int status; while(waitpid(workerPid, &status, 0) < 0 && errno == EINTR) {} }
}
double CiderInterface::evaluate(const Everything& e, const ScalarFieldArray& n, const ScalarFieldArray& sigma,
	const ScalarFieldArray& tau, ScalarField& energy, ScalarFieldArray& vn,
	ScalarFieldArray& vsigma, ScalarFieldArray& vtau, matrix3<>* stress) const
{
	const GridInfo& g = n[0]->gInfo;
	double atomicEnergy=0.;
	std::vector<std::pair<PAW*,size_t>> atoms;
	for(const auto& sp:e.iInfo.species) if(sp->paw)
		for(size_t a=0;a<sp->atpos.size();a++) atoms.emplace_back(sp->paw.get(),a);
	if(mpiWorld->isHead())
	{
	const bool projectPAW = !atoms.empty() && e.symm.getMatrices().size()>1;
	ScalarFieldArray xcN=n, xcTau=tau;
	if(projectPAW)
	{
		// Include core and compensation terms in the same input projection as
		// the valence fields. Apply its adjoint to the returned potentials below.
		xcN=clone(n); xcTau=clone(tau);
		e.symm.symmetrize(xcN); e.symm.symmetrize(xcTau);
	}
	const int ns = n.size();
	int32_t header[] = {ns, g.S[0], g.S[1], g.S[2], stress ? 1 : 0, int(atoms.size())};
	send(header, sizeof(header));
	// GPAW uses lattice vectors as rows; JDFTx stores them as columns.
	double cell[9];
	for(int i=0; i<3; i++) for(int j=0; j<3; j++) cell[3*i+j] = g.R(j,i);
	send(cell, sizeof(cell));
	const ScalarFieldArray* inputs[]={&xcN,&sigma,&xcTau};
	for(const auto* fields: inputs)
		for(const auto& field: *fields) send(field->data(), g.nr*sizeof(double));
	for(const auto& sp:e.iInfo.species) if(sp->paw)
		for(size_t a=0;a<sp->atpos.size();a++)
		{
			const PAW& paw=*sp->paw;
			int32_t metadata[]={int(paw.channels.size()),int(paw.sourceXML.size())};
			send(metadata,sizeof(metadata)); send(paw.sourceXML.data(),paw.sourceXML.size());
			double position[]={sp->atpos[a][0],sp->atpos[a][1],sp->atpos[a][2]};
			send(position,sizeof(position));
			for(const auto& ch:paw.channels)
			{
				int32_t channel[]={ch.state,ch.m}; send(channel,sizeof(channel));
			}
			std::vector<double> density(paw.channels.size()*paw.channels.size());
			for(size_t i=0;i<paw.channels.size();i++) for(size_t j=0;j<paw.channels.size();j++)
				density[i*paw.channels.size()+j]=paw.rho[a](i,j).real();
			send(density.data(),density.size()*sizeof(double));
		}
	checkStatus();
	// Rank zero supplies the complete CIDER result to ExCorr's existing
	// all-reduce; each other rank contributes zero. Reuse one receive buffer.
	std::vector<double> buffer(g.nr);
	receive(buffer.data(), g.nr*sizeof(double));
	double* energyData = energy->data();
	for(int i=0; i<g.nr; i++) energyData[i] += buffer[i];
	for(auto* fields: {&vn, &vsigma, &vtau})
		for(auto& field: *fields)
		{
			receive(buffer.data(), g.nr*sizeof(double));
			if(field)
			{
				if(projectPAW && fields!=&vsigma)
				{
					ScalarField adjoint; nullToZero(adjoint,g);
					memcpy(adjoint->data(),buffer.data(),g.nr*sizeof(double));
					e.symm.symmetrize(adjoint);
					memcpy(buffer.data(),adjoint->data(),g.nr*sizeof(double));
				}
				double* fieldData = field->data();
				for(int i=0; i<g.nr; i++) fieldData[i] += buffer[i];
			}
		}
	double tensor[9]; receive(tensor, sizeof(tensor));
	if(stress) for(int i=0; i<3; i++) for(int j=0; j<3; j++) (*stress)(i,j) += tensor[3*i+j];
	receive(&atomicEnergy,sizeof(atomicEnergy));
	for(const auto& atom:atoms)
	{
		PAW& paw=*atom.first; size_t a=atom.second, ni=paw.channels.size();
		std::vector<double> potential(ni*ni); receive(potential.data(),potential.size()*sizeof(double));
		for(size_t i=0;i<ni;i++) for(size_t j=0;j<ni;j++) paw.ciderPotential[a].set(i,j,potential[i*ni+j]);
		double force[3]; receive(force,sizeof(force));
		paw.ciderForces[a]=vector3<>(force[0],force[1],force[2]);
	}
	}
	for(const auto& atom:atoms)
	{
		matrix& potential=atom.first->ciderPotential[atom.second];
		mpiWorld->bcast(potential.data(),potential.nData());
		mpiWorld->bcast(atom.first->ciderForces[atom.second]);
	}
	return atomicEnergy;
}
#endif
