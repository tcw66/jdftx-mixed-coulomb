/* CiderPress grid interface. Distributed under the GNU GPL, version 3 or later. */
#ifndef JDFTX_ELECTRONIC_CIDERINTERFACE_H
#define JDFTX_ELECTRONIC_CIDERINTERFACE_H
#include <core/ScalarFieldArray.h>

// One persistent, isolated Python evaluator on the head MPI rank. JDFTx's
// replicated grids are passed in atomic units; outputs are energy per volume
// and derivatives in the same conventions as the internal meta-GGAs.
class CiderInterface
{
public:
	CiderInterface(const char* model, double xmix);
	~CiderInterface();
	CiderInterface(const CiderInterface&) = delete;
	CiderInterface& operator=(const CiderInterface&) = delete;
	double evaluate(const Everything& e, const ScalarFieldArray& n, const ScalarFieldArray& sigma,
		const ScalarFieldArray& tau, ScalarField& energy, ScalarFieldArray& vn,
		ScalarFieldArray& vsigma, ScalarFieldArray& vtau, matrix3<>* stress) const;
private:
	int socketFd;
	int workerPid;
	void send(const void*, size_t) const;
	void receive(void*, size_t) const;
	void checkStatus() const;
};
#endif
