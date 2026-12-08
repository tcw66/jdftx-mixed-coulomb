#!/usr/bin/env python3
"""Persistent JDFTx/CiderPress grid evaluator (atomic units, native binary IPC).

Uses CiderPress's published periodic forward/adjoint convolution implementation.
GPAW supplies grid descriptors, PAW datasets and LibXC, not the SCF solver.
CiderPress evaluation sequence: Copyright (C) 2024 The President and Fellows
of Harvard College; original author Kyle Bystrom.
Distributed under the GNU GPL, version 3 or later.
"""
import os
import math
import struct
import sys
import traceback

MODEL = "CIDER26XCSURFSCI"
MODEL_SHA256 = "e141a998359da9a64f3c5d06b4804e06762ab2e53dc6409979ff3eb0eacd793e"
MODELS = {
    MODEL: (MODEL_SHA256, 1.0, None, None),
    "CIDER23X_NL_MGGA_DTR": (
        "93312ddde97a8b8e88a9f875df221a44f65a1a1b7c955a55d9214bd449e363ea",
        0.25, "GGA_X_PBE", "GGA_C_PBE"),
}


class Evaluator:
    def __init__(self, model_name=MODEL, xmix=None):
        if model_name not in MODELS:
            raise ValueError(f"Unsupported CIDER model: {model_name}")
        checksum, default_mix, xkernel, ckernel = MODELS[model_name]
        xmix = default_mix if xmix is None else float(xmix)
        if not math.isfinite(xmix) or not 0.0 <= xmix <= 1.0:
            raise ValueError("CIDER exchange mixing must be finite and in [0,1]")
        self.model_name, self.xmix = model_name, xmix
        # Avoid symbol interposition from FFT libraries bundled with other
        # Python extensions when CiderPress uses the system FFTW MPI backend.
        import ctypes
        try:
            self._fftw = ctypes.CDLL('libfftw3.so.3', mode=ctypes.RTLD_GLOBAL)
        except OSError:
            self._fftw = None
        import numpy as np
        from ciderpress.dft.model_utils import load_cider_model, validate_cider_composition
        # GPAW 26 moved this classic descriptor without a compatibility alias;
        # CiderPress 0.5 still imports the pre-move module name.
        try:
            import gpaw.grid_descriptor
        except ModuleNotFoundError as exc:
            if exc.name != "gpaw.grid_descriptor":
                raise
            import gpaw.old.grid_descriptor
            sys.modules["gpaw.grid_descriptor"] = gpaw.old.grid_descriptor
        from ciderpress.gpaw.cider_fft import _CiderBase
        from ciderpress.gpaw.cider_kernel import CiderMGGAHybridKernel
        from ciderpress.gpaw.nldf_interface import pwutil
        from gpaw.mpi import world

        import hashlib
        from importlib.resources import files
        model_file = files("ciderpress.data.functionals").joinpath(model_name + ".yaml")
        digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
        if digest != checksum:
            raise RuntimeError(f"{model_name} checksum changed: expected {checksum}, got {digest}")
        self.model_sha256 = digest
        model = load_cider_model(model_name)
        validate_cider_composition(model, xmix=xmix, xkernel=xkernel, ckernel=ckernel)
        kernel = CiderMGGAHybridKernel(model, xmix, xkernel, ckernel)
        if world.size != 1:
            raise RuntimeError('The isolated CIDER worker must have its own single-rank communicator')
        if pwutil.ciderpw_has_mpi() and isinstance(world.get_c_object(), int):
            raise RuntimeError('CiderPress 0.5 MPI requires the classic GPAW communicator API; use GPAW 25.7.0')
        self.comm = world
        self.xc = _CiderBase(kernel, world=world)
        self.key = None
        self.np = np

    def evaluate(self, n, sigma, tau, cell, stress=False, atoms=None):
        from ciderpress.gpaw.cider_fft import CIDERPW_GRAD_MODE_STRESS
        from gpaw.grid_descriptor import GridDescriptor
        from gpaw.xc.libvdwxc import nulltimer

        np = self.np
        ns, *shape = n.shape
        atoms = atoms or []
        if atoms and not getattr(self.xc, 'has_paw', False):
            from cider_paw_backend import PASDWGrid
            self.xc = PASDWGrid(self.xc.cider_kernel, self.comm)
            self.key = None
        if not atoms and getattr(self.xc, 'has_paw', False):
            from ciderpress.gpaw.cider_fft import _CiderBase
            self.xc = _CiderBase(self.xc.cider_kernel, world=self.comm)
            self.key = None
        key = (ns, *shape, *cell.ravel())
        xc = self.xc
        changed_grid = key != self.key
        if changed_grid:
            xc.nspin = ns
            xc.aux_gd = GridDescriptor(shape, cell, pbc_c=True, comm=self.comm)
            xc.timer = nulltimer
            xc._setup_plan()
            if atoms and not xc.fft_obj.has_mpi:
                raise RuntimeError('PAW benchmark parity requires CiderPress BUILD_WITH_MPI=ON and MPI-enabled GPAW 25.7.0')
            xc.fft_obj.initialize_backend()
            self.key = key
        if atoms:
            xc.set_atoms(atoms, ns, reinitialize=changed_grid)
            # Match the production GPAW PAW functional's two-neighbor density
            # gradients. Its adjoint is folded into vn below; returning zero
            # vsigma prevents JDFTx from applying a second Fourier divergence.
            from gpaw.xc.gga import get_gradient_ops, calculate_sigma
            gradients = get_gradient_ops(xc.aux_gd, 2, np)
            sigma, gradn = calculate_sigma(xc.aux_gd, gradients, n)
        rho = (n, sigma[::2].copy(), tau)
        e = np.zeros(shape)
        vn, vs, vt = np.zeros_like(n), np.zeros_like(sigma), np.zeros_like(tau)
        if atoms and stress:
            raise NotImplementedError('Native JDFTx PAW cell stress is not implemented')
        mode = CIDERPW_GRAD_MODE_STRESS if stress else (1 if atoms else 0)
        feat, dfeat, arg, darg, fun, dfun, p, dp = xc.call_fwd(rho, grad_mode=mode)
        feat *= ns
        vf = xc.cider_kernel.calculate(e, n, vn, sigma, vs, tau, vt, feat)
        vf *= ns
        result = xc.call_bwd(rho, vf, dfeat, arg, fun, vn, vs, vt, p, dp, grad_mode=mode)
        dedarg, dedfun = result[:2]
        vn += darg[0] * dedarg + dfun[0] * dedfun
        vs[::2] += darg[1] * dedarg + dfun[1] * dedfun
        vt += darg[2] * dedarg + dfun[2] * dedfun
        if atoms:
            from gpaw.xc.gga import add_gradient_correction
            add_gradient_correction(gradients, gradn, sigma, vs, vn)
            vs.fill(0)
        # Only the explicit nonlocal lattice derivative. JDFTx propagates
        # sigma, tau, density normalization and volume contributions itself.
        tensor = result[2] if stress else np.zeros((3, 3))
        self.atomic_energy = 0.0
        self.atomic_potentials = []
        self.atomic_forces = []
        if atoms:
            self.atomic_energy, self.atomic_potentials = xc.atomic_results()
            self.atomic_forces = [np.asarray(result[2][a]) for a in range(len(atoms))]
            if not np.isfinite(self.atomic_energy):
                raise FloatingPointError('Nonfinite CIDER PAW energy')
            if not all(np.all(np.isfinite(array)) for array in self.atomic_potentials + self.atomic_forces):
                raise FloatingPointError('Nonfinite CIDER PAW potential or force')
        for array in (e, vn, vs, vt, tensor):
            if not np.all(np.isfinite(array)):
                raise FloatingPointError("Nonfinite CIDER energy or potential")
        return e, vn, vs, vt, tensor


def read_exact(stream, count):
    data = bytearray()
    while len(data) < count:
        chunk = stream.read(count - len(data))
        if not chunk:
            raise EOFError("Incomplete JDFTx request")
        data.extend(chunk)
    return data


def report_error(out):
    message = traceback.format_exc().encode()
    out.write(struct.pack("=ii", 1, len(message)))
    out.write(message)
    out.flush()


def main():
    # Keep a private protocol descriptor; redirect Python and C library prints
    # to stderr so diagnostics cannot corrupt the binary stream.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    # Use a fresh, single-rank MPI world for CiderPress's production backend.
    # Remove launcher data so this process cannot join JDFTx's communicator.
    for key in list(os.environ):
        if key.startswith(("OMPI_", "PMIX_", "PMI_", "I_MPI_", "MPI_")):
            del os.environ[key]
    os.environ["GPAW_MPI_BACKEND"] = "cgpaw"
    os.environ["GPAW_USE_GPUS"] = "0"
    try:
        import argparse
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--model", choices=tuple(MODELS), default=MODEL)
        parser.add_argument("--xmix", type=float, default=None)
        args = parser.parse_args()
        evaluator = Evaluator(args.model, args.xmix)
    except Exception:
        report_error(out)
        return 1
    out.write(struct.pack("=i", 0))
    out.flush()
    np = evaluator.np
    inp = sys.stdin.buffer
    while True:
        first = inp.read(1)
        if not first:
            return 0
        try:
            ns, nx, ny, nz, stress, natoms = struct.unpack("=6i", first + read_exact(inp, 23))
            if ns not in (1, 2) or min(nx, ny, nz) < 1:
                raise ValueError("Invalid JDFTx spin/grid dimensions")
            shape = (nx, ny, nz)
            ng = nx * ny * nz
            cell = np.frombuffer(read_exact(inp, 72), dtype=np.float64).reshape(3, 3)
            arrays = []
            for count in (ns, 2 * ns - 1, ns):
                arrays.append(np.frombuffer(read_exact(inp, count * ng * 8), dtype=np.float64).reshape(count, *shape))
            atoms = []
            for _ in range(natoms):
                ni, xml_length = struct.unpack('=2i', read_exact(inp, 8))
                if ni < 1 or xml_length < 1 or xml_length > 100_000_000:
                    raise ValueError('Invalid PAW dataset payload')
                xml = bytes(read_exact(inp, xml_length))
                position = np.frombuffer(read_exact(inp, 24), dtype=np.float64)
                channels = np.frombuffer(read_exact(inp, ni*8), dtype=np.int32).reshape(ni,2)
                density = np.frombuffer(read_exact(inp, ni*ni*8), dtype=np.float64).reshape(ni,ni)
                atoms.append(dict(xml=xml, position=position, channels=channels, density=density))
            result = evaluator.evaluate(*arrays, cell, bool(stress), atoms=atoms)
            out.write(struct.pack("=i", 0))
            for array in result:
                out.write(np.ascontiguousarray(array, dtype=np.float64).tobytes())
            out.write(struct.pack('=d', evaluator.atomic_energy))
            for potential, force in zip(evaluator.atomic_potentials, evaluator.atomic_forces):
                out.write(np.ascontiguousarray(potential, dtype=np.float64).tobytes())
                out.write(np.ascontiguousarray(force, dtype=np.float64).tobytes())
            out.flush()
        except Exception:
            report_error(out)
            return 1


if __name__ == "__main__":
    sys.exit(main())
