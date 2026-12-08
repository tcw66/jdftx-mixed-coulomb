#!/usr/bin/env python3
"""Check upstream adjoints, spin scaling, and explicit nonlocal cell derivatives."""
import importlib.util
import sys
import numpy as np

spec = importlib.util.spec_from_file_location("cider_worker", sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

def run(ns):
    xc = worker.Evaluator(*sys.argv[2:4])
    shape = (10, 12, 14)
    xyz = np.meshgrid(*(2 * np.pi * np.arange(s) / s for s in shape), indexing="ij")
    cell = np.array([[8., .2, .4], [.1, 9., -.2], [.3, .5, 10.]])
    profile = .2 * np.cos(xyz[0]) + .15 * np.sin(xyz[1]) + .1 * np.cos(xyz[2])
    n = np.array([.05 * (1 + profile + .07 * s) / ns for s in range(ns)])
    sigma = np.array([.0003 * (1 + .2 * profile) / ns**2 for _ in range(2 * ns - 1)])
    if ns == 2:
        sigma[1] *= .3  # interior of the physical Gram-matrix domain
    tau = np.array([.02 * (1 + .3 * profile + .05 * s) / ns for s in range(ns)])
    arrays = [n, sigma, tau]
    result = xc.evaluate(*arrays, cell, True)
    rng = np.random.default_rng(325)
    for k, (a, v) in enumerate(zip(arrays, result[1:4])):
        direction = rng.normal(size=a.shape) * a.mean()
        h = 1e-4
        args = [x.copy() for x in arrays]
        args[k] = a + h * direction
        plus = xc.evaluate(*args, cell)[0].sum()
        args[k] = a - h * direction
        minus = xc.evaluate(*args, cell)[0].sum()
        fd = (plus - minus) / (2 * h)
        analytic = (direction * v).sum()
        np.testing.assert_allclose(fd, analytic, rtol=2e-5, atol=2e-8)
        print(f"nspin={ns} derivative {k}: fd={fd:.10g} analytic={analytic:.10g}")
    volume = np.linalg.det(cell)
    dv = volume / np.prod(shape)
    tensor = result[-1]
    for i, j in [(0, 0), (0, 1), (1, 2)]:
        strain = np.zeros((3, 3)); strain[i, j] = 1
        h = 1e-5
        plus = xc.evaluate(*arrays, cell @ (np.eye(3) + h * strain).T)[0].sum() * dv
        minus = xc.evaluate(*arrays, cell @ (np.eye(3) - h * strain).T)[0].sum() * dv
        fd = (plus - minus) / (2 * h)
        np.testing.assert_allclose(fd, tensor[i, j], rtol=2e-5, atol=2e-7)
        print(f"nspin={ns} explicit stress {i}{j}: fd={fd:.10g} analytic={tensor[i,j]:.10g}")

for ns in (1, 2):
    run(ns)
