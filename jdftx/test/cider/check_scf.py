#!/usr/bin/env python3
"""Full silicon SCF ionic derivative; catches incompatible symmetry averaging."""
from pathlib import Path
import re
import subprocess
import sys

executable, pseudo, directory = map(Path, sys.argv[1:])
directory.mkdir(parents=True, exist_ok=True)
energies = {}
forces = None
for name, position in (("center", .26), ("plus", .2601), ("minus", .2599)):
    # Leave symmetries at their default to exercise the automatic CIDER guard.
    source = f"""ion-species {pseudo}
lattice Face-Centered Cubic 10.26
ion Si 0 0 0 1
ion Si {position} 0.25 0.25 1
elec-ex-corr CIDER26XCSURFSCI
elec-cutoff 12
kpoint-folding 2 2 2
elec-n-bands 6
elec-smearing Fermi 0.001
electronic-SCF nIterations 100 energyDiffThreshold 0 residualThreshold 1e-8 eigDiffThreshold 1e-9 nEigSteps 30
dump-name {name}.$VAR
dump End Ecomponents Forces Stress
"""
    (directory / f"{name}.in").write_text(source)
    subprocess.run([str(executable), "-i", f"{name}.in", "-o", f"{name}.out"], cwd=directory, check=True)
    data = (directory / f"{name}.out").read_text()
    assert "CIDER: disabling spatial symmetry" in data
    assert "SCF: Converged" in data
    energies[name] = float(re.findall(r"^\s+F\s*=\s*([-0-9.]+)", data, re.M)[-1])
    if name == "center":
        forces = float((directory / "center.force").read_text().splitlines()[2].split()[2])
fd = (energies["plus"] - energies["minus"]) / .0002
analytic = -forces  # Forces are covariant lattice components.
print(f"CIDER silicon ionic derivative: FD {fd:.12g}, analytic {analytic:.12g}")
assert abs(fd - analytic) < 3e-6, (fd, analytic)
