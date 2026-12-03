# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Read-only environment and source probe, usable on a cluster submit node."""
import importlib.metadata
import importlib.util
import json
import platform
import sys

names = ("numpy", "scipy", "sympy", "torch", "simulated-bifurcation", "simuq",
         "pyomo", "cyipopt", "gurobipy", "jax", "qutip", "openjij")
versions = {}
for name in names:
    try: versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: versions[name] = None
print(json.dumps(dict(python=sys.executable, platform=platform.platform(), versions=versions), indent=2))
