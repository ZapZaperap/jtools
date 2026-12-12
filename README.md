# jtools

Shared scientific Python tools for the Ising reservoir, measurement-based cooling, and non-adiabatic master equation projects. This repository is a reviewed migration of the original FU Berlin GitLab project.

- `jtools/qutip_tools.py` provides operator, tensor, state, and trajectory utilities.
- `jtools/bcf_tools.py` and `jtools/shape_tools.py` provide bath-correlation and pulse-shape functions.
- `jtools/general_tools.py`, `jtools/nquad_vec.py`, and `jtools/plotting_tools.py` provide linear algebra, integration, and plotting utilities.
- `jtools/mathematica/MTools.m` contains Wolfram Language utilities.

Install the Python package from the repository root with `python -m pip install .`. For the shared research environment, install the pinned dependencies and the package together with `python -m pip install -r requirements.txt .`. The shared pins passed Python 3.14 smoke checks with QuTiP 5.3.1 and also resolve for Python 3.13 on Linux.
