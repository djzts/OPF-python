"""Continuous box-QP proposals for the unchanged Policy C LALM loop.

L-BFGS-B is a numerical solve, not an exact-arithmetic certificate. Always
inspect the projected-gradient residual and optimizer termination diagnostics.
"""
from __future__ import annotations

import time
import numpy as np
import sympy as sp
from scipy.optimize import minimize

PROPOSALS = ("sb", "exact", "snapped", "exact_perturbed")


def quadratic_coefficients(expr, variables):
    """Extract q(x)=.5*x'H*x+g'x+c from the actual SB input expression."""
    poly = sp.Poly(expr, *variables)
    n = len(variables)
    H, g, c = np.zeros((n, n)), np.zeros(n), 0.0
    for powers, coefficient in poly.terms():
        degree = sum(powers)
        value = float(coefficient)
        indices = [i for i, power in enumerate(powers) if power]
        if degree == 0:
            c = value
        elif degree == 1:
            g[indices[0]] = value
        elif degree == 2 and len(indices) == 1:
            H[indices[0], indices[0]] = 2 * value
        elif degree == 2:
            i, j = indices
            H[i, j] = H[j, i] = value
        else:
            raise ValueError("The encoded subproblem is not quadratic")
    return H, g, c


def solve_box_qp(Hh, gh, z0=None, tol=1e-12, *, return_info=False):
    n = len(gh)
    z0 = np.full(n, .5) if z0 is None else np.clip(z0, 0., 1.)
    res = minimize(lambda z: .5 * z @ Hh @ z + gh @ z, z0,
                   jac=lambda z: Hh @ z + gh, method="L-BFGS-B",
                   bounds=[(0., 1.)] * n,
                   options={"ftol": tol, "gtol": 1e-10, "maxiter": 10000})
    z = np.asarray(res.x)
    if not np.all(np.isfinite(z)):
        raise RuntimeError("Nonfinite box-QP solution")
    grad = Hh @ z + gh
    kkt = float(np.linalg.norm(z - np.clip(z - grad, 0., 1.), np.inf))
    info = dict(kkt=kkt, success=bool(res.success), status=int(res.status),
                message=str(res.message), nit=int(res.nit), nfev=int(res.nfev))
    return (z, kkt, info) if return_info else (z, kkt)


def exact_proposal(H, g, lo, D, x_k, mode="continuous", r=25, *, return_info=False):
    Hh = D[:, None] * H * D[None, :]
    gh = D * (H @ lo + g)
    z0 = (x_k - lo) / np.where(D > 0, D, 1.)
    z, kkt, info = solve_box_qp(Hh, gh, z0, return_info=True)
    if mode == "snapped":
        z = np.round(z * r) / r
    x = lo + D * z
    return (x, kkt, info) if return_info else (x, kkt)


def perturbed_candidates(x_star, lo, D, K=8, r=25, rng=None):
    rng = np.random.default_rng(rng)
    return [x_star] + [np.clip(x_star + D / r * rng.integers(-1, 2, len(x_star)),
                               lo, lo + D) for _ in range(K)]


def proposal_candidates(expr, variables, bounds, center, config, iteration):
    tick = time.perf_counter()
    H, g, _ = quadratic_coefficients(expr, variables)
    limits = np.asarray(bounds, dtype=float)
    lo, D = limits[:, 0], limits[:, 1] - limits[:, 0]
    x, _, info = exact_proposal(H, g, lo, D, np.asarray(center),
                               mode=config.proposal, r=config.simbi_resolution,
                               return_info=True)
    candidates = [x]
    if config.proposal == "exact_perturbed":
        # Round-indexed RNG makes interrupted/resumed runs exactly reproducible.
        rng = np.random.default_rng(np.random.SeedSequence(
            [config.proposal_seed, config.n_bus, int(iteration)]))
        candidates = perturbed_candidates(x, lo, D, r=config.simbi_resolution, rng=rng)
    info.update(seconds=time.perf_counter() - tick, resolution=config.simbi_resolution,
                candidates=len(candidates))
    return candidates, info
