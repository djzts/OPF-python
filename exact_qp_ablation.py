# HANDOVER-NOTE: Exact box-QP proposals and grid/perturbation ablations, retaining the original outer-loop protocol.
# Reading entry points: quadratic_coefficients, solve_box_qp, exact_proposal, perturbed_candidates, proposal_candidates.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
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
    # HANDOVER-CORE: Use the convention 0.5*x.T*H*x + g.T*x. Avoid doubling quadratic coefficients or omitting cross terms.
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
    # HANDOVER-CORE: Optimizer success and projected-gradient KKT acceptance are distinct. The ablation checks KKT in the original unit-box coordinates.
    n = len(gh)
    z0 = np.full(n, .5) if z0 is None else np.clip(z0, 0., 1.)
    res = minimize(lambda z: .5 * z @ Hh @ z + gh @ z, z0,
                   jac=lambda z: Hh @ z + gh, method="L-BFGS-B",
                   bounds=[(0., 1.)] * n,
                   options={"ftol": tol, "gtol": 1e-10, "maxiter": 10000})
    attempts = []
    total_nfev = total_nit = 0
    for attempt in range(5):
        z = np.asarray(res.x)
        if not np.all(np.isfinite(z)):
            raise RuntimeError("Nonfinite box-QP solution")
        grad = Hh @ z + gh
        kkt = float(np.linalg.norm(z - np.clip(z - grad, 0., 1.), np.inf))
        total_nfev += int(res.nfev)
        total_nit += int(res.nit)
        attempts.append(dict(kkt=kkt, success=bool(res.success), status=int(res.status),
                             nfev=int(res.nfev), nit=int(res.nit), message=str(res.message)))
        if kkt <= 1e-7:
            break
        if attempt == 4:
            break
        # Same quadratic, expressed relative to the latest point to avoid
        # cancellation in objective differences. No change to H, g or bounds.
        anchor, anchor_grad = z.copy(), grad.copy()
        res = minimize(lambda w: .5*(w-anchor) @ Hh @ (w-anchor) + anchor_grad @ (w-anchor),
                       anchor, jac=lambda w: Hh @ (w-anchor) + anchor_grad,
                       method="L-BFGS-B", bounds=[(0., 1.)]*n,
                       options={"ftol": 0., "gtol": 1e-10, "maxiter": 10000, "maxls": 50})
    preconditioned = False
    if kkt > 1e-7:
        # Equivalent coordinate change z = anchor + scale*w. The feasible
        # box is transformed exactly; acceptance always uses the ORIGINAL
        # z-space gradient mapping. Successful earlier solves are untouched.
        diagonal = np.diag(Hh)
        scale = np.ones(n)
        positive = diagonal > 0.
        scale[positive] = 1. / np.sqrt(diagonal[positive])
        scaled_H = scale[:, None] * Hh * scale[None, :]
        for _ in range(4):
            preconditioned = True
            anchor = z.copy()
            scaled_g = scale * (Hh @ anchor + gh)
            local = minimize(lambda w: .5*w @ scaled_H @ w + scaled_g @ w,
                np.zeros(n), jac=lambda w: scaled_H @ w + scaled_g,
                method="L-BFGS-B", bounds=list(zip(-anchor/scale, (1.-anchor)/scale)),
                options={"ftol": 0., "gtol": 1e-10*float(scale.min()),
                         "maxiter": 10000, "maxls": 50, "maxcor": min(n, 100)})
            z = np.clip(anchor + scale*local.x, 0., 1.)
            grad = Hh @ z + gh
            kkt = float(np.linalg.norm(z - np.clip(z-grad, 0., 1.), np.inf))
            total_nfev += int(local.nfev)
            total_nit += int(local.nit)
            attempts.append(dict(kkt=kkt, success=bool(local.success), status=int(local.status),
                nfev=int(local.nfev), nit=int(local.nit), message=str(local.message),
                preconditioned=True, scale_min=float(scale.min()), scale_max=float(scale.max())))
            res = local
            if kkt <= 1e-7:
                break
        if kkt > 1e-7:
            raise RuntimeError(f"QP failed uniform KKT<=1e-7 acceptance after equivalent preconditioning: {attempts}")
    info = dict(kkt=kkt, success=bool(res.success), status=int(res.status),
                message=str(res.message), nit=total_nit, nfev=total_nfev,
                attempts=attempts, kkt_tolerance=1e-7, kkt_accepted=True,
                preconditioned=preconditioned)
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
