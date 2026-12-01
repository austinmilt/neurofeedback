"""Gaussian process regression with a parametric (hierarchical) mean and
structured observation noise.

Model:  y = f(X) + e,   e ~ N(0, s_n^2 C)
        f(x) = phi(x)^T beta + delta(x)
        beta ~ N(beta_hat, Sigma_beta)        (population level)
        delta ~ GP(0, s_f^2 k_ARD)            (subject level)

Marginalising beta gives a GP with mean phi^T beta_hat and covariance
s_f^2 k + phi Sigma_beta phi^T. ``C`` lets increments that share a probe
measurement have correlated noise. ``s_f^2`` and ``s_n^2`` are chosen from
small grids by marginal likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular


def se_ard(A: np.ndarray, B: np.ndarray, ls: np.ndarray) -> np.ndarray:
    A = A / ls
    B = B / ls
    d2 = np.sum(A**2, 1)[:, None] + np.sum(B**2, 1)[None, :] - 2 * A @ B.T
    return np.exp(-0.5 * np.maximum(d2, 0.0))


@dataclass
class LinearPrior:
    """Population-level mean: phi(x)^T beta with beta ~ N(beta_hat, cov)."""

    basis: Callable[[np.ndarray], np.ndarray]
    beta: np.ndarray
    cov: np.ndarray

    def mean(self, X: np.ndarray) -> np.ndarray:
        return self.basis(X) @ self.beta

    def kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return self.basis(A) @ self.cov @ self.basis(B).T

    def var(self, X: np.ndarray) -> np.ndarray:
        P = self.basis(X)
        return np.einsum("ij,jk,ik->i", P, self.cov, P)


class GP:
    def __init__(
        self,
        lengthscales: np.ndarray,
        prior: LinearPrior,
        signal_grid: tuple[float, ...],
        noise_grid: tuple[float, ...],
    ) -> None:
        self.ls = np.asarray(lengthscales, dtype=float)
        self.prior = prior
        self.signal_grid = signal_grid
        self.noise_grid = noise_grid
        self.X: np.ndarray | None = None
        self.s_f2 = signal_grid[len(signal_grid) // 2]
        self.s_n2 = noise_grid[len(noise_grid) // 2]

    def fit(self, X: np.ndarray, y: np.ndarray, C: np.ndarray | None = None) -> "GP":
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)
        n = len(y)
        if n == 0:
            self.X = None
            return self
        C = np.eye(n) if C is None else C
        K0 = se_ard(X, X, self.ls)
        Kp = self.prior.kernel(X, X)
        r = y - self.prior.mean(X)
        best = None
        for s_f2 in self.signal_grid:
            for s_n2 in self.noise_grid:
                Kn = s_f2 * K0 + Kp + s_n2 * C + 1e-9 * np.eye(n)
                try:
                    cf = cho_factor(Kn, lower=True)
                except np.linalg.LinAlgError:
                    continue
                alpha = cho_solve(cf, r)
                lml = -0.5 * r @ alpha - np.sum(np.log(np.diag(cf[0])))
                if best is None or lml > best[0]:
                    best = (lml, s_f2, s_n2, cf, alpha)
        assert best is not None
        self.lml, self.s_f2, self.s_n2, self.cf, self.alpha = best
        self.X = X
        return self

    def predict(self, Xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xs = np.atleast_2d(np.asarray(Xs, dtype=float))
        mu = self.prior.mean(Xs)
        var = self.s_f2 + self.prior.var(Xs)
        if self.X is None:
            return mu, np.sqrt(np.maximum(var, 1e-12))
        Ks = self.s_f2 * se_ard(self.X, Xs, self.ls) + self.prior.kernel(self.X, Xs)
        mu = mu + Ks.T @ self.alpha
        v = solve_triangular(self.cf[0], Ks, lower=True)
        var = var - np.sum(v**2, 0)
        return mu, np.sqrt(np.maximum(var, 1e-12))


def shared_probe_cov(before: list[int], after: list[int]) -> np.ndarray:
    """Noise structure of increments y_i = P[after_i] - P[before_i] with iid
    probe noise: C = B B^T for the signed incidence matrix B."""
    idx = sorted(set(before) | set(after))
    pos = {p: i for i, p in enumerate(idx)}
    B = np.zeros((len(before), len(idx)))
    for i, (b, a) in enumerate(zip(before, after)):
        B[i, pos[a]] += 1.0
        B[i, pos[b]] -= 1.0
    return B @ B.T


def quadratic_basis(n_rule: int, n_ctx: int) -> Callable[[np.ndarray], np.ndarray]:
    """[1, x, x^2, c, c (x) x] for rule dims x and context dims c."""

    def phi(X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        x = X[:, :n_rule]
        c = X[:, n_rule : n_rule + n_ctx]
        cols = [np.ones((len(X), 1)), x, x**2, c]
        for j in range(n_ctx):
            cols.append(c[:, [j]] * x)
        return np.hstack(cols)

    return phi


def constant_basis(X: np.ndarray) -> np.ndarray:
    return np.ones((len(np.atleast_2d(X)), 1))


def fit_bayes_linear(Phi: np.ndarray, y: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Ridge / Bayesian linear regression. Returns (beta, cov, residual var)."""
    n, p = Phi.shape
    A = Phi.T @ Phi + ridge * np.eye(p)
    beta = np.linalg.solve(A, Phi.T @ y)
    resid = y - Phi @ beta
    s2 = float(resid @ resid / max(1, n - p))
    cov = s2 * np.linalg.inv(A)
    return beta, cov, s2
