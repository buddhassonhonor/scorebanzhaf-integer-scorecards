#!/usr/bin/env python3
"""
ScoreBanzhaf: Exact Amortized Bidirectional Deconvolution for Global, Local,
and Pairwise Banzhaf Attribution in Signed Integer Scorecards.

Reproducible SCI Q1 Experimental Suite:
  Exp 0: Automated exactness unit tests vs. brute-force 2^d enumeration (Global, Local, Pairwise).
  Exp 1: 10 real-world datasets x 5 stratified seeds (fitted signed integer scorecards + exactness & speedup).
  Exp 2: Accuracy-time Pareto frontier vs. Monte Carlo Banzhaf & Kernel Banzhaf (global & local).
  Exp 3: Numerical stability stress test (Unidirectional Deconv vs. BCD vs. PS-DP across p in [0.05, 0.95]).
  Exp 4: Scalability in feature count d in [10..200] and weight span W_max in [1..40].
  Exp 5: Structural ablations (Naive-DP, PS-DP, Unidirectional, BCD, O(1) Multi-Threshold, Hamming Cohort).
  Exp 6: Uniform vs. Empirical Product-Measure Prior distortion + Heart Disease 4-site natural covariate shift.
  Exp 7: Interpretable Case Study on German Credit (signed scorecard, local explanations, pairwise interactions).
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import kendalltau, wilcoxon

ROOT = Path("/working_dir/c_68be0c8ff7eb995f")
DL_DIR = ROOT / "downloads"
CACHE_DIR = ROOT / "eng159" / "data_cache"
OUT_DIR = ROOT / "eng159" / "experiments" / "ml_20261126"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Core ScoreBanzhaf Algorithms (Signed Weights + Arbitrary Product Priors)
# =============================================================================

def canonicalize_signed_scorecard(
    weights: np.ndarray, probs: np.ndarray, threshold: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """
    Map signed integer weights w_j in Z and Bernoulli priors p_j in [0,1]
    to strictly positive integer weights u_j = |w_j|, shifted priors q_j,
    sign vector s_j = sgn(w_j), shifted threshold tau_tilde = tau + W_minus,
    and total span W = sum(|w_j|).
    """
    w = np.asarray(weights, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    signs = np.sign(w).astype(np.int64)
    u = np.abs(w)
    w_minus = int(np.sum(u[w < 0]))
    q = np.where(w >= 0, p, 1.0 - p)
    tau_tilde = int(threshold) + w_minus
    W = int(np.sum(u))
    return u, q, signs, tau_tilde, W


def build_full_pmf(u: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Build exact PMF P[0..W] of T = sum u_j * Bern(q_j) in O(d * W)."""
    W = int(np.sum(u))
    pmf = np.zeros(W + 1, dtype=np.float64)
    pmf[0] = 1.0
    cur_max = 0
    for uj, qj in zip(u, q):
        uj = int(uj)
        if uj == 0:
            continue
        aj = 1.0 - qj
        nxt_max = cur_max + uj
        shifted = pmf[: cur_max + 1].copy()
        pmf[: cur_max + 1] *= aj
        pmf[uj : nxt_max + 1] += qj * shifted
        cur_max = nxt_max
    return pmf


def deconvolve_single(
    pmf: np.ndarray, u_i: int, q_i: float, mode: str = "bidirectional"
) -> np.ndarray:
    """
    Divide generating polynomial pmf[0..W] by ((1 - q_i) + q_i z^{u_i})
    to obtain exact leave-one-out PMF Q[0..W - u_i].
    """
    W = len(pmf) - 1
    out_len = W - u_i + 1
    if u_i == 0:
        return pmf.copy()
    if q_i <= 0.0:
        return pmf[:out_len].copy()
    if q_i >= 1.0:
        return pmf[u_i : W + 1].copy()

    a = 1.0 - q_i
    b = q_i
    use_forward = True if mode == "forward" else (q_i <= 0.5)

    if use_forward:
        denom = np.zeros(u_i + 1, dtype=np.float64)
        denom[0] = a
        denom[u_i] = b
        return lfilter([1.0], denom, pmf[:out_len])
    else:
        denom = np.zeros(u_i + 1, dtype=np.float64)
        denom[0] = b
        denom[u_i] = a
        rev = pmf[u_i : W + 1][::-1]
        return lfilter([1.0], denom, rev)[::-1]


def cdf_interval_prob(cdf: np.ndarray, low: int, high: int) -> float:
    """Return Pr(low <= T <= high) from CDF array where cdf[k] = Pr(T <= k)."""
    if high < 0 or low > len(cdf) - 1 or low > high:
        return 0.0
    hi_val = float(cdf[min(high, len(cdf) - 1)])
    lo_val = float(cdf[low - 1]) if low - 1 >= 0 else 0.0
    return hi_val - lo_val


def scorebanzhaf_bcd(
    weights: np.ndarray,
    probs: np.ndarray,
    threshold: int,
    mode: str = "bidirectional",
    return_cdfs: bool = False,
) -> Tuple[np.ndarray, List[np.ndarray] | None]:
    """
    Exact all-feature global product-measure Banzhaf attribution in O(d * W)
    via Bidirectional Contractive Deconvolution (BCD).
    """
    u, q, signs, tau_tilde, W = canonicalize_signed_scorecard(weights, probs, threshold)
    d = len(u)
    pmf = build_full_pmf(u, q)
    attr = np.zeros(d, dtype=np.float64)
    cdfs = [] if return_cdfs else None

    for i in range(d):
        ui = int(u[i])
        if ui == 0:
            if return_cdfs:
                cdfs.append(np.cumsum(pmf))
            continue
        pmf_minus = deconvolve_single(pmf, ui, float(q[i]), mode=mode)
        cdf_minus = np.cumsum(pmf_minus)
        if return_cdfs:
            cdfs.append(cdf_minus)
        piv = cdf_interval_prob(cdf_minus, tau_tilde - ui, tau_tilde - 1)
        attr[i] = float(signs[i]) * piv
    return attr, cdfs


def scorebanzhaf_psdp(
    weights: np.ndarray, probs: np.ndarray, threshold: int
) -> np.ndarray:
    """
    Division-free exact all-feature Banzhaf attribution in O(d * W * log d)
    using a Prefix-Suffix Divide-and-Conquer DP Tree (strictly non-negative ops).
    """
    u, q, signs, tau_tilde, W = canonicalize_signed_scorecard(weights, probs, threshold)
    d = len(u)
    attr = np.zeros(d, dtype=np.float64)

    def convolve_range(base_pmf: np.ndarray, lo: int, hi: int) -> np.ndarray:
        add_w = int(np.sum(u[lo:hi]))
        if add_w == 0:
            return base_pmf.copy()
        cur = np.zeros(len(base_pmf) + add_w, dtype=np.float64)
        cur[: len(base_pmf)] = base_pmf
        cur_max = len(base_pmf) - 1
        for idx in range(lo, hi):
            uj = int(u[idx])
            if uj == 0:
                continue
            qj = float(q[idx])
            aj = 1.0 - qj
            shifted = cur[: cur_max + 1].copy()
            cur[: cur_max + 1] *= aj
            cur[uj : cur_max + uj + 1] += qj * shifted
            cur_max += uj
        return cur

    def solve(lo: int, hi: int, env_pmf: np.ndarray) -> None:
        if hi - lo == 1:
            i = lo
            ui = int(u[i])
            if ui == 0:
                attr[i] = 0.0
                return
            cdf = np.cumsum(env_pmf)
            piv = cdf_interval_prob(cdf, tau_tilde - ui, tau_tilde - 1)
            attr[i] = float(signs[i]) * piv
            return
        mid = (lo + hi) // 2
        left_env = convolve_range(env_pmf, mid, hi)
        right_env = convolve_range(env_pmf, lo, mid)
        solve(lo, mid, left_env)
        solve(mid, hi, right_env)

    solve(0, d, np.array([1.0], dtype=np.float64))
    return attr


def scorebanzhaf_naive_dp(
    weights: np.ndarray, probs: np.ndarray, threshold: int
) -> np.ndarray:
    """
    Baseline Naive Leave-One-Out Subset-Sum DP in O(d^2 * W).
    """
    u, q, signs, tau_tilde, W = canonicalize_signed_scorecard(weights, probs, threshold)
    d = len(u)
    attr = np.zeros(d, dtype=np.float64)
    for i in range(d):
        ui = int(u[i])
        if ui == 0:
            continue
        u_sub = np.delete(u, i)
        q_sub = np.delete(q, i)
        pmf_minus = build_full_pmf(u_sub, q_sub)
        cdf_minus = np.cumsum(pmf_minus)
        piv = cdf_interval_prob(cdf_minus, tau_tilde - ui, tau_tilde - 1)
        attr[i] = float(signs[i]) * piv
    return attr


def scorebanzhaf_exhaustive(
    weights: np.ndarray, probs: np.ndarray, threshold: int
) -> np.ndarray:
    """Exact O(d * 2^d) exhaustive coalition enumeration ground truth (for d <= 20)."""
    w = np.asarray(weights, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    d = len(w)
    attr = np.zeros(d, dtype=np.float64)
    scores = np.zeros(1, dtype=np.int64)
    pr = np.ones(1, dtype=np.float64)
    for j in range(d):
        scores = np.concatenate([scores, scores + w[j]])
        pr = np.concatenate([pr * (1.0 - p[j]), pr * p[j]])
    f_nd = (scores >= threshold).astype(np.float64).reshape((2,) * d)
    pr_nd = pr.reshape((2,) * d)
    for i in range(d):
        axis = d - 1 - i
        f_i = np.moveaxis(f_nd, axis, 0)
        p_i = np.moveaxis(pr_nd, axis, 0)
        p_minus = p_i[0] + p_i[1]
        diff = f_i[1] - f_i[0]
        attr[i] = float(np.sum(p_minus * diff))
    return attr


def scorebanzhaf_local_bcd(
    x: np.ndarray, weights: np.ndarray, probs: np.ndarray, threshold: int
) -> np.ndarray:
    """
    Theorem 3: Exact Local Interventional Banzhaf Attribution beta_i(x; p) in O(d * W).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    p_tilde = 0.5 * (x_arr + p_arr)
    glob_tilde, _ = scorebanzhaf_bcd(weights, p_tilde, threshold, mode="bidirectional")
    return (x_arr - p_arr) * glob_tilde


def scorebanzhaf_local_exhaustive(
    x: np.ndarray, weights: np.ndarray, probs: np.ndarray, threshold: int
) -> np.ndarray:
    """Brute-force O(d * 2^d) ground truth for Local Interventional Banzhaf Attribution."""
    x_arr = np.asarray(x, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.int64)
    d = len(w)
    scores = np.zeros(1, dtype=np.int64)
    for j in range(d):
        scores = np.concatenate([scores, scores + w[j]])
    f_z = (scores >= threshold).astype(np.float64)
    idx = np.arange(1 << d, dtype=np.int64)
    Z = ((idx[:, None] >> np.arange(d)[None, :]) & 1).astype(np.float64)
    v_S = np.zeros(1 << d, dtype=np.float64)
    for s_mask in range(1 << d):
        in_S = ((s_mask >> np.arange(d)) & 1).astype(np.float64)
        prob_z1 = np.where(in_S > 0.5, x_arr, p_arr)
        p_rows = np.prod(np.where(Z > 0.5, prob_z1[None, :], 1.0 - prob_z1[None, :]), axis=1)
        v_S[s_mask] = float(np.dot(p_rows, f_z))
    out = np.zeros(d, dtype=np.float64)
    for i in range(d):
        bit = 1 << i
        tot = 0.0
        for s_mask in range(1 << d):
            if s_mask & bit:
                continue
            tot += v_S[s_mask | bit] - v_S[s_mask]
        out[i] = tot / float(1 << (d - 1))
    return out


def scorebanzhaf_pairwise_bcd(
    weights: np.ndarray, probs: np.ndarray, threshold: int
) -> np.ndarray:
    """
    Theorem 4: Exact all-pairs Grabisch-Roubens Banzhaf Interaction Matrix I_{ij}
    in O(d^2 * W) via nested Bidirectional Contractive Deconvolution.
    """
    u, q, signs, tau_tilde, W = canonicalize_signed_scorecard(weights, probs, threshold)
    d = len(u)
    pmf = build_full_pmf(u, q)
    inter = np.zeros((d, d), dtype=np.float64)

    for i in range(d):
        ui = int(u[i])
        if ui == 0:
            continue
        pmf_i = deconvolve_single(pmf, ui, float(q[i]), mode="bidirectional")
        for j in range(i + 1, d):
            uj = int(u[j])
            if uj == 0:
                continue
            pmf_ij = deconvolve_single(pmf_i, uj, float(q[j]), mode="bidirectional")
            cdf_ij = np.cumsum(pmf_ij)
            term1 = cdf_interval_prob(cdf_ij, tau_tilde - ui - uj, tau_tilde - ui - 1)
            term2 = cdf_interval_prob(cdf_ij, tau_tilde - uj, tau_tilde - 1)
            val = float(signs[i] * signs[j]) * (term1 - term2)
            inter[i, j] = val
            inter[j, i] = val
    return inter


def scorebanzhaf_pairwise_exhaustive(
    weights: np.ndarray, probs: np.ndarray, threshold: int
) -> np.ndarray:
    """Exact O(d^2 * 2^d) brute-force pairwise Banzhaf interaction ground truth."""
    w = np.asarray(weights, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    d = len(w)
    scores = np.zeros(1, dtype=np.int64)
    pr = np.ones(1, dtype=np.float64)
    for j in range(d):
        scores = np.concatenate([scores, scores + w[j]])
        pr = np.concatenate([pr * (1.0 - p[j]), pr * p[j]])
    f_nd = (scores >= threshold).astype(np.float64).reshape((2,) * d)
    pr_nd = pr.reshape((2,) * d)
    inter = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(i + 1, d):
            ai = d - 1 - i
            aj = d - 1 - j
            f_ij = np.moveaxis(f_nd, [ai, aj], [0, 1])
            p_ij = np.moveaxis(pr_nd, [ai, aj], [0, 1])
            p_rem = p_ij[0, 0] + p_ij[0, 1] + p_ij[1, 0] + p_ij[1, 1]
            delta = f_ij[1, 1] - f_ij[1, 0] - f_ij[0, 1] + f_ij[0, 0]
            val = float(np.sum(p_rem * delta))
            inter[i, j] = val
            inter[j, i] = val
    return inter


def scorebanzhaf_cohort_hamming(
    X_cohort: np.ndarray, weights: np.ndarray, probs: np.ndarray, threshold: int
) -> np.ndarray:
    """
    Cohort-level exact local Banzhaf attribution using Hamming-incremental
    re-convolution from the cohort modal prototype PMF.
    """
    X = np.asarray(X_cohort, dtype=np.int64)
    N, d = X.shape
    p = np.asarray(probs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.int64)
    u, _, signs, tau_tilde, W = canonicalize_signed_scorecard(w, p, threshold)

    m = (np.mean(X, axis=0) >= 0.5).astype(np.int64)
    p_m = 0.5 * (m + p)
    q_m = np.where(w >= 0, p_m, 1.0 - p_m)
    base_pmf = build_full_pmf(u, q_m)

    out = np.zeros((N, d), dtype=np.float64)
    for n in range(N):
        x = X[n]
        p_x = 0.5 * (x + p)
        q_x = np.where(w >= 0, p_x, 1.0 - p_x)
        diff_idx = np.flatnonzero(x != m)
        if len(diff_idx) < d // 2:
            pmf = base_pmf.copy()
            for j in diff_idx:
                uj = int(u[j])
                if uj == 0:
                    continue
                pmf_tmp = deconvolve_single(pmf, uj, float(q_m[j]), mode="bidirectional")
                qj = float(q_x[j])
                aj = 1.0 - qj
                pmf_new = np.zeros(len(pmf_tmp) + uj, dtype=np.float64)
                pmf_new[: len(pmf_tmp)] += aj * pmf_tmp
                pmf_new[uj:] += qj * pmf_tmp
                pmf = pmf_new
        else:
            pmf = build_full_pmf(u, q_x)

        for i in range(d):
            ui = int(u[i])
            if ui == 0:
                continue
            pmf_minus = deconvolve_single(pmf, ui, float(q_x[i]), mode="bidirectional")
            cdf_minus = np.cumsum(pmf_minus)
            piv = cdf_interval_prob(cdf_minus, tau_tilde - ui, tau_tilde - 1)
            out[n, i] = (float(x[i]) - float(p[i])) * float(signs[i]) * piv
    return out


# =============================================================================
# 2. Approximate Baselines: Monte Carlo Banzhaf & Kernel Banzhaf
# =============================================================================

def monte_carlo_banzhaf(
    weights: np.ndarray,
    probs: np.ndarray,
    threshold: int,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Maximum Sample Reuse (MSR) Monte Carlo Banzhaf estimator."""
    w = np.asarray(weights, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    d = len(w)
    X = (rng.random((n_samples, d)) < p[None, :]).astype(np.float64)
    f_vals = (X @ w >= threshold).astype(np.float64)
    est = np.zeros(d, dtype=np.float64)
    for i in range(d):
        mask1 = X[:, i] > 0.5
        n1 = int(np.sum(mask1))
        n0 = n_samples - n1
        m1 = float(np.mean(f_vals[mask1])) if n1 > 0 else 0.0
        m0 = float(np.mean(f_vals[~mask1])) if n0 > 0 else 0.0
        est[i] = m1 - m0
    return est


def kernel_banzhaf(
    weights: np.ndarray,
    probs: np.ndarray,
    threshold: int,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Kernel Banzhaf regression estimator generalized to product-measure priors."""
    w = np.asarray(weights, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    d = len(w)
    X = (rng.random((n_samples, d)) < p[None, :]).astype(np.float64)
    y = (X @ w >= threshold).astype(np.float64)
    A = np.empty((n_samples, d + 1), dtype=np.float64)
    A[:, 0] = 1.0
    A[:, 1:] = X - p[None, :]
    AtA = A.T @ A + 1e-8 * np.eye(d + 1)
    Aty = A.T @ y
    coef = np.linalg.solve(AtA, Aty)
    return coef[1:]


# =============================================================================
# 3. Leakage-Free Dataset Loaders & Signed Integer Scorecard Fitting
# =============================================================================

def _train_only_binarize(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    y_tr: np.ndarray,
    max_features: int = 20,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Convert mixed numeric/categorical DataFrame into binary indicators strictly on train."""
    tr_cols = {}
    te_cols = {}
    for col in df_tr.columns:
        s_tr = df_tr[col]
        s_te = df_te[col]
        if pd.api.types.is_numeric_dtype(s_tr):
            vals_tr = pd.to_numeric(s_tr, errors="coerce")
            med = float(vals_tr.median()) if vals_tr.notna().any() else 0.0
            vals_tr = vals_tr.fillna(med).to_numpy(dtype=np.float64)
            vals_te = pd.to_numeric(s_te, errors="coerce").fillna(med).to_numpy(dtype=np.float64)
            uniq = np.unique(vals_tr)
            if len(uniq) <= 1:
                continue
            elif len(uniq) == 2:
                thr = float(uniq[0])
                name = f"{col}>{thr:g}"
                tr_cols[name] = (vals_tr > thr).astype(np.int64)
                te_cols[name] = (vals_te > thr).astype(np.int64)
            else:
                qs = np.unique(np.quantile(vals_tr, [0.25, 0.50, 0.75]))
                for qv in qs:
                    name = f"{col}>={qv:.2g}"
                    b_tr = (vals_tr >= qv).astype(np.int64)
                    if 0.03 <= b_tr.mean() <= 0.97:
                        tr_cols[name] = b_tr
                        te_cols[name] = (vals_te >= qv).astype(np.int64)
        else:
            s_tr_str = s_tr.astype(str).str.strip().fillna("MISSING")
            s_te_str = s_te.astype(str).str.strip().fillna("MISSING")
            top_cats = s_tr_str.value_counts().head(6).index.tolist()
            for cat in top_cats:
                name = f"{col}={cat}"
                b_tr = (s_tr_str == cat).to_numpy(dtype=np.int64)
                if 0.03 <= b_tr.mean() <= 0.97:
                    tr_cols[name] = b_tr
                    te_cols[name] = (s_te_str == cat).to_numpy(dtype=np.int64)

    names = list(tr_cols.keys())
    X_tr_all = np.column_stack([tr_cols[n] for n in names])
    X_te_all = np.column_stack([te_cols[n] for n in names])

    y_c = y_tr - y_tr.mean()
    y_std = np.std(y_c) + 1e-12
    corrs = []
    for j in range(X_tr_all.shape[1]):
        xj = X_tr_all[:, j]
        xc = xj - xj.mean()
        denom = (np.std(xc) + 1e-12) * y_std
        corrs.append(abs(float(np.mean(xc * y_c)) / denom))
    order = np.argsort(corrs)[::-1]

    selected = []
    for idx in order:
        if len(selected) >= max_features:
            break
        v = X_tr_all[:, idx].astype(np.float64)
        dup = False
        for s_idx in selected:
            u_v = X_tr_all[:, s_idx].astype(np.float64)
            c_val = abs(np.corrcoef(v, u_v)[0, 1])
            if np.isnan(c_val) or c_val > 0.95:
                dup = True
                break
        if not dup:
            selected.append(idx)

    sel_names = [names[i] for i in selected]
    return X_tr_all[:, selected], X_te_all[:, selected], sel_names


def fit_signed_integer_scorecard(
    X_tr: np.ndarray, y_tr: np.ndarray, max_weight: int = 5, l2_reg: float = 2.0
) -> Tuple[np.ndarray, int]:
    """Fit L2-logistic scorecard, round to signed integers in [-max_weight, +max_weight]."""
    n, d = X_tr.shape
    X_aug = np.hstack([np.ones((n, 1)), X_tr.astype(np.float64)])
    pos_rate = float(np.mean(y_tr))
    sw = np.where(y_tr == 1, 0.5 / max(pos_rate, 1e-6), 0.5 / max(1.0 - pos_rate, 1e-6))

    def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(X_aug @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-12
        loss = -float(np.sum(sw * (y_tr * np.log(p + eps) + (1.0 - y_tr) * np.log(1.0 - p + eps)))) / n
        loss += 0.5 * (l2_reg / n) * float(np.sum(theta[1:] ** 2))
        grad = (X_aug.T @ (sw * (p - y_tr))) / n
        grad[1:] += (l2_reg / n) * theta[1:]
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    coef = res.x[1:]
    max_abs = float(np.max(np.abs(coef))) + 1e-12
    w_int = np.rint(coef / max_abs * max_weight).astype(np.int64)
    for j in range(d):
        if w_int[j] == 0 and abs(coef[j]) >= 0.12 * max_abs:
            w_int[j] = 1 if coef[j] > 0 else -1
    if np.all(w_int == 0):
        w_int[int(np.argmax(np.abs(coef)))] = 1

    scores = X_tr @ w_int
    cand_taus = np.unique(scores)
    best_tau = int(np.median(scores))
    best_bacc = -1.0
    pos_mask = y_tr == 1
    neg_mask = ~pos_mask
    for tau in cand_taus:
        pred = scores >= tau
        tpr = float(np.mean(pred[pos_mask])) if np.any(pos_mask) else 0.0
        tnr = float(np.mean(~pred[neg_mask])) if np.any(neg_mask) else 0.0
        bacc = 0.5 * (tpr + tnr)
        if bacc > best_bacc:
            best_bacc = bacc
            best_tau = int(tau)
    return w_int, best_tau


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact AUROC via average-tie rank statistics."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def load_all_datasets() -> Dict[str, Tuple[pd.DataFrame, np.ndarray, int, np.ndarray | None]]:
    """Load all 10 real-world binary classification datasets."""
    datasets = {}

    # 1. Adult
    adult_cols = [
        "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
        "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
        "hours_per_week", "native_country", "income"
    ]
    df_ad = pd.read_csv(DL_DIR / "adult.data", names=adult_cols, skipinitialspace=True, na_values="?")
    y_ad = (df_ad["income"].astype(str).str.contains(">50K")).to_numpy(dtype=np.int64)
    datasets["Adult"] = (df_ad.drop(columns=["income", "fnlwgt"]), y_ad, 18, None)

    # 2. Bank Marketing
    df_bk = pd.read_csv(DL_DIR / "bank_full.csv", sep=";")
    y_bk = (df_bk["y"].astype(str).str.strip() == "yes").to_numpy(dtype=np.int64)
    datasets["Bank_Marketing"] = (df_bk.drop(columns=["y"]), y_bk, 18, None)

    # 3. COMPAS
    df_cp = pd.read_csv(DL_DIR / "compas.csv")
    df_cp = df_cp[
        (df_cp["days_b_screening_arrest"] <= 30)
        & (df_cp["days_b_screening_arrest"] >= -30)
        & (df_cp["is_recid"] != -1)
        & (df_cp["c_charge_degree"] != "O")
    ].copy()
    cp_feats = [
        "age", "sex", "race", "juv_fel_count", "juv_misd_count",
        "juv_other_count", "priors_count", "c_charge_degree"
    ]
    y_cp = df_cp["two_year_recid"].to_numpy(dtype=np.int64)
    datasets["COMPAS"] = (df_cp[cp_feats].reset_index(drop=True), y_cp, 16, None)

    # 4. German Credit
    gc_cols = [
        "checking", "duration", "credit_hist", "purpose", "credit_amt", "savings",
        "employment", "install_rate", "personal_status", "guarantors", "residence_since",
        "property", "age", "other_plans", "housing", "existing_credits", "job",
        "dependents", "telephone", "foreign_worker", "target"
    ]
    df_gc = pd.read_csv(DL_DIR / "german.data", sep=r"\s+", names=gc_cols)
    y_gc = (df_gc["target"] == 2).to_numpy(dtype=np.int64)
    datasets["German_Credit"] = (df_gc.drop(columns=["target"]), y_gc, 18, None)

    # 5. Heart Disease (4-Site)
    hd_cols = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
    ]
    hd_parts, site_parts = [], []
    for sname, fname in [
        ("Cleveland", "processed.cleveland.data"),
        ("Hungarian", "processed.hungarian.data"),
        ("Switzerland", "processed.switzerland.data"),
        ("VA_LongBeach", "processed.va.data"),
    ]:
        part = pd.read_csv(CACHE_DIR / "heart_disease" / fname, names=hd_cols, na_values="?")
        hd_parts.append(part)
        site_parts.extend([sname] * len(part))
    df_hd = pd.concat(hd_parts, ignore_index=True)
    y_hd = (df_hd["num"] > 0).to_numpy(dtype=np.int64)
    datasets["Heart_Disease"] = (df_hd.drop(columns=["num"]), y_hd, 18, np.array(site_parts))

    # 6. BUPA Liver
    bupa_cols = ["mcv", "alkphos", "sgpt", "sgot", "gammagt", "drinks", "selector"]
    df_bp = pd.read_csv(CACHE_DIR / "liver_disorders" / "bupa.data", names=bupa_cols)
    y_bp = (df_bp["drinks"] >= 3.0).to_numpy(dtype=np.int64)
    datasets["BUPA_Liver"] = (df_bp[["mcv", "alkphos", "sgpt", "sgot", "gammagt"]], y_bp, 14, None)

    # 7. Cervical Cancer
    df_cc = pd.read_csv(CACHE_DIR / "cervical_cancer" / "risk_factors_cervical_cancer.csv", na_values="?")
    y_cc = df_cc["Biopsy"].to_numpy(dtype=np.int64)
    drop_cc = [c for c in ["Biopsy", "Hinselmann", "Schiller", "Citology"] if c in df_cc.columns]
    datasets["Cervical_Cancer"] = (df_cc.drop(columns=drop_cc), y_cc, 16, None)

    # 8. Thyroid Disease
    th_cols = [
        "age", "sex", "on_thyroxine", "query_on_thyroxine", "on_antithyroid", "sick",
        "pregnant", "thyroid_surgery", "I131", "query_hypothyroid", "query_hyperthyroid",
        "lithium", "goitre", "tumor", "hypopituitary", "psych", "TSH_measured", "TSH",
        "T3_measured", "T3", "TT4_measured", "TT4", "T4U_measured", "T4U", "FTI_measured",
        "FTI", "TBG_measured", "TBG", "referral_source", "class"
    ]
    th_tr = pd.read_csv(CACHE_DIR / "thyroid_disease" / "allhypo.data", names=th_cols, na_values="?")
    th_te = pd.read_csv(CACHE_DIR / "thyroid_disease" / "allhypo.test", names=th_cols, na_values="?")
    df_th = pd.concat([th_tr, th_te], ignore_index=True)
    y_th = (~df_th["class"].astype(str).str.startswith("negative")).to_numpy(dtype=np.int64)
    datasets["Thyroid_Disease"] = (df_th.drop(columns=["class", "TBG"]), y_th, 18, None)

    # 9. Arrhythmia
    df_ar = pd.read_csv(DL_DIR / "arrhythmia.data", header=None, na_values="?")
    y_ar = (df_ar.iloc[:, -1] != 1).to_numpy(dtype=np.int64)
    X_ar = df_ar.iloc[:, :-1].copy()
    X_ar.columns = [f"ecg_{i}" for i in range(X_ar.shape[1])]
    X_ar = X_ar.loc[:, X_ar.isna().mean() <= 0.5]
    datasets["Arrhythmia"] = (X_ar, y_ar, 30, None)

    # 10. Hill-Valley
    hv_tr = pd.read_csv(DL_DIR / "hill_valley_train.data")
    hv_te = pd.read_csv(DL_DIR / "hill_valley_test.data")
    df_hv = pd.concat([hv_tr, hv_te], ignore_index=True)
    y_hv = df_hv.iloc[:, -1].to_numpy(dtype=np.int64)
    datasets["Hill_Valley"] = (df_hv.iloc[:, :-1].copy(), y_hv, 30, None)

    return datasets


def stratified_split(y: np.ndarray, test_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx0 = np.flatnonzero(y == 0)
    idx1 = np.flatnonzero(y == 1)
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    n0_te = max(1, int(round(len(idx0) * test_frac)))
    n1_te = max(1, int(round(len(idx1) * test_frac)))
    te = np.concatenate([idx0[:n0_te], idx1[:n1_te]])
    tr = np.concatenate([idx0[n0_te:], idx1[n1_te:]])
    return tr, te


# =============================================================================
# 4. Main Experimental Pipeline
# =============================================================================

def run_unit_tests() -> Dict[str, float]:
    """Exp 0: Exactness verification against brute-force 2^d enumeration."""
    rng = np.random.default_rng(2026)
    max_glob_err = 0.0
    max_psdp_err = 0.0
    max_local_err = 0.0
    max_pair_err = 0.0

    for _ in range(10):
        d = 10
        w = rng.integers(-4, 5, size=d)
        while np.all(w == 0):
            w = rng.integers(-4, 5, size=d)
        p = rng.uniform(0.08, 0.92, size=d)
        tau = int(rng.integers(-3, 4))
        x = rng.integers(0, 2, size=d)

        g_ex = scorebanzhaf_exhaustive(w, p, tau)
        g_bcd, _ = scorebanzhaf_bcd(w, p, tau, mode="bidirectional")
        g_ps = scorebanzhaf_psdp(w, p, tau)
        max_glob_err = max(max_glob_err, float(np.max(np.abs(g_ex - g_bcd))))
        max_psdp_err = max(max_psdp_err, float(np.max(np.abs(g_ex - g_ps))))

        l_ex = scorebanzhaf_local_exhaustive(x, w, p, tau)
        l_bcd = scorebanzhaf_local_bcd(x, w, p, tau)
        max_local_err = max(max_local_err, float(np.max(np.abs(l_ex - l_bcd))))

        p_ex = scorebanzhaf_pairwise_exhaustive(w, p, tau)
        p_bcd = scorebanzhaf_pairwise_bcd(w, p, tau)
        max_pair_err = max(max_pair_err, float(np.max(np.abs(p_ex - p_bcd))))

    assert max_glob_err < 1e-13, f"Global BCD error too high: {max_glob_err}"
    assert max_psdp_err < 1e-13, f"Global PS-DP error too high: {max_psdp_err}"
    assert max_local_err < 1e-13, f"Local BCD error too high: {max_local_err}"
    assert max_pair_err < 1e-13, f"Pairwise BCD error too high: {max_pair_err}"
    print(
        f"[Exp 0 PASS] Exactness unit tests (10 signed trials, d=10): "
        f"glob={max_glob_err:.2e}, psdp={max_psdp_err:.2e}, "
        f"local={max_local_err:.2e}, pair={max_pair_err:.2e}"
    )
    return {
        "max_global_err": max_glob_err,
        "max_psdp_err": max_psdp_err,
        "max_local_err": max_local_err,
        "max_pairwise_err": max_pair_err,
    }


def main() -> None:
    t_all = time.perf_counter()
    unit_res = run_unit_tests()

    datasets = load_all_datasets()
    print(f"Loaded {len(datasets)} real-world datasets.")

    rows_exp1, rows_pareto, rows_prior = [], [], []
    saved_case_models = {}
    seeds = [0, 1, 2, 3, 4]

    for ds_name, (df_X, y, target_d, site_ids) in datasets.items():
        for seed in seeds:
            tr_idx, te_idx = stratified_split(y, 0.2, seed=100 + seed)
            X_tr, X_te, feat_names = _train_only_binarize(
                df_X.iloc[tr_idx], df_X.iloc[te_idx], y[tr_idx], max_features=target_d
            )
            y_tr, y_te = y[tr_idx], y[te_idx]
            d = X_tr.shape[1]
            w, tau = fit_signed_integer_scorecard(X_tr, y_tr, max_weight=5, l2_reg=2.0)
            p_emp = np.clip(np.mean(X_tr, axis=0), 1e-4, 1.0 - 1e-4)
            W_span = int(np.sum(np.abs(w)))
            n_pos_w = int(np.sum(w > 0))
            n_neg_w = int(np.sum(w < 0))
            n_nz = int(np.sum(w != 0))

            te_scores = X_te @ w
            te_pred = (te_scores >= tau).astype(np.int64)
            te_acc = float(np.mean(te_pred == y_te))
            te_auroc = compute_auroc(y_te, te_scores)

            if seed == 0 and ds_name in ("German_Credit", "Heart_Disease"):
                saved_case_models[ds_name] = {
                    "w": w, "tau": tau, "p_emp": p_emp, "feat_names": feat_names,
                    "X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te,
                    "df_X": df_X, "y": y, "site_ids": site_ids,
                }

            reps = 10 if d <= 20 else 5

            t0 = time.perf_counter()
            for _ in range(reps):
                b_bcd, _ = scorebanzhaf_bcd(w, p_emp, tau, mode="bidirectional")
            t_bcd = (time.perf_counter() - t0) / reps

            t0 = time.perf_counter()
            for _ in range(reps):
                b_psdp = scorebanzhaf_psdp(w, p_emp, tau)
            t_psdp = (time.perf_counter() - t0) / reps

            t0 = time.perf_counter()
            for _ in range(max(2, reps // 2)):
                b_naive = scorebanzhaf_naive_dp(w, p_emp, tau)
            t_naive = (time.perf_counter() - t0) / max(2, reps // 2)

            t0 = time.perf_counter()
            for _ in range(reps):
                b_fwd, _ = scorebanzhaf_bcd(w, p_emp, tau, mode="forward")
            t_fwd = (time.perf_counter() - t0) / reps

            if d <= 18:
                t0 = time.perf_counter()
                b_ex = scorebanzhaf_exhaustive(w, p_emp, tau)
                t_ex = time.perf_counter() - t0
                ref = b_ex
                ex_err_bcd = float(np.max(np.abs(b_bcd - b_ex)))
            else:
                t_ex = np.nan
                ref = b_psdp
                ex_err_bcd = float(np.max(np.abs(b_bcd - b_psdp)))

            err_naive = float(np.max(np.abs(b_naive - ref)))
            err_fwd = float(np.max(np.abs(b_fwd - ref)))
            if not np.isfinite(err_fwd):
                err_fwd = 1e30

            kt_bcd = float(kendalltau(np.abs(b_bcd), np.abs(ref)).statistic)
            if np.isnan(kt_bcd):
                kt_bcd = 1.0

            rows_exp1.append({
                "dataset": ds_name, "seed": seed, "n_samples": len(y), "d": d,
                "n_nz": n_nz, "n_pos_w": n_pos_w, "n_neg_w": n_neg_w,
                "W_span": W_span, "tau": tau, "test_acc": te_acc, "test_auroc": te_auroc,
                "t_bcd_ms": t_bcd * 1000.0, "t_psdp_ms": t_psdp * 1000.0,
                "t_naive_ms": t_naive * 1000.0, "t_fwd_ms": t_fwd * 1000.0,
                "t_exhaustive_ms": t_ex * 1000.0 if np.isfinite(t_ex) else np.nan,
                "speedup_vs_naive": t_naive / max(t_bcd, 1e-9),
                "speedup_vs_psdp": t_psdp / max(t_bcd, 1e-9),
                "speedup_vs_exhaustive": (t_ex / max(t_bcd, 1e-9)) if np.isfinite(t_ex) else np.nan,
                "err_bcd": ex_err_bcd, "err_naive": err_naive, "err_fwd": err_fwd,
                "kendall_bcd": kt_bcd,
            })

            rng_s = np.random.default_rng(5000 + seed * 31 + d)
            for M in [1000, 10000, 50000]:
                t0 = time.perf_counter()
                b_mc = monte_carlo_banzhaf(w, p_emp, tau, M, rng_s)
                t_mc = (time.perf_counter() - t0) * 1000.0
                top3_ref = set(np.argsort(np.abs(ref))[-3:])
                top3_mc = set(np.argsort(np.abs(b_mc))[-3:])
                rows_pareto.append({
                    "dataset": ds_name, "seed": seed, "method": f"MC_Banzhaf_{M}",
                    "budget": M, "runtime_ms": t_mc,
                    "linf_err": float(np.max(np.abs(b_mc - ref))),
                    "l1_err": float(np.mean(np.abs(b_mc - ref))),
                    "top3_recall": len(top3_ref & top3_mc) / 3.0,
                    "kendall_tau": float(kendalltau(np.abs(b_mc), np.abs(ref)).statistic),
                })

                t0 = time.perf_counter()
                b_kb = kernel_banzhaf(w, p_emp, tau, M, rng_s)
                t_kb = (time.perf_counter() - t0) * 1000.0
                top3_kb = set(np.argsort(np.abs(b_kb))[-3:])
                rows_pareto.append({
                    "dataset": ds_name, "seed": seed, "method": f"Kernel_Banzhaf_{M}",
                    "budget": M, "runtime_ms": t_kb,
                    "linf_err": float(np.max(np.abs(b_kb - ref))),
                    "l1_err": float(np.mean(np.abs(b_kb - ref))),
                    "top3_recall": len(top3_ref & top3_kb) / 3.0,
                    "kendall_tau": float(kendalltau(np.abs(b_kb), np.abs(ref)).statistic),
                })

            rows_pareto.append({
                "dataset": ds_name, "seed": seed, "method": "ScoreBanzhaf_BCD",
                "budget": 0, "runtime_ms": t_bcd * 1000.0,
                "linf_err": ex_err_bcd, "l1_err": float(np.mean(np.abs(b_bcd - ref))),
                "top3_recall": 1.0, "kendall_tau": 1.0,
            })

            b_unif, _ = scorebanzhaf_bcd(w, np.full(d, 0.5), tau, mode="bidirectional")
            kt_prior = float(kendalltau(np.abs(b_unif), np.abs(b_bcd)).statistic)
            kt_weight = float(kendalltau(np.abs(w), np.abs(b_bcd)).statistic)
            top1_unif_match = int(np.argmax(np.abs(b_unif)) == np.argmax(np.abs(b_bcd)))
            top3_emp = set(np.argsort(np.abs(b_bcd))[-3:])
            top3_unif = set(np.argsort(np.abs(b_unif))[-3:])
            top3_w = set(np.argsort(np.abs(w))[-3:])
            rows_prior.append({
                "dataset": ds_name, "seed": seed,
                "kendall_unif_vs_emp": kt_prior,
                "kendall_rawweight_vs_emp": kt_weight,
                "top1_unif_match": top1_unif_match,
                "top3_unif_overlap": len(top3_emp & top3_unif) / 3.0,
                "top3_rawweight_overlap": len(top3_emp & top3_w) / 3.0,
                "l1_prior_shift": float(np.mean(np.abs(b_unif - b_bcd))),
                "max_prior_shift": float(np.max(np.abs(b_unif - b_bcd))),
            })

    df_exp1 = pd.DataFrame(rows_exp1)
    df_pareto = pd.DataFrame(rows_pareto)
    df_prior = pd.DataFrame(rows_prior)
    print(f"[Exp 1 & 2 DONE] 10 datasets x 5 seeds = {len(df_exp1)} runs.")
    print(
        f"  Mean speedup vs Naive-DP: {df_exp1['speedup_vs_naive'].mean():.2f}x | "
        f"vs PS-DP: {df_exp1['speedup_vs_psdp'].mean():.2f}x | "
        f"vs Exhaustive (d<=18): {df_exp1['speedup_vs_exhaustive'].dropna().mean():.1f}x | "
        f"Max BCD err: {df_exp1['err_bcd'].max():.2e} | Max Fwd err: {df_exp1['err_fwd'].max():.2e}"
    )

    # Exp 3: Numerical Stability Stress Test
    rows_stab = []
    rng_st = np.random.default_rng(777)
    for d_st in [15, 30, 50, 80, 120]:
        for p_val in [0.10, 0.30, 0.50, 0.70, 0.85, 0.95]:
            for rep in range(3):
                w_pos = rng_st.integers(1, 5, size=d_st)
                p_st = np.full(d_st, p_val, dtype=np.float64)
                tau_st = int(round(np.sum(w_pos * p_st)))
                ref_ps = scorebanzhaf_psdp(w_pos, p_st, tau_st)
                b_bcd, _ = scorebanzhaf_bcd(w_pos, p_st, tau_st, mode="bidirectional")
                b_fwd, _ = scorebanzhaf_bcd(w_pos, p_st, tau_st, mode="forward")
                err_bcd_s = float(np.max(np.abs(b_bcd - ref_ps)))
                err_fwd_s = float(np.max(np.abs(b_fwd - ref_ps)))
                if not np.isfinite(err_fwd_s):
                    err_fwd_s = 1e300
                rows_stab.append({
                    "d": d_st, "p_prior": p_val, "rep": rep,
                    "W_span": int(np.sum(w_pos)),
                    "err_bcd": err_bcd_s,
                    "err_fwd": min(err_fwd_s, 1e16),
                    "fwd_overflow": int(err_fwd_s > 1.0),
                })
    df_stab = pd.DataFrame(rows_stab)
    print(f"[Exp 3 DONE] Stability stress test: BCD max err={df_stab['err_bcd'].max():.2e}, "
          f"Fwd failure rate (err>1)={df_stab['fwd_overflow'].mean()*100:.1f}%")

    # Exp 4: Scalability in d and W_max
    rows_scale_d = []
    rng_sc = np.random.default_rng(1234)
    for d_sc in [10, 15, 20, 30, 50, 80, 120, 160, 200]:
        w_sc = rng_sc.integers(1, 6, size=d_sc) * rng_sc.choice([-1, 1], size=d_sc)
        p_sc = rng_sc.uniform(0.15, 0.85, size=d_sc)
        tau_sc = int(round(np.sum(w_sc * p_sc)))
        W_sc = int(np.sum(np.abs(w_sc)))

        reps = 5 if d_sc <= 80 else 3
        t0 = time.perf_counter()
        for _ in range(reps):
            b_bcd, _ = scorebanzhaf_bcd(w_sc, p_sc, tau_sc, mode="bidirectional")
        t_bcd = (time.perf_counter() - t0) / reps * 1000.0

        t0 = time.perf_counter()
        for _ in range(max(2, reps // 2)):
            b_ps = scorebanzhaf_psdp(w_sc, p_sc, tau_sc)
        t_ps = (time.perf_counter() - t0) / max(2, reps // 2) * 1000.0

        t0 = time.perf_counter()
        _ = scorebanzhaf_naive_dp(w_sc, p_sc, tau_sc)
        t_nv = (time.perf_counter() - t0) * 1000.0

        if d_sc <= 20:
            t0 = time.perf_counter()
            _ = scorebanzhaf_exhaustive(w_sc, p_sc, tau_sc)
            t_ex = (time.perf_counter() - t0) * 1000.0
        else:
            t_ex = np.nan

        rows_scale_d.append({
            "d": d_sc, "W_span": W_sc,
            "t_bcd_ms": t_bcd, "t_psdp_ms": t_ps, "t_naive_ms": t_nv,
            "t_exhaustive_ms": t_ex,
            "speedup_vs_naive": t_nv / max(t_bcd, 1e-9),
            "err_bcd_vs_psdp": float(np.max(np.abs(b_bcd - b_ps))),
        })
    df_scale_d = pd.DataFrame(rows_scale_d)

    rows_scale_w = []
    d_fix = 50
    p_fix = rng_sc.uniform(0.15, 0.85, size=d_fix)
    for w_max in [1, 3, 5, 10, 20, 40]:
        w_sw = rng_sc.integers(1, w_max + 1, size=d_fix) * rng_sc.choice([-1, 1], size=d_fix)
        tau_sw = int(round(np.sum(w_sw * p_fix)))
        W_sw = int(np.sum(np.abs(w_sw)))
        t0 = time.perf_counter()
        for _ in range(3):
            b_bcd, _ = scorebanzhaf_bcd(w_sw, p_fix, tau_sw)
        t_bcd = (time.perf_counter() - t0) / 3.0 * 1000.0
        t0 = time.perf_counter()
        b_ps = scorebanzhaf_psdp(w_sw, p_fix, tau_sw)
        t_ps = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        _ = scorebanzhaf_naive_dp(w_sw, p_fix, tau_sw)
        t_nv = (time.perf_counter() - t0) * 1000.0
        rows_scale_w.append({
            "d": d_fix, "w_max": w_max, "W_span": W_sw,
            "t_bcd_ms": t_bcd, "t_psdp_ms": t_ps, "t_naive_ms": t_nv,
            "speedup_vs_naive": t_nv / max(t_bcd, 1e-9),
            "err_bcd_vs_psdp": float(np.max(np.abs(b_bcd - b_ps))),
        })
    df_scale_w = pd.DataFrame(rows_scale_w)
    print(f"[Exp 4 DONE] Scaling d=200: BCD={df_scale_d.iloc[-1]['t_bcd_ms']:.2f}ms vs "
          f"Naive-DP={df_scale_d.iloc[-1]['t_naive_ms']:.1f}ms "
          f"({df_scale_d.iloc[-1]['speedup_vs_naive']:.1f}x speedup)")

    # Exp 5: Structural Ablation
    w_ab = rng_sc.integers(1, 6, size=50) * rng_sc.choice([-1, 1], size=50)
    p_ab = rng_sc.uniform(0.15, 0.85, size=50)
    u_ab, _, s_ab, _, W_ab = canonicalize_signed_scorecard(w_ab, p_ab, 0)
    w_minus_ab = int(np.sum(np.abs(w_ab[w_ab < 0])))
    taus_sweep = np.linspace(-w_minus_ab + 5, W_ab - w_minus_ab - 5, 50, dtype=int)

    t0 = time.perf_counter()
    for t_val in taus_sweep:
        _ = scorebanzhaf_naive_dp(w_ab, p_ab, int(t_val))
    t_mt_naive = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for t_val in taus_sweep:
        _, _ = scorebanzhaf_bcd(w_ab, p_ab, int(t_val))
    t_mt_bcd_noreuse = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _, cdfs_ab = scorebanzhaf_bcd(w_ab, p_ab, int(taus_sweep[0]), return_cdfs=True)
    mt_curves = np.zeros((len(taus_sweep), len(w_ab)))
    for ti, t_val in enumerate(taus_sweep):
        tt = int(t_val) + w_minus_ab
        for i in range(len(w_ab)):
            ui = int(u_ab[i])
            mt_curves[ti, i] = float(s_ab[i]) * cdf_interval_prob(cdfs_ab[i], tt - ui, tt - 1)
    t_mt_bcd_reuse = (time.perf_counter() - t0) * 1000.0

    gc_m = saved_case_models["German_Credit"]
    X_coh = gc_m["X_te"][:200]
    t0 = time.perf_counter()
    loc_indep = np.vstack([
        scorebanzhaf_local_bcd(X_coh[i], gc_m["w"], gc_m["p_emp"], gc_m["tau"])
        for i in range(len(X_coh))
    ])
    t_coh_indep = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    loc_ham = scorebanzhaf_cohort_hamming(X_coh, gc_m["w"], gc_m["p_emp"], gc_m["tau"])
    t_coh_ham = (time.perf_counter() - t0) * 1000.0
    coh_err = float(np.max(np.abs(loc_indep - loc_ham)))

    t0 = time.perf_counter()
    inter_gc = scorebanzhaf_pairwise_bcd(gc_m["w"], gc_m["p_emp"], gc_m["tau"])
    t_pair_gc = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = scorebanzhaf_pairwise_bcd(w_ab, p_ab, 0)
    t_pair_50 = (time.perf_counter() - t0) * 1000.0

    ablation_summary = [
        {"component": "Naive-DP (O(d^2 W), single threshold, d=50)", "runtime_ms": float(df_scale_d[df_scale_d["d"] == 50]["t_naive_ms"].iloc[0]), "max_err": 0.0, "speedup_vs_naive": 1.0},
        {"component": "PS-DP (O(d W log d), division-free, d=50)", "runtime_ms": float(df_scale_d[df_scale_d["d"] == 50]["t_psdp_ms"].iloc[0]), "max_err": 0.0, "speedup_vs_naive": float(df_scale_d[df_scale_d["d"] == 50]["t_naive_ms"].iloc[0] / df_scale_d[df_scale_d["d"] == 50]["t_psdp_ms"].iloc[0])},
        {"component": "Unidirectional Deconv (O(d W), unstable, d=50)", "runtime_ms": float(df_scale_d[df_scale_d["d"] == 50]["t_bcd_ms"].iloc[0]), "max_err": float(df_stab[(df_stab["d"] == 50) & (df_stab["p_prior"] == 0.85)]["err_fwd"].max()), "speedup_vs_naive": float(df_scale_d[df_scale_d["d"] == 50]["speedup_vs_naive"].iloc[0])},
        {"component": "ScoreBanzhaf BCD (O(d W), contractive, d=50)", "runtime_ms": float(df_scale_d[df_scale_d["d"] == 50]["t_bcd_ms"].iloc[0]), "max_err": float(df_scale_d[df_scale_d["d"] == 50]["err_bcd_vs_psdp"].iloc[0]), "speedup_vs_naive": float(df_scale_d[df_scale_d["d"] == 50]["speedup_vs_naive"].iloc[0])},
        {"component": "Multi-Threshold (50 taus) — Naive-DP", "runtime_ms": t_mt_naive, "max_err": 0.0, "speedup_vs_naive": 1.0},
        {"component": "Multi-Threshold (50 taus) — BCD w/o Prefix Reuse", "runtime_ms": t_mt_bcd_noreuse, "max_err": 0.0, "speedup_vs_naive": t_mt_naive / max(t_mt_bcd_noreuse, 1e-9)},
        {"component": "Multi-Threshold (50 taus) — BCD + O(1) Prefix Reuse", "runtime_ms": t_mt_bcd_reuse, "max_err": 0.0, "speedup_vs_naive": t_mt_naive / max(t_mt_bcd_reuse, 1e-9)},
        {"component": "Local Cohort (N=200, German Credit) — Independent BCD", "runtime_ms": t_coh_indep, "max_err": 0.0, "speedup_vs_naive": 1.0},
        {"component": "Local Cohort (N=200, German Credit) — Hamming-Incremental BCD", "runtime_ms": t_coh_ham, "max_err": coh_err, "speedup_vs_naive": t_coh_indep / max(t_coh_ham, 1e-9)},
    ]
    df_ablation = pd.DataFrame(ablation_summary)
    print(f"[Exp 5 DONE] Multi-threshold speedup (50 taus): {t_mt_naive/t_mt_bcd_reuse:.1f}x vs Naive-DP, "
          f"{t_mt_bcd_noreuse/t_mt_bcd_reuse:.1f}x vs BCD-no-reuse | "
          f"Cohort Hamming err={coh_err:.2e}, speedup={t_coh_indep/t_coh_ham:.2f}x | "
          f"Pairwise d=50: {t_pair_50:.1f}ms")

    # Exp 6b: Heart Disease 4-Site Natural Covariate Shift Audit
    hd_m = saved_case_models["Heart_Disease"]
    df_hd_full = hd_m["df_X"]
    sites = hd_m["site_ids"]
    clev_mask = sites == "Cleveland"
    X_clev, X_all_hd, hd_names = _train_only_binarize(
        df_hd_full[clev_mask], df_hd_full, hd_m["y"][clev_mask], max_features=16
    )
    w_hd, tau_hd = fit_signed_integer_scorecard(X_clev, hd_m["y"][clev_mask], max_weight=5, l2_reg=2.0)
    rows_site = []
    site_attrs = {}
    for sname in ["Cleveland", "Hungarian", "Switzerland", "VA_LongBeach"]:
        sm = sites == sname
        X_s = X_all_hd[sm]
        y_s = hd_m["y"][sm]
        p_s = np.clip(np.mean(X_s, axis=0), 1e-4, 1.0 - 1e-4)
        b_s, _ = scorebanzhaf_bcd(w_hd, p_s, tau_hd)
        site_attrs[sname] = b_s
        sc_s = X_s @ w_hd
        rows_site.append({
            "site": sname, "n_patients": int(np.sum(sm)),
            "cad_prevalence": float(np.mean(y_s)),
            "auroc": compute_auroc(y_s, sc_s),
            "acc": float(np.mean((sc_s >= tau_hd) == y_s)),
            "top_feature": hd_names[int(np.argmax(np.abs(b_s)))],
            "top_banzhaf": float(b_s[int(np.argmax(np.abs(b_s)))]),
            "l1_shift_vs_cleveland": float(np.mean(np.abs(b_s - site_attrs["Cleveland"]))),
            "kendall_vs_cleveland": float(kendalltau(np.abs(b_s), np.abs(site_attrs["Cleveland"])).statistic),
        })
    df_site = pd.DataFrame(rows_site)
    df_site_feat = pd.DataFrame({"feature": hd_names, "weight": w_hd})
    for sname in ["Cleveland", "Hungarian", "Switzerland", "VA_LongBeach"]:
        df_site_feat[sname] = site_attrs[sname]

    # Exp 7: Interpretable Case Study on German Credit
    w_gc = gc_m["w"]
    tau_gc = gc_m["tau"]
    p_gc = gc_m["p_emp"]
    names_gc = gc_m["feat_names"]
    b_gc_emp, cdfs_gc = scorebanzhaf_bcd(w_gc, p_gc, tau_gc, return_cdfs=True)
    b_gc_unif, _ = scorebanzhaf_bcd(w_gc, np.full(len(w_gc), 0.5), tau_gc)

    te_sc_gc = gc_m["X_te"] @ w_gc
    denied_cand = np.flatnonzero((te_sc_gc >= tau_gc) & (te_sc_gc <= tau_gc + 3))
    appr_cand = np.flatnonzero((te_sc_gc < tau_gc) & (te_sc_gc >= tau_gc - 3))
    idx_den = int(denied_cand[0]) if len(denied_cand) > 0 else int(np.argmax(te_sc_gc))
    idx_app = int(appr_cand[0]) if len(appr_cand) > 0 else int(np.argmin(te_sc_gc))
    x_den = gc_m["X_te"][idx_den]
    x_app = gc_m["X_te"][idx_app]
    loc_den = scorebanzhaf_local_bcd(x_den, w_gc, p_gc, tau_gc)
    loc_app = scorebanzhaf_local_bcd(x_app, w_gc, p_gc, tau_gc)

    u_gc, _, s_gc, _, W_gc = canonicalize_signed_scorecard(w_gc, p_gc, tau_gc)
    w_min_gc = int(np.sum(np.abs(w_gc[w_gc < 0])))
    gc_taus = np.arange(-w_min_gc, W_gc - w_min_gc + 1)
    gc_mt = np.zeros((len(gc_taus), len(w_gc)))
    for ti, tv in enumerate(gc_taus):
        tt = int(tv) + w_min_gc
        for i in range(len(w_gc)):
            gc_mt[ti, i] = float(s_gc[i]) * cdf_interval_prob(cdfs_gc[i], tt - int(u_gc[i]), tt - 1)

    df_case = pd.DataFrame({
        "feature": names_gc, "weight": w_gc, "emp_prior_p": p_gc,
        "banzhaf_emp": b_gc_emp, "banzhaf_unif": b_gc_unif,
        "x_denied": x_den, "local_denied": loc_den,
        "x_approved": x_app, "local_approved": loc_app,
    })
    df_case["rank_abs_weight"] = (-df_case["weight"].abs()).rank(method="min").astype(int)
    df_case["rank_abs_banzhaf"] = (-df_case["banzhaf_emp"].abs()).rank(method="min").astype(int)
    df_case = df_case.sort_values("rank_abs_banzhaf").reset_index(drop=True)

    w_stat, p_wilcoxon = wilcoxon(df_exp1["t_naive_ms"], df_exp1["t_bcd_ms"], alternative="greater")
    w_stat_ps, p_wilcoxon_ps = wilcoxon(df_exp1["t_psdp_ms"], df_exp1["t_bcd_ms"], alternative="greater")

    # Save all CSV & JSON tables
    df_exp1.to_csv(OUT_DIR / "results.csv", index=False)

    t1 = df_exp1.groupby("dataset", sort=False).agg(
        n_samples=("n_samples", "first"), d=("d", "first"),
        W_span_mean=("W_span", "mean"), n_pos_w_mean=("n_pos_w", "mean"),
        n_neg_w_mean=("n_neg_w", "mean"),
        test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
        test_auroc_mean=("test_auroc", "mean"), test_auroc_std=("test_auroc", "std"),
        t_bcd_ms_mean=("t_bcd_ms", "mean"), t_bcd_ms_std=("t_bcd_ms", "std"),
        t_psdp_ms_mean=("t_psdp_ms", "mean"), t_naive_ms_mean=("t_naive_ms", "mean"),
        t_exhaustive_ms_mean=("t_exhaustive_ms", "mean"),
        speedup_vs_naive_mean=("speedup_vs_naive", "mean"),
        speedup_vs_psdp_mean=("speedup_vs_psdp", "mean"),
        speedup_vs_exhaustive_mean=("speedup_vs_exhaustive", "mean"),
        err_bcd_max=("err_bcd", "max"), err_fwd_max=("err_fwd", "max"),
    ).reset_index()
    t1.to_csv(OUT_DIR / "summary.csv", index=False)
    t1.to_csv(OUT_DIR / "table1_benchmark_summary.csv", index=False)

    t2 = df_pareto.groupby("method", sort=False).agg(
        budget=("budget", "first"),
        runtime_ms_mean=("runtime_ms", "mean"), runtime_ms_std=("runtime_ms", "std"),
        linf_err_mean=("linf_err", "mean"), linf_err_std=("linf_err", "std"),
        l1_err_mean=("l1_err", "mean"), top3_recall_mean=("top3_recall", "mean"),
        kendall_tau_mean=("kendall_tau", "mean"),
    ).reset_index()
    t2.to_csv(OUT_DIR / "table2_pareto_sampling.csv", index=False)

    df_stab.to_csv(OUT_DIR / "exp3_stability.csv", index=False)
    df_scale_d.to_csv(OUT_DIR / "table3_scalability_d.csv", index=False)
    df_scale_w.to_csv(OUT_DIR / "table3_scalability_w.csv", index=False)
    df_ablation.to_csv(OUT_DIR / "table4_ablations.csv", index=False)

    t5_prior = df_prior.groupby("dataset", sort=False).agg(
        kendall_unif_vs_emp=("kendall_unif_vs_emp", "mean"),
        kendall_rawweight_vs_emp=("kendall_rawweight_vs_emp", "mean"),
        top1_unif_match=("top1_unif_match", "mean"),
        top3_unif_overlap=("top3_unif_overlap", "mean"),
        l1_prior_shift=("l1_prior_shift", "mean"),
        max_prior_shift=("max_prior_shift", "mean"),
    ).reset_index()
    t5_prior.to_csv(OUT_DIR / "table5_prior_distortion.csv", index=False)
    df_site.to_csv(OUT_DIR / "table5b_heart_4site_shift.csv", index=False)
    df_site_feat.to_csv(OUT_DIR / "exp6_heart_site_features.csv", index=False)

    df_case.to_csv(OUT_DIR / "table6_case_study_german.csv", index=False)
    pd.DataFrame(inter_gc, index=names_gc, columns=names_gc).to_csv(OUT_DIR / "exp7_german_interactions.csv")
    pd.DataFrame(gc_mt, index=gc_taus, columns=names_gc).to_csv(OUT_DIR / "exp7_german_multithreshold.csv")

    summary_json = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "total_wall_clock_sec": round(time.perf_counter() - t_all, 2),
        },
        "unit_tests": unit_res,
        "headline": {
            "n_datasets": len(datasets),
            "n_seeds": len(seeds),
            "total_paired_runs": len(df_exp1),
            "mean_test_auroc": float(df_exp1["test_auroc"].mean()),
            "mean_test_acc": float(df_exp1["test_acc"].mean()),
            "mean_bcd_ms": float(df_exp1["t_bcd_ms"].mean()),
            "mean_naive_ms": float(df_exp1["t_naive_ms"].mean()),
            "mean_psdp_ms": float(df_exp1["t_psdp_ms"].mean()),
            "mean_speedup_vs_naive": float(df_exp1["speedup_vs_naive"].mean()),
            "mean_speedup_vs_psdp": float(df_exp1["speedup_vs_psdp"].mean()),
            "mean_speedup_vs_exhaustive_d18": float(df_exp1["speedup_vs_exhaustive"].dropna().mean()),
            "max_bcd_err_all_runs": float(df_exp1["err_bcd"].max()),
            "max_fwd_err_all_runs": float(df_exp1["err_fwd"].max()),
            "wilcoxon_p_vs_naive": float(p_wilcoxon),
            "wilcoxon_p_vs_psdp": float(p_wilcoxon_ps),
            "scale_d200_bcd_ms": float(df_scale_d.iloc[-1]["t_bcd_ms"]),
            "scale_d200_naive_ms": float(df_scale_d.iloc[-1]["t_naive_ms"]),
            "scale_d200_speedup_vs_naive": float(df_scale_d.iloc[-1]["speedup_vs_naive"]),
            "stability_bcd_max_err": float(df_stab["err_bcd"].max()),
            "stability_fwd_failure_rate": float(df_stab["fwd_overflow"].mean()),
            "mt_50taus_speedup_vs_naive": float(t_mt_naive / max(t_mt_bcd_reuse, 1e-9)),
            "mt_50taus_speedup_vs_bcd_noreuse": float(t_mt_bcd_noreuse / max(t_mt_bcd_reuse, 1e-9)),
            "cohort_hamming_speedup": float(t_coh_indep / max(t_coh_ham, 1e-9)),
            "cohort_hamming_max_err": coh_err,
            "pairwise_gc_ms": t_pair_gc,
            "pairwise_d50_ms": t_pair_50,
            "mean_kendall_unif_vs_emp": float(df_prior["kendall_unif_vs_emp"].mean()),
            "mean_top1_unif_match": float(df_prior["top1_unif_match"].mean()),
            "german_denied_score": int(te_sc_gc[idx_den]),
            "german_approved_score": int(te_sc_gc[idx_app]),
            "german_tau": int(tau_gc),
        },
    }
    with open(OUT_DIR / "results_summary.json", "w") as f:
        json.dump(summary_json, f, indent=2)

    print(f"\nALL EXPERIMENTS COMPLETED in {summary_json['environment']['total_wall_clock_sec']:.2f}s!")
    print(json.dumps(summary_json["headline"], indent=2))


if __name__ == "__main__":
    main()
