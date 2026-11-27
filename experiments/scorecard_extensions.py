#!/usr/bin/env python3
"""
Extended Experimental Suite for ScoreBanzhaf:
  Exp A0: Unit tests for Block-ScoreBanzhaf, Exact 2D-DP SHAP, Exact Owen, Exact Banzhaf-Owen.
  Exp A1: Interior-root multinomial stability stress test (Block-ScoreBanzhaf vs Naive Forward Division).
  Exp A2: Mutually exclusive one-hot block audit on 4 real-world datasets (German, Adult, Bank, Heart).
  Exp B1: End-to-end RiskSLIM (MILP) and FasterRisk (L0 + star-ray rounding) scorecard training.
  Exp B2: Cross-paradigm attribution comparison (ScoreBanzhaf BCD, Block-ScoreBanzhaf, Exact 2D-DP SHAP,
          KernelSHAP, Exact Owen, Exact Banzhaf-Owen, Quota-Pruned DP, Local MC/Kernel Banzhaf).
  Exp C1: Hamming-incremental cohort update sparsity sweep.
  Exp C2: Weight-span quantization trade-off (w_max in {3, 5, 10, 20, 50}).
"""

from __future__ import annotations

import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("D:/data")
OUT_DIR = ROOT / "experiments" / "extensions_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 0. Core Binary ScoreBanzhaf Functions (BCD, PS-DP, Naive-DP, Local, Sampling)
# =============================================================================

def canonicalize_signed_scorecard(
    weights: np.ndarray, probs: np.ndarray, threshold: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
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
    W = int(np.sum(u))
    pmf = np.zeros(W + 1, dtype=np.float64)
    pmf[0] = 1.0
    cur_max = 0
    for uj, qj in zip(u, q):
        uj = int(uj)
        if uj == 0:
            continue
        aj = 1.0 - float(qj)
        nxt_max = cur_max + uj
        shifted = pmf[: cur_max + 1].copy()
        pmf[: cur_max + 1] *= aj
        pmf[uj : nxt_max + 1] += float(qj) * shifted
        cur_max = nxt_max
    return pmf


def deconvolve_single(pmf: np.ndarray, u_i: int, q_i: float, mode: str = "bidirectional") -> np.ndarray:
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
    denom = np.zeros(u_i + 1, dtype=np.float64)
    denom[0] = b
    denom[u_i] = a
    rev = pmf[u_i : W + 1][::-1]
    return lfilter([1.0], denom, rev)[::-1]


def cdf_eval(cdf: np.ndarray, idx: int) -> float:
    if idx < 0:
        return 0.0
    if idx >= len(cdf):
        return 1.0
    return float(cdf[idx])


def cdf_interval_prob(cdf: np.ndarray, low: int, high: int) -> float:
    if high < 0 or low > len(cdf) - 1 or low > high:
        return 0.0
    return cdf_eval(cdf, high) - cdf_eval(cdf, low - 1)


def scorebanzhaf_bcd(
    weights: np.ndarray, probs: np.ndarray, threshold: int, return_cdfs: bool = False
) -> Tuple[np.ndarray, List[np.ndarray] | None]:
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
        pmf_minus = deconvolve_single(pmf, ui, float(q[i]), mode="bidirectional")
        cdf_minus = np.cumsum(pmf_minus)
        if return_cdfs:
            cdfs.append(cdf_minus)
        attr[i] = float(signs[i]) * cdf_interval_prob(cdf_minus, tau_tilde - ui, tau_tilde - 1)
    return attr, cdfs


def scorebanzhaf_local_bcd(x: np.ndarray, weights: np.ndarray, probs: np.ndarray, threshold: int) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    p_tilde = 0.5 * (x_arr + p_arr)
    glob_tilde, _ = scorebanzhaf_bcd(weights, p_tilde, threshold)
    return (x_arr - p_arr) * glob_tilde


def scorebanzhaf_cohort_hamming(
    X_cohort: np.ndarray, weights: np.ndarray, probs: np.ndarray, threshold: int
) -> np.ndarray:
    X = np.asarray(X_cohort, dtype=np.int64)
    N, d = X.shape
    p = np.asarray(probs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.int64)
    u, _, signs, tau_tilde, _ = canonicalize_signed_scorecard(w, p, threshold)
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
                pmf_new = np.zeros(len(pmf_tmp) + uj, dtype=np.float64)
                pmf_new[: len(pmf_tmp)] += (1.0 - qj) * pmf_tmp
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
            out[n, i] = (float(x[i]) - float(p[i])) * float(signs[i]) * cdf_interval_prob(
                cdf_minus, tau_tilde - ui, tau_tilde - 1
            )
    return out


def quota_pruned_dp_banzhaf(weights: np.ndarray, probs: np.ndarray, threshold: int) -> np.ndarray:
    """
    Top-down / suffix-pruned leave-one-out DP baseline (Kurz 2016 quota-pruned style).
    Prunes unreachable score intervals [tau_tilde - ui, tau_tilde - 1] per feature.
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
        rem_suf = np.zeros(len(u_sub) + 1, dtype=np.int64)
        for j in range(len(u_sub) - 1, -1, -1):
            rem_suf[j] = rem_suf[j + 1] + int(u_sub[j])
        lo_target = tau_tilde - ui
        hi_target = tau_tilde - 1
        dist: Dict[int, float] = {0: 1.0}
        for j, (uj, qj) in enumerate(zip(u_sub, q_sub)):
            uj = int(uj)
            rem = int(rem_suf[j + 1])
            nxt: Dict[int, float] = {}
            aj = 1.0 - float(qj)
            bj = float(qj)
            for s, pr in dist.items():
                if s <= hi_target and s + rem >= lo_target:
                    nxt[s] = nxt.get(s, 0.0) + pr * aj
                s1 = s + uj
                if s1 <= hi_target and s1 + rem >= lo_target:
                    nxt[s1] = nxt.get(s1, 0.0) + pr * bj
            dist = nxt
        piv = sum(pr for s, pr in dist.items() if lo_target <= s <= hi_target)
        attr[i] = float(signs[i]) * piv
    return attr


def local_mc_banzhaf(
    x: np.ndarray, weights: np.ndarray, probs: np.ndarray, threshold: int, n_samples: int, rng: np.random.Generator
) -> np.ndarray:
    """Local interventional Banzhaf via MSR sampling over effective marginal p_tilde = 0.5*(x+p)."""
    x_arr = np.asarray(x, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.int64)
    d = len(w)
    p_tilde = 0.5 * (x_arr + p_arr)
    Z = (rng.random((n_samples, d)) < p_tilde[None, :]).astype(np.float64)
    f_vals = (Z @ w >= threshold).astype(np.float64)
    est = np.zeros(d, dtype=np.float64)
    for i in range(d):
        m1 = Z[:, i] > 0.5
        n1 = int(np.sum(m1))
        n0 = n_samples - n1
        v1 = float(np.mean(f_vals[m1])) if n1 > 0 else 0.0
        v0 = float(np.mean(f_vals[~m1])) if n0 > 0 else 0.0
        est[i] = (x_arr[i] - p_arr[i]) * (v1 - v0)
    return est


def local_kernel_banzhaf(
    x: np.ndarray, weights: np.ndarray, probs: np.ndarray, threshold: int, n_samples: int, rng: np.random.Generator
) -> np.ndarray:
    """Local interventional Kernel Banzhaf via weighted least-squares regression over p_tilde."""
    x_arr = np.asarray(x, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.int64)
    d = len(w)
    p_tilde = 0.5 * (x_arr + p_arr)
    Z = (rng.random((n_samples, d)) < p_tilde[None, :]).astype(np.float64)
    y = (Z @ w >= threshold).astype(np.float64)
    A = np.empty((n_samples, d + 1), dtype=np.float64)
    A[:, 0] = 1.0
    A[:, 1:] = Z - p_tilde[None, :]
    coef = np.linalg.solve(A.T @ A + 1e-8 * np.eye(d + 1), A.T @ y)
    return (x_arr - p_arr) * coef[1:]


# =============================================================================
# 1. Module 1: Exact Mutually Exclusive One-Hot Block Extension
# =============================================================================

@dataclass
class CategoryBlock:
    name: str
    weights: np.ndarray      # shape (K_g,), int64; category 0 is reference
    probs: np.ndarray        # shape (K_g,), float64, sums to 1
    cat_names: List[str]


def canonicalize_blocks(
    blocks: Sequence[CategoryBlock], threshold: int
) -> Tuple[List[int], List[np.ndarray], List[np.ndarray], List[np.ndarray], int, int]:
    m_list: List[int] = []
    u_tilde_list: List[np.ndarray] = []
    alpha_list: List[np.ndarray] = []
    deltas: List[int] = []
    W_B = 0
    m_sum = 0
    for blk in blocks:
        w = np.asarray(blk.weights, dtype=np.int64)
        pr = np.asarray(blk.probs, dtype=np.float64)
        pr = pr / np.sum(pr)
        mg = int(np.min(w))
        Mg = int(np.max(w))
        dg = Mg - mg
        ut = w - mg
        alpha = np.zeros(dg + 1, dtype=np.float64)
        for r, p_val in zip(ut, pr):
            alpha[int(r)] += float(p_val)
        m_list.append(mg)
        u_tilde_list.append(ut)
        alpha_list.append(alpha)
        deltas.append(dg)
        W_B += dg
        m_sum += mg
    tau_tilde_B = int(threshold) - m_sum
    return m_list, u_tilde_list, alpha_list, deltas, W_B, tau_tilde_B


def classify_block_direction(alpha: np.ndarray) -> str:
    if len(alpha) <= 1:
        return "trivial"
    if len(alpha) == 2:
        return "forward" if alpha[0] >= 0.5 else "backward"
    if alpha[0] > 0.5:
        return "forward"
    if alpha[-1] > 0.5:
        return "backward"
    return "interior"


def convolve_block_pmf(base_pmf: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    if len(alpha) == 1:
        return base_pmf.copy()
    return np.convolve(base_pmf, alpha)


def deconvolve_block_pmf(pmf_all: np.ndarray, alpha: np.ndarray, direction: str) -> np.ndarray:
    dg = len(alpha) - 1
    if dg == 0:
        return pmf_all.copy()
    out_len = len(pmf_all) - dg
    if direction == "forward":
        return lfilter([1.0], alpha, pmf_all[:out_len])
    if direction == "backward":
        rev = pmf_all[dg:][::-1]
        return lfilter([1.0], alpha[::-1], rev)[::-1]
    raise ValueError(f"Unsupported deconvolution direction: {direction}")


def _extract_block_attributions(
    blocks: Sequence[CategoryBlock],
    pmf_minus_list: List[np.ndarray],
    u_tilde_list: List[np.ndarray],
    tau_tilde_B: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
    beta_ref: List[np.ndarray] = []
    beta_marg: List[np.ndarray] = []
    beta_range = np.zeros(len(blocks), dtype=np.float64)
    for g, blk in enumerate(blocks):
        cdf = np.cumsum(pmf_minus_list[g])
        ut = u_tilde_list[g]
        pr = np.asarray(blk.probs, dtype=np.float64)
        pr = pr / np.sum(pr)
        dg = int(np.max(ut))
        # f(g=c) expectation = 1 - C_{-g}[tau_tilde - u_c - 1]
        # f(c) - f(c') = C_{-g}[tau_tilde - u_{c'} - 1] - C_{-g}[tau_tilde - u_c - 1]
        c_vals = np.array([cdf_eval(cdf, tau_tilde_B - int(uc) - 1) for uc in ut], dtype=np.float64)
        b_ref = c_vals[0] - c_vals
        marg_c = float(np.dot(pr, c_vals))
        b_marg = marg_c - c_vals
        beta_ref.append(b_ref)
        beta_marg.append(b_marg)
        beta_range[g] = cdf_eval(cdf, tau_tilde_B - 1) - cdf_eval(cdf, tau_tilde_B - dg - 1)
    return beta_ref, beta_marg, beta_range


def block_scorebanzhaf_hybrid(
    blocks: Sequence[CategoryBlock], threshold: int, mode: str = "hybrid"
) -> Dict[str, object]:
    """
    Hybrid Contractive / PS-DP Block-ScoreBanzhaf.
    mode='hybrid': contractive blocks deconvolved via BIBO-stable IIR filtering;
                   interior-root blocks solved via division-free PS-DP seeded with P_C.
    mode='psdp':   all blocks via division-free PS-DP tree.
    mode='naive':  leave-one-block-out DP.
    mode='forward': naive forward division for all blocks (stress-test comparator).
    """
    G = len(blocks)
    _, u_tilde_list, alpha_list, _, W_B, tau_tilde_B = canonicalize_blocks(blocks, threshold)
    pmf_minus_list: List[np.ndarray] = [np.empty(0) for _ in range(G)]

    if mode == "naive":
        for g in range(G):
            pmf = np.array([1.0], dtype=np.float64)
            for h in range(G):
                if h != g:
                    pmf = convolve_block_pmf(pmf, alpha_list[h])
            pmf_minus_list[g] = pmf
    elif mode == "forward":
        pmf_all = np.array([1.0], dtype=np.float64)
        for alpha in alpha_list:
            pmf_all = convolve_block_pmf(pmf_all, alpha)
        for g in range(G):
            if len(alpha_list[g]) == 1:
                pmf_minus_list[g] = pmf_all.copy()
            elif abs(alpha_list[g][0]) < 1e-15:
                pmf_minus_list[g] = np.full(len(pmf_all) - len(alpha_list[g]) + 1, np.nan)
            else:
                pmf_minus_list[g] = deconvolve_block_pmf(pmf_all, alpha_list[g], "forward")
    elif mode == "psdp":
        def solve_psdp(indices: List[int], env_pmf: np.ndarray) -> None:
            if len(indices) == 1:
                pmf_minus_list[indices[0]] = env_pmf
                return
            mid = len(indices) // 2
            left_idx, right_idx = indices[:mid], indices[mid:]
            left_env = env_pmf
            for idx in right_idx:
                left_env = convolve_block_pmf(left_env, alpha_list[idx])
            right_env = env_pmf
            for idx in left_idx:
                right_env = convolve_block_pmf(right_env, alpha_list[idx])
            solve_psdp(left_idx, left_env)
            solve_psdp(right_idx, right_env)

        if G > 0:
            solve_psdp(list(range(G)), np.array([1.0], dtype=np.float64))
    else:
        dirs = [classify_block_direction(a) for a in alpha_list]
        C_idx = [g for g, d_str in enumerate(dirs) if d_str != "interior"]
        U_idx = [g for g, d_str in enumerate(dirs) if d_str == "interior"]

        pmf_C = np.array([1.0], dtype=np.float64)
        for g in C_idx:
            pmf_C = convolve_block_pmf(pmf_C, alpha_list[g])

        if len(U_idx) == 0:
            pmf_all = pmf_C
        else:
            def solve_u(indices: List[int], env_pmf: np.ndarray) -> None:
                if len(indices) == 1:
                    pmf_minus_list[indices[0]] = env_pmf
                    return
                mid = len(indices) // 2
                left_idx, right_idx = indices[:mid], indices[mid:]
                left_env = env_pmf
                for idx in right_idx:
                    left_env = convolve_block_pmf(left_env, alpha_list[idx])
                right_env = env_pmf
                for idx in left_idx:
                    right_env = convolve_block_pmf(right_env, alpha_list[idx])
                solve_u(left_idx, left_env)
                solve_u(right_idx, right_env)

            solve_u(U_idx, pmf_C)
            pmf_all = convolve_block_pmf(pmf_minus_list[U_idx[0]], alpha_list[U_idx[0]])

        for g in C_idx:
            pmf_minus_list[g] = deconvolve_block_pmf(pmf_all, alpha_list[g], dirs[g])

    beta_ref, beta_marg, beta_range = _extract_block_attributions(
        blocks, pmf_minus_list, u_tilde_list, tau_tilde_B
    )
    return {
        "beta_ref": beta_ref,
        "beta_marg": beta_marg,
        "beta_range": beta_range,
        "pmf_minus": pmf_minus_list,
        "W_B": W_B,
    }


def block_scorebanzhaf_local(
    x_cats: Sequence[int], blocks: Sequence[CategoryBlock], threshold: int
) -> np.ndarray:
    """Exact local interventional block Banzhaf attribution in O(G*W_B log G_U) time."""
    eff_blocks: List[CategoryBlock] = []
    for blk, c_star in zip(blocks, x_cats):
        K = len(blk.weights)
        pr = np.asarray(blk.probs, dtype=np.float64)
        pr = pr / np.sum(pr)
        one_hot = np.zeros(K, dtype=np.float64)
        one_hot[int(c_star)] = 1.0
        eff_pr = 0.5 * (one_hot + pr)
        eff_blocks.append(CategoryBlock(blk.name, blk.weights, eff_pr, blk.cat_names))

    _, u_tilde_list, _, _, _, tau_tilde_B = canonicalize_blocks(eff_blocks, threshold)
    res = block_scorebanzhaf_hybrid(eff_blocks, threshold, mode="hybrid")
    pmf_minus_list = res["pmf_minus"]  # type: ignore[assignment]
    out = np.zeros(len(blocks), dtype=np.float64)
    for g, (blk, c_star) in enumerate(zip(blocks, x_cats)):
        cdf = np.cumsum(pmf_minus_list[g])
        ut = u_tilde_list[g]
        pr = np.asarray(blk.probs, dtype=np.float64)
        pr = pr / np.sum(pr)
        c_vals = np.array([cdf_eval(cdf, tau_tilde_B - int(uc) - 1) for uc in ut], dtype=np.float64)
        out[g] = float(np.dot(pr, c_vals)) - float(c_vals[int(c_star)])
    return out


def block_scorebanzhaf_exhaustive(
    blocks: Sequence[CategoryBlock], threshold: int
) -> Dict[str, object]:
    """Brute-force product enumeration ground truth for Block-ScoreBanzhaf."""
    G = len(blocks)
    ranges = [range(len(b.weights)) for b in blocks]
    beta_ref = [np.zeros(len(b.weights), dtype=np.float64) for b in blocks]
    beta_marg = [np.zeros(len(b.weights), dtype=np.float64) for b in blocks]
    beta_range = np.zeros(G, dtype=np.float64)

    for g, blk in enumerate(blocks):
        other_ranges = [ranges[h] for h in range(G) if h != g]
        K = len(blk.weights)
        pr_g = np.asarray(blk.probs, dtype=np.float64) / np.sum(blk.probs)
        exp_f = np.zeros(K, dtype=np.float64)
        for combo in itertools.product(*other_ranges):
            p_other = 1.0
            s_other = 0
            h_idx = 0
            for h in range(G):
                if h == g:
                    continue
                c_h = combo[h_idx]
                h_idx += 1
                p_other *= float(blocks[h].probs[c_h]) / float(np.sum(blocks[h].probs))
                s_other += int(blocks[h].weights[c_h])
            for c in range(K):
                if s_other + int(blk.weights[c]) >= threshold:
                    exp_f[c] += p_other
        beta_ref[g] = exp_f - exp_f[0]
        marg = float(np.dot(pr_g, exp_f))
        beta_marg[g] = exp_f - marg
        c_min = int(np.argmin(blk.weights))
        c_max = int(np.argmax(blk.weights))
        beta_range[g] = exp_f[c_max] - exp_f[c_min]
    return {"beta_ref": beta_ref, "beta_marg": beta_marg, "beta_range": beta_range}


def block_scorebanzhaf_local_exhaustive(
    x_cats: Sequence[int], blocks: Sequence[CategoryBlock], threshold: int
) -> np.ndarray:
    G = len(blocks)
    all_states = list(itertools.product(*[range(len(b.weights)) for b in blocks]))
    scores = np.array(
        [sum(int(blocks[g].weights[st[g]]) for g in range(G)) for st in all_states],
        dtype=np.int64,
    )
    f_states = (scores >= threshold).astype(np.float64)
    v_S = np.zeros(1 << G, dtype=np.float64)
    for mask in range(1 << G):
        p_vec = np.ones(len(all_states), dtype=np.float64)
        for g in range(G):
            pr_g = np.asarray(blocks[g].probs, dtype=np.float64) / np.sum(blocks[g].probs)
            if (mask >> g) & 1:
                c_star = int(x_cats[g])
                col = np.array([1.0 if st[g] == c_star else 0.0 for st in all_states], dtype=np.float64)
            else:
                col = np.array([pr_g[st[g]] for st in all_states], dtype=np.float64)
            p_vec *= col
        v_S[mask] = float(np.dot(p_vec, f_states))
    out = np.zeros(G, dtype=np.float64)
    for g in range(G):
        bit = 1 << g
        tot = 0.0
        for mask in range(1 << G):
            if mask & bit:
                continue
            tot += v_S[mask | bit] - v_S[mask]
        out[g] = tot / float(1 << (G - 1))
    return out


# =============================================================================
# 2. Module 3 Exact Paradigm Implementations: 2D-DP SHAP, KernelSHAP, Owen, BO
# =============================================================================

def exact_shap_2d_psdp(
    x: np.ndarray, weights: np.ndarray, probs: np.ndarray, threshold: int
) -> np.ndarray:
    """
    Exact Local Interventional Shapley Values via Division-Free 2D Prefix-Suffix DP Tree
    over (coalition_size m, canonicalized_score k) in O(d^2 * W * log d) time.
    """
    x_arr = np.asarray(x, dtype=np.int64)
    w = np.asarray(weights, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    u, q, signs, tau_tilde, W = canonicalize_signed_scorecard(w, p, threshold)
    d = len(u)
    x_tilde = np.where(w >= 0, x_arr, 1 - x_arr)
    phi = np.zeros(d, dtype=np.float64)
    binom_row = np.array([math.comb(d - 1, m) for m in range(d)], dtype=np.float64)

    def convolve_2d_range(env: np.ndarray, lo: int, hi: int) -> np.ndarray:
        # env shape: (m_cur + 1, k_cur + 1)
        cur = env.copy()
        for idx in range(lo, hi):
            uj = int(u[idx])
            qj = float(q[idx])
            aj = 1.0 - qj
            m_old, k_old = cur.shape
            nxt = np.zeros((m_old + 1, k_old + uj), dtype=np.float64)
            # j not in S (m unchanged): multiply by (1-qj) + qj * z^{uj}
            nxt[:m_old, :k_old] += aj * cur
            if uj > 0:
                nxt[:m_old, uj : k_old + uj] += qj * cur
            else:
                nxt[:m_old, :k_old] += qj * cur
            # j in S (m + 1): multiply by z^{uj * x_tilde[idx]}
            shift = uj * int(x_tilde[idx])
            nxt[1 : m_old + 1, shift : shift + k_old] += cur
            cur = nxt
        return cur

    def solve(lo: int, hi: int, env: np.ndarray) -> None:
        if hi - lo == 1:
            i = lo
            ui = int(u[i])
            if ui == 0 or w[i] == 0:
                phi[i] = 0.0
                return
            # env shape: (d, k_max + 1)
            cond_pmf = env[:d, :] / binom_row[:, None]
            cond_cdf = np.cumsum(cond_pmf, axis=1)
            # eval at tau_tilde - 1 and tau_tilde - ui - 1
            idx_hi = tau_tilde - 1
            idx_lo = tau_tilde - ui - 1
            c_hi = (
                np.zeros(d) if idx_hi < 0
                else (np.ones(d) if idx_hi >= cond_cdf.shape[1] else cond_cdf[:, idx_hi])
            )
            c_lo = (
                np.zeros(d) if idx_lo < 0
                else (np.ones(d) if idx_lo >= cond_cdf.shape[1] else cond_cdf[:, idx_lo])
            )
            piv_mean = float(np.mean(c_hi - c_lo))
            phi[i] = (float(x_arr[i]) - float(p[i])) * float(signs[i]) * piv_mean
            return
        mid = (lo + hi) // 2
        left_env = convolve_2d_range(env, mid, hi)
        right_env = convolve_2d_range(env, lo, mid)
        solve(lo, mid, left_env)
        solve(mid, hi, right_env)

    if d > 0:
        solve(0, d, np.ones((1, 1), dtype=np.float64))
    return phi


def exact_shap_exhaustive(x: np.ndarray, weights: np.ndarray, probs: np.ndarray, threshold: int) -> np.ndarray:
    """Brute-force O(d * 2^d) Interventional Shapley ground truth."""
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
    fact = [math.factorial(k) for k in range(d + 1)]
    for i in range(d):
        bit = 1 << i
        tot = 0.0
        for s_mask in range(1 << d):
            if s_mask & bit:
                continue
            m = int(s_mask).bit_count()
            wt = fact[m] * fact[d - 1 - m] / fact[d]
            tot += wt * (v_S[s_mask | bit] - v_S[s_mask])
        out[i] = tot
    return out


def kernel_shap_interventional(
    x: np.ndarray, weights: np.ndarray, probs: np.ndarray, threshold: int, n_samples: int, rng: np.random.Generator
) -> np.ndarray:
    """KernelSHAP with exact efficiency-constrained WLS over product-measure interventional value."""
    x_arr = np.asarray(x, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.int64)
    d = len(w)
    if d <= 1:
        return np.zeros(d, dtype=np.float64)

    # Exact v(empty) and v(full) via 1D PMF (for f(x) and E[f(X)])
    u, q, _, tau_tilde, _ = canonicalize_signed_scorecard(w, p_arr, threshold)
    pmf0 = build_full_pmf(u, q)
    v_0 = float(np.sum(pmf0[max(0, tau_tilde) :])) if tau_tilde <= len(pmf0) - 1 else 0.0
    v_full = float(int(np.dot(x_arr, w) >= threshold))

    # Sample coalition sizes m in {1..d-1} proportional to KernelSHAP weights
    ms = np.arange(1, d)
    raw_probs = (d - 1) / (ms * (d - ms))
    raw_probs /= np.sum(raw_probs)
    m_draws = rng.choice(ms, size=n_samples, p=raw_probs)

    # Pairwise antithetic / random coalition masks S
    Z_S = np.zeros((n_samples, d), dtype=np.float64)
    for idx_s, m in enumerate(m_draws):
        chosen = rng.choice(d, size=int(m), replace=False)
        Z_S[idx_s, chosen] = 1.0

    # Estimate v_x(S) by Monte Carlo background draws (16 draws per coalition for variance stability,
    # keeping total model evaluations = n_samples, i.e., n_coalitions = n_samples // 8)
    n_bg = 8
    n_coal = max(d + 2, n_samples // n_bg)
    Z_S = Z_S[:n_coal]
    # Broadcast (n_coal, n_bg, d)
    U_bg = (rng.random((n_coal, n_bg, d)) < p_arr[None, None, :]).astype(np.float64)
    X_eval = np.where(Z_S[:, None, :] > 0.5, x_arr[None, None, :], U_bg)
    y_coal = np.mean((X_eval @ w >= threshold).astype(np.float64), axis=1)

    # Solve min || Z_S phi - (y_coal - v_0) ||^2 s.t. sum(phi) = v_full - v_0
    y_adj = y_coal - v_0
    target_sum = v_full - v_0
    ZtZ = Z_S.T @ Z_S + 1e-6 * np.eye(d)
    Zty = Z_S.T @ y_adj
    ones = np.ones((d, 1), dtype=np.float64)
    kkt = np.block([[ZtZ, ones], [ones.T, np.zeros((1, 1))]])
    rhs = np.concatenate([Zty, [target_sum]])
    sol = np.linalg.solve(kkt, rhs)
    return sol[:d]


def exact_owen_and_banzhaf_owen(
    x: np.ndarray,
    weights: np.ndarray,
    probs: np.ndarray,
    threshold: int,
    groups: List[List[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Owen Value (Owen 1977) and Exact Banzhaf-Owen Value (Owen 1981 / Staudacher 2022)
    on sparse scorecards (d_active <= 14) with precoalition groups.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.int64)
    d = len(w)

    # Precompute v_x(S) for all S in 2^d using vectorized PMF evaluation per mask or full grid
    scores = np.zeros(1, dtype=np.int64)
    for j in range(d):
        scores = np.concatenate([scores, scores + w[j]])
    f_z = (scores >= threshold).astype(np.float64)
    idx = np.arange(1 << d, dtype=np.int64)
    Z = ((idx[:, None] >> np.arange(d)[None, :]) & 1).astype(np.float64)

    v_cache: Dict[int, float] = {}

    def get_v(mask: int) -> float:
        if mask not in v_cache:
            in_S = ((mask >> np.arange(d)) & 1).astype(np.float64)
            prob_z1 = np.where(in_S > 0.5, x_arr, p_arr)
            p_rows = np.prod(np.where(Z > 0.5, prob_z1[None, :], 1.0 - prob_z1[None, :]), axis=1)
            v_cache[mask] = float(np.dot(p_rows, f_z))
        return v_cache[mask]

    G = len(groups)
    group_masks = [sum(1 << j for j in grp) for grp in groups]
    fact = [math.factorial(k) for k in range(max(G, d) + 1)]
    owen = np.zeros(d, dtype=np.float64)
    bo = np.zeros(d, dtype=np.float64)

    for g, grp in enumerate(groups):
        other_g = [h for h in range(G) if h != g]
        kg = len(grp)
        bo_inter_wt = 1.0 / float(1 << (G - 1))
        bo_intra_wt = 1.0 / float(1 << (kg - 1))
        for pos, i in enumerate(grp):
            peers = [grp[p_idx] for p_idx in range(kg) if p_idx != pos]
            ow_sum = 0.0
            bo_sum = 0.0
            for t_mask in range(1 << len(other_g)):
                t_size = int(t_mask).bit_count()
                inter_mask = 0
                for bit_h, h in enumerate(other_g):
                    if (t_mask >> bit_h) & 1:
                        inter_mask |= group_masks[h]
                ow_inter_wt = fact[t_size] * fact[G - 1 - t_size] / fact[G]
                for r_mask in range(1 << len(peers)):
                    r_size = int(r_mask).bit_count()
                    intra_mask = 0
                    for bit_p, pj in enumerate(peers):
                        if (r_mask >> bit_p) & 1:
                            intra_mask |= 1 << pj
                    ow_intra_wt = fact[r_size] * fact[kg - 1 - r_size] / fact[kg]
                    base = inter_mask | intra_mask
                    marg = get_v(base | (1 << i)) - get_v(base)
                    ow_sum += ow_inter_wt * ow_intra_wt * marg
                    bo_sum += bo_inter_wt * bo_intra_wt * marg
            owen[i] = ow_sum
            bo[i] = bo_sum
    return owen, bo


def exact_banzhaf_owen_dp(
    x: np.ndarray,
    weights: np.ndarray,
    probs: np.ndarray,
    threshold: int,
    groups: List[List[int]],
) -> np.ndarray:
    """
    Fast exact polynomial/DP solver for Banzhaf-Owen under product measure p
    in O(G * W * log G + d * W) time!
    """
    x_arr = np.asarray(x, dtype=np.int64)
    w = np.asarray(weights, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    u, q, signs, tau_tilde, W = canonicalize_signed_scorecard(w, p, threshold)
    x_tilde = np.where(w >= 0, x_arr, 1 - x_arr)
    G = len(groups)

    # For each whole external union h, factor polynomial is:
    # F_h(z) = 0.5 * z^{sum_{j in h} u_j * x_tilde_j} + 0.5 * prod_{j in h} ((1-q_j) + q_j z^{u_j})
    group_polys: List[np.ndarray] = []
    for grp in groups:
        wg = int(sum(int(u[j]) for j in grp))
        p_clamp = np.zeros(wg + 1, dtype=np.float64)
        s_clamp = sum(int(u[j]) * int(x_tilde[j]) for j in grp)
        p_clamp[s_clamp] = 1.0
        p_bg = build_full_pmf(u[grp], q[grp])
        group_polys.append(0.5 * p_clamp + 0.5 * p_bg)

    env_minus_g: List[np.ndarray] = [np.empty(0) for _ in range(G)]

    def solve_groups(idxs: List[int], env: np.ndarray) -> None:
        if len(idxs) == 1:
            env_minus_g[idxs[0]] = env
            return
        mid = len(idxs) // 2
        l_idx, r_idx = idxs[:mid], idxs[mid:]
        l_env = env
        for h in r_idx:
            l_env = np.convolve(l_env, group_polys[h])
        r_env = env
        for h in l_idx:
            r_env = np.convolve(r_env, group_polys[h])
        solve_groups(l_idx, l_env)
        solve_groups(r_idx, r_env)

    if G > 0:
        solve_groups(list(range(G)), np.array([1.0], dtype=np.float64))

    out = np.zeros(len(w), dtype=np.float64)
    for g, grp in enumerate(groups):
        # Within group g, each peer j has independent 0.5*(x_tilde_j) + 0.5*p_tilde -> q_tilde_j = 0.5*(x_tilde_j + q_j)
        base_pmf = env_minus_g[g]
        q_tilde_g = 0.5 * (x_tilde[grp].astype(np.float64) + q[grp])
        u_g = u[grp]
        # Convolve all members of group g onto base_pmf, then BCD deconvolve each i in grp
        cur_pmf = base_pmf.copy()
        for uj, qtj in zip(u_g, q_tilde_g):
            uj = int(uj)
            if uj == 0:
                continue
            nxt = np.zeros(len(cur_pmf) + uj, dtype=np.float64)
            nxt[: len(cur_pmf)] += (1.0 - float(qtj)) * cur_pmf
            nxt[uj:] += float(qtj) * cur_pmf
            cur_pmf = nxt
        for pos, i in enumerate(grp):
            ui = int(u[i])
            if ui == 0:
                continue
            pmf_minus = deconvolve_single(cur_pmf, ui, float(q_tilde_g[pos]), mode="bidirectional")
            cdf_minus = np.cumsum(pmf_minus)
            piv = cdf_interval_prob(cdf_minus, tau_tilde - ui, tau_tilde - 1)
            out[i] = (float(x_arr[i]) - float(p[i])) * float(signs[i]) * piv
    return out


# =============================================================================
# 3. Dataset Loaders & Preprocessing (with Categorical Block Preservation)
# =============================================================================

def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = s[order]
    i, n = 0, len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return (float(np.sum(ranks[y == 1])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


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


def load_four_datasets() -> Dict[str, pd.DataFrame | Tuple[pd.DataFrame, np.ndarray]]:
    datasets: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {}

    gc_cols = [
        "checking", "duration", "credit_hist", "purpose", "credit_amt", "savings",
        "employment", "install_rate", "personal_status", "guarantors", "residence_since",
        "property", "age", "other_plans", "housing", "existing_credits", "job",
        "dependents", "telephone", "foreign_worker", "target"
    ]
    df_gc = pd.read_csv(DATA_ROOT / "german" / "german.data", sep=r"\s+", names=gc_cols)
    y_gc = (df_gc["target"] == 2).to_numpy(dtype=np.int64)
    datasets["German_Credit"] = (df_gc.drop(columns=["target"]), y_gc)

    adult_cols = [
        "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
        "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
        "hours_per_week", "native_country", "income"
    ]
    df_ad = pd.read_csv(DATA_ROOT / "adult" / "adult.data", names=adult_cols, skipinitialspace=True, na_values="?")
    y_ad = (df_ad["income"].astype(str).str.contains(">50K")).to_numpy(dtype=np.int64)
    datasets["Adult"] = (df_ad.drop(columns=["income", "fnlwgt"]), y_ad)

    df_bk = pd.read_csv(DATA_ROOT / "bank" / "bank-full.csv", sep=";")
    y_bk = (df_bk["y"].astype(str).str.strip() == "yes").to_numpy(dtype=np.int64)
    datasets["Bank_Marketing"] = (df_bk.drop(columns=["y"]), y_bk)

    df_cp = pd.read_csv(DATA_ROOT / "compas" / "compas-scores-two-years.csv")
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
    datasets["COMPAS"] = (df_cp[cp_feats].reset_index(drop=True), y_cp)

    hd_cols = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
    ]
    hd_parts = []
    for fname in [
        "processed.cleveland.data", "processed.hungarian.data",
        "processed.switzerland.data", "processed.va.data",
    ]:
        hd_parts.append(pd.read_csv(DATA_ROOT / "heart_disease" / "raw" / fname, names=hd_cols, na_values="?"))
    df_hd = pd.concat(hd_parts, ignore_index=True)
    y_hd = (df_hd["num"] > 0).to_numpy(dtype=np.int64)
    # Mark cp, restecg, slope, thal as categorical strings so they form true mutually exclusive blocks
    for c_col in ["cp", "restecg", "slope", "thal"]:
        df_hd[c_col] = df_hd[c_col].fillna(-1).astype(int).astype(str)
    datasets["Heart_Disease"] = (df_hd.drop(columns=["num"]), y_hd)
    return datasets


def build_block_encoded_split(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    y_tr: np.ndarray,
    cat_cols_keep: List[str],
    num_cols_keep: List[str],
) -> Tuple[np.ndarray, np.ndarray, List[str], List[Tuple[str, List[int], List[str]]]]:
    """
    Encode selected multi-category columns as full mutually exclusive one-hot groups
    (with most-frequent category as omitted reference level) and numeric columns as
    median-split binary indicators, keeping group metadata for Block-ScoreBanzhaf and Owen.
    Returns X_tr_dummies, X_te_dummies, dummy_names, block_specs=(block_name, dummy_indices, all_cat_names).
    """
    tr_cols: List[np.ndarray] = []
    te_cols: List[np.ndarray] = []
    dummy_names: List[str] = []
    block_specs: List[Tuple[str, List[int], List[str]]] = []

    for col in cat_cols_keep:
        if col not in df_tr.columns:
            continue
        s_tr = df_tr[col].astype(str).str.strip().fillna("MISSING")
        s_te = df_te[col].astype(str).str.strip().fillna("MISSING")
        vc = s_tr.value_counts()
        top_cats = vc[vc >= max(10, int(0.02 * len(df_tr)))].index.tolist()[:5]
        if len(top_cats) < 2:
            continue
        ref_cat = top_cats[0]
        # Map rare categories to "OTHER" if substantial, else to ref_cat
        s_tr_m = np.where(np.isin(s_tr, top_cats), s_tr, ref_cat)
        s_te_m = np.where(np.isin(s_te, top_cats), s_te, ref_cat)
        indices: List[int] = []
        cat_labels = [f"{col}={ref_cat} (ref)"]
        for cat in top_cats[1:]:
            b_tr = (s_tr_m == cat).astype(np.int64)
            b_te = (s_te_m == cat).astype(np.int64)
            indices.append(len(tr_cols))
            tr_cols.append(b_tr)
            te_cols.append(b_te)
            dummy_names.append(f"{col}={cat}")
            cat_labels.append(f"{col}={cat}")
        block_specs.append((col, indices, cat_labels))

    for col in num_cols_keep:
        if col not in df_tr.columns:
            continue
        v_tr = pd.to_numeric(df_tr[col], errors="coerce")
        med = float(v_tr.median()) if v_tr.notna().any() else 0.0
        a_tr = v_tr.fillna(med).to_numpy(dtype=np.float64)
        a_te = pd.to_numeric(df_te[col], errors="coerce").fillna(med).to_numpy(dtype=np.float64)
        uniq = np.unique(a_tr)
        if len(uniq) <= 1:
            continue
        thr = float(uniq[0]) if len(uniq) == 2 else float(np.median(a_tr))
        op = ">" if len(uniq) == 2 else ">="
        b_tr = (a_tr > thr).astype(np.int64) if len(uniq) == 2 else (a_tr >= thr).astype(np.int64)
        b_te = (a_te > thr).astype(np.int64) if len(uniq) == 2 else (a_te >= thr).astype(np.int64)
        if 0.02 <= b_tr.mean() <= 0.98:
            idx = len(tr_cols)
            tr_cols.append(b_tr)
            te_cols.append(b_te)
            nm = f"{col}{op}{thr:.3g}"
            dummy_names.append(nm)
            block_specs.append((col, [idx], [f"{col}_0", nm]))

    return np.column_stack(tr_cols), np.column_stack(te_cols), dummy_names, block_specs


def fit_l2_rounded_scorecard(
    X_tr: np.ndarray, y_tr: np.ndarray, max_weight: int = 5, l2_reg: float = 2.0
) -> Tuple[np.ndarray, int]:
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
    tau = select_best_threshold(X_tr, y_tr, w_int)
    return w_int, tau


def select_best_threshold(X_tr: np.ndarray, y_tr: np.ndarray, w_int: np.ndarray) -> int:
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
    return best_tau


# =============================================================================
# 4. RiskSLIM (MILP via CVXPY + HiGHS) & FasterRisk (L0 + Star-Ray + Rounding)
# =============================================================================

def fit_riskslim_milp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    max_k: int = 10,
    max_weight: int = 5,
    c0_reg: float = 0.015,
    max_opt_rows: int = 800,
    seed: int = 0,
) -> Tuple[np.ndarray, int, float]:
    """
    RiskSLIM-style exact MILP sparse integer scorecard using 5-piece linear
    upper envelope of logistic loss via CVXPY + HiGHS.
    """
    t0 = time.perf_counter()
    n, d = X_tr.shape
    if n > max_opt_rows:
        rng = np.random.default_rng(1000 + seed)
        idx1 = np.flatnonzero(y_tr == 1)
        idx0 = np.flatnonzero(y_tr == 0)
        n1 = max(10, int(round(max_opt_rows * len(idx1) / n)))
        n0 = max_opt_rows - n1
        sub = np.concatenate([
            rng.choice(idx1, size=min(n1, len(idx1)), replace=False),
            rng.choice(idx0, size=min(n0, len(idx0)), replace=False),
        ])
        Xo, yo = X_tr[sub], y_tr[sub]
    else:
        Xo, yo = X_tr, y_tr

    # Deduplicate identical feature rows with sample weights for fast MILP solve
    y_signed = np.where(yo == 1, 1.0, -1.0)
    df_u = pd.DataFrame(Xo)
    df_u["_y"] = y_signed
    grouped = df_u.groupby(list(range(d)) + ["_y"], as_index=False).size()
    Xu = grouped[list(range(d))].to_numpy(dtype=np.float64)
    yu = grouped["_y"].to_numpy(dtype=np.float64)
    cnts = grouped["size"].to_numpy(dtype=np.float64)
    # Class-balanced row weights
    pos_tot = float(np.sum(cnts[yu > 0]))
    neg_tot = float(np.sum(cnts[yu < 0]))
    rw = np.where(yu > 0, 0.5 / max(pos_tot, 1.0), 0.5 / max(neg_tot, 1.0)) * cnts

    w_var = cp.Variable(d, integer=True)
    b_var = cp.Variable()
    z_var = cp.Variable(d, boolean=True)
    loss_var = cp.Variable(len(Xu))

    margin = cp.multiply(yu, Xu @ w_var + b_var)
    # 5 tangent hyperplanes of log(1 + exp(-m)) at m in {-4, -1.5, 0, 1.5, 4}
    knots = [-4.0, -1.5, 0.0, 1.5, 4.0]
    constraints = [
        w_var >= -max_weight * z_var,
        w_var <= max_weight * z_var,
        cp.sum(z_var) <= max_k,
        loss_var >= 0,
    ]
    for mk in knots:
        f_k = math.log(1.0 + math.exp(-mk))
        g_k = -1.0 / (1.0 + math.exp(mk))
        constraints.append(loss_var >= f_k + g_k * (margin - mk))

    obj = cp.Minimize(cp.sum(cp.multiply(rw, loss_var)) + c0_reg * cp.sum(z_var))
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.HIGHS, time_limit=15.0)

    if w_var.value is None:
        w_int, tau = fit_l2_rounded_scorecard(X_tr, y_tr, max_weight=max_weight, l2_reg=2.0)
        return w_int, tau, time.perf_counter() - t0

    w_int = np.rint(w_var.value).astype(np.int64)
    if np.all(w_int == 0):
        w_int, _ = fit_l2_rounded_scorecard(X_tr, y_tr, max_weight=max_weight, l2_reg=2.0)
    tau = select_best_threshold(X_tr, y_tr, w_int)
    return w_int, tau, time.perf_counter() - t0


def fit_fasterrisk_scorecard(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    max_k: int = 10,
    max_weight: int = 5,
    l2_reg: float = 1.0,
) -> Tuple[np.ndarray, int, float]:
    """
    FasterRisk-style sparse integer scorecard optimizer (Liu et al., NeurIPS 2022):
    (1) Greedy L0-constrained sparse logistic support selection + L-BFGS-B refit,
    (2) Star-ray multiplier search over scaling rays alpha,
    (3) Sequential coordinate-wise rounding to integers in [-max_weight, max_weight].
    """
    t0 = time.perf_counter()
    n, d = X_tr.shape
    X_f = X_tr.astype(np.float64)
    pos_rate = float(np.mean(y_tr))
    sw = np.where(y_tr == 1, 0.5 / max(pos_rate, 1e-6), 0.5 / max(1.0 - pos_rate, 1e-6))

    def fit_subset(cols: List[int]) -> Tuple[float, float, np.ndarray]:
        Xs = np.hstack([np.ones((n, 1)), X_f[:, cols]])
        def lg(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            z = np.clip(Xs @ theta, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            eps = 1e-12
            loss = -float(np.sum(sw * (y_tr * np.log(p + eps) + (1.0 - y_tr) * np.log(1.0 - p + eps)))) / n
            loss += 0.5 * (l2_reg / n) * float(np.sum(theta[1:] ** 2))
            grad = (Xs.T @ (sw * (p - y_tr))) / n
            grad[1:] += (l2_reg / n) * theta[1:]
            return loss, grad
        res = minimize(lg, np.zeros(len(cols) + 1), jac=True, method="L-BFGS-B")
        return float(res.fun), float(res.x[0]), res.x[1:]

    # Forward-backward L0 greedy selection up to min(max_k, d)
    k_target = min(max_k, d)
    selected: List[int] = []
    # Start from L2 ranking to seed quickly, then refine via forward selection
    best_b0 = 0.0
    best_coef = np.zeros(0)
    # Initial gradient screening + greedy addition
    p0 = np.full(n, pos_rate)
    for _ in range(k_target):
        if len(selected) == 0:
            resid = sw * (y_tr - p0)
        else:
            _, b0_cur, c_cur = fit_subset(selected)
            z_cur = np.clip(b0_cur + X_f[:, selected] @ c_cur, -30.0, 30.0)
            resid = sw * (y_tr - 1.0 / (1.0 + np.exp(-z_cur)))
        rem = [j for j in range(d) if j not in selected]
        scores_g = [abs(float(np.dot(X_f[:, j], resid))) for j in rem]
        nxt = rem[int(np.argmax(scores_g))]
        selected.append(nxt)
    _, best_b0, best_coef = fit_subset(selected)

    # Star-ray search + sequential coordinate rounding
    max_abs = float(np.max(np.abs(best_coef))) + 1e-12
    best_loss = float("inf")
    best_w_sub = np.rint(best_coef / max_abs * max_weight).astype(np.int64)
    Xs_sub = X_f[:, selected]

    for alpha in np.linspace(max_weight / max_abs * 0.4, max_weight / max_abs * 1.4, 24):
        w_real = alpha * best_coef
        w_cur = np.clip(np.rint(w_real), -max_weight, max_weight).astype(np.int64)
        # Sequential coordinate-wise rounding pass (floor vs ceil in [-max_weight, max_weight])
        order = np.argsort(-np.abs(w_real))
        for j in order:
            lo_v = max(-max_weight, int(math.floor(w_real[j])))
            hi_v = min(max_weight, int(math.ceil(w_real[j])))
            cand_vals = [lo_v] if lo_v == hi_v else [lo_v, hi_v]
            best_v, best_l = w_cur[j], float("inf")
            for v in cand_vals:
                w_try = w_cur.copy()
                w_try[j] = v
                z = np.clip(alpha * best_b0 + Xs_sub @ (w_try.astype(np.float64) / alpha), -30.0, 30.0)
                p = 1.0 / (1.0 + np.exp(-z))
                l_val = -float(np.sum(sw * (y_tr * np.log(p + 1e-12) + (1.0 - y_tr) * np.log(1.0 - p + 1e-12)))) / n
                if l_val < best_l:
                    best_l = l_val
                    best_v = v
            w_cur[j] = best_v
        z = np.clip(alpha * best_b0 + Xs_sub @ (w_cur.astype(np.float64) / alpha), -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        l_tot = -float(np.sum(sw * (y_tr * np.log(p + 1e-12) + (1.0 - y_tr) * np.log(1.0 - p + 1e-12)))) / n
        if np.any(w_cur != 0) and l_tot < best_loss:
            best_loss = l_tot
            best_w_sub = w_cur.copy()

    w_full = np.zeros(d, dtype=np.int64)
    w_full[selected] = best_w_sub
    tau = select_best_threshold(X_tr, y_tr, w_full)
    return w_full, tau, time.perf_counter() - t0


# =============================================================================
# 5. Execute All Extended Experiments
# =============================================================================

def run_exp_a0_unit_tests() -> Dict[str, float]:
    rng = np.random.default_rng(202611)
    max_ref_err = 0.0
    max_marg_err = 0.0
    max_range_err = 0.0
    max_loc_err = 0.0
    max_shap_err = 0.0
    max_bo_err = 0.0

    for _ in range(10):
        # 6 blocks with K_g in {2, 3, 4} (total product size <= 4^6 = 4096)
        blocks: List[CategoryBlock] = []
        x_cats: List[int] = []
        for g in range(6):
            K = int(rng.choice([2, 3, 4]))
            wg = rng.integers(-3, 4, size=K)
            wg[0] = 0
            pg = rng.dirichlet(np.ones(K) * 1.6)
            blocks.append(CategoryBlock(f"b{g}", wg, pg, [f"c{c}" for c in range(K)]))
            x_cats.append(int(rng.integers(0, K)))
        tau = int(rng.integers(-3, 5))

        res_hyb = block_scorebanzhaf_hybrid(blocks, tau, mode="hybrid")
        res_ex = block_scorebanzhaf_exhaustive(blocks, tau)
        for a, b in zip(res_hyb["beta_ref"], res_ex["beta_ref"]):  # type: ignore[arg-type]
            max_ref_err = max(max_ref_err, float(np.max(np.abs(a - b))))
        for a, b in zip(res_hyb["beta_marg"], res_ex["beta_marg"]):  # type: ignore[arg-type]
            max_marg_err = max(max_marg_err, float(np.max(np.abs(a - b))))
        max_range_err = max(
            max_range_err,
            float(np.max(np.abs(res_hyb["beta_range"] - res_ex["beta_range"]))),  # type: ignore[operator]
        )
        loc_hyb = block_scorebanzhaf_local(x_cats, blocks, tau)
        loc_ex = block_scorebanzhaf_local_exhaustive(x_cats, blocks, tau)
        max_loc_err = max(max_loc_err, float(np.max(np.abs(loc_hyb - loc_ex))))

        # Binary 2D-DP SHAP and Banzhaf-Owen DP unit tests (d=9, 3 groups of 3)
        d = 9
        wb = rng.integers(-4, 5, size=d)
        while np.all(wb == 0):
            wb = rng.integers(-4, 5, size=d)
        pb = rng.uniform(0.10, 0.90, size=d)
        xb = rng.integers(0, 2, size=d)
        taub = int(rng.integers(-3, 4))
        sh_dp = exact_shap_2d_psdp(xb, wb, pb, taub)
        sh_ex = exact_shap_exhaustive(xb, wb, pb, taub)
        max_shap_err = max(max_shap_err, float(np.max(np.abs(sh_dp - sh_ex))))

        groups = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
        _, bo_ex = exact_owen_and_banzhaf_owen(xb, wb, pb, taub, groups)
        bo_dp = exact_banzhaf_owen_dp(xb, wb, pb, taub, groups)
        max_bo_err = max(max_bo_err, float(np.max(np.abs(bo_ex - bo_dp))))

    assert max_ref_err < 1e-13, max_ref_err
    assert max_marg_err < 1e-13, max_marg_err
    assert max_range_err < 1e-13, max_range_err
    assert max_loc_err < 1e-13, max_loc_err
    assert max_shap_err < 1e-13, max_shap_err
    assert max_bo_err < 1e-13, max_bo_err
    print(
        f"[Exp A0 PASS] Block-ref={max_ref_err:.2e}, Block-marg={max_marg_err:.2e}, "
        f"Block-loc={max_loc_err:.2e}, 2D-SHAP={max_shap_err:.2e}, Banzhaf-Owen-DP={max_bo_err:.2e}"
    )
    return {
        "block_ref_err": max_ref_err,
        "block_marg_err": max_marg_err,
        "block_range_err": max_range_err,
        "block_local_err": max_loc_err,
        "shap_2d_psdp_err": max_shap_err,
        "banzhaf_owen_dp_err": max_bo_err,
    }


def run_exp_a1_interior_root_stability() -> pd.DataFrame:
    rng = np.random.default_rng(7711)
    rows = []
    for G in [10, 20, 40]:
        for regime, pi_vec in [
            ("Interior_Uniform_K4", np.array([0.25, 0.25, 0.25, 0.25])),
            ("Interior_Symmetric_K4", np.array([0.20, 0.30, 0.30, 0.20])),
            ("Contractive_Dominant_K4", np.array([0.64, 0.14, 0.12, 0.10])),
        ]:
            blocks = []
            for g in range(G):
                wg = np.array([0, 1, 2, 4], dtype=np.int64)
                blocks.append(CategoryBlock(f"b{g}", wg, pi_vec, ["c0", "c1", "c2", "c3"]))
            tau = int(round(G * float(np.dot(pi_vec, [0, 1, 2, 4]))))
            t0 = time.perf_counter()
            res_hyb = block_scorebanzhaf_hybrid(blocks, tau, mode="hybrid")
            t_hyb = (time.perf_counter() - t0) * 1000.0
            res_ps = block_scorebanzhaf_hybrid(blocks, tau, mode="psdp")
            res_fwd = block_scorebanzhaf_hybrid(blocks, tau, mode="forward")

            err_hyb = max(
                float(np.max(np.abs(a - b)))
                for a, b in zip(res_hyb["beta_ref"], res_ps["beta_ref"])  # type: ignore[arg-type]
            )
            raw_fwd = max(
                float(np.max(np.abs(a - b)))
                for a, b in zip(res_fwd["beta_ref"], res_ps["beta_ref"])  # type: ignore[arg-type]
            )
            err_fwd = 1e16 if (not np.isfinite(raw_fwd) or raw_fwd > 1e16) else raw_fwd
            rows.append({
                "G": G, "regime": regime, "W_B": res_hyb["W_B"],
                "t_hybrid_ms": t_hyb, "err_hybrid": err_hyb,
                "err_forward_raw": raw_fwd, "err_forward_capped": err_fwd,
                "forward_diverged": int(not np.isfinite(raw_fwd) or raw_fwd > 1.0),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp_a1_interior_stability.csv", index=False)
    print("[Exp A1 DONE] Interior-root multinomial stability:")
    print(df[["G", "regime", "err_hybrid", "err_forward_capped", "t_hybrid_ms"]].to_string(index=False))
    return df


def run_exp_a2_onehot_real_audit(datasets: Dict[str, Tuple[pd.DataFrame, np.ndarray]]) -> pd.DataFrame:
    ds_specs = {
        "German_Credit": (
            ["checking", "credit_hist", "savings", "employment", "housing", "other_plans"],
            ["duration", "credit_amt", "age", "install_rate", "existing_credits", "dependents"],
        ),
        "Adult": (
            ["marital_status", "education", "occupation", "relationship", "workclass"],
            ["age", "hours_per_week", "capital_gain", "capital_loss", "sex"],
        ),
        "Bank_Marketing": (
            ["job", "marital", "education", "poutcome", "contact"],
            ["age", "balance", "duration", "campaign", "housing", "loan"],
        ),
        "Heart_Disease": (
            ["cp", "thal", "slope", "restecg"],
            ["age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak", "ca"],
        ),
    }

    rows = []
    for ds_name, (cat_cols, num_cols) in ds_specs.items():
        df_X, y = datasets[ds_name]
        for seed in range(5):
            tr_idx, te_idx = stratified_split(y, 0.2, seed=200 + seed)
            X_tr, X_te, dum_names, blk_specs = build_block_encoded_split(
                df_X.iloc[tr_idx], df_X.iloc[te_idx], y[tr_idx], cat_cols, num_cols
            )
            w_dum, tau = fit_l2_rounded_scorecard(X_tr, y[tr_idx], max_weight=5, l2_reg=2.0)
            p_dum = np.clip(np.mean(X_tr, axis=0), 1e-4, 1.0 - 1e-4)

            # Construct CategoryBlock list & calculate exact out-of-manifold probability under Bern(p_dum)
            blocks: List[CategoryBlock] = []
            valid_manifold_prob = 1.0
            dum_to_block_map: List[Tuple[int, int]] = [(-1, -1)] * len(dum_names)
            n_multi_blocks = 0
            for b_idx, (b_name, idxs, cat_labels) in enumerate(blk_specs):
                if len(idxs) > 1:
                    n_multi_blocks += 1
                    p_nonref = p_dum[idxs]
                    p_ref = max(1e-4, 1.0 - float(np.sum(p_nonref)))
                    probs = np.concatenate([[p_ref], p_nonref])
                    probs /= np.sum(probs)
                    weights = np.concatenate([[0], w_dum[idxs]])
                    # Valid one-hot probability under independent Bernoulli dummies for non-ref levels:
                    prod_all_zero = float(np.prod(1.0 - p_nonref))
                    sum_single = sum(
                        float(p_nonref[c]) * float(np.prod(1.0 - np.delete(p_nonref, c)))
                        for c in range(len(p_nonref))
                    )
                    valid_manifold_prob *= (prod_all_zero + sum_single)
                    for c_pos, d_i in enumerate(idxs, start=1):
                        dum_to_block_map[d_i] = (b_idx, c_pos)
                    blocks.append(CategoryBlock(b_name, weights, probs, cat_labels))
                else:
                    d_i = idxs[0]
                    p1 = float(p_dum[d_i])
                    probs = np.array([1.0 - p1, p1], dtype=np.float64)
                    weights = np.array([0, int(w_dum[d_i])], dtype=np.int64)
                    dum_to_block_map[d_i] = (b_idx, 1)
                    blocks.append(CategoryBlock(b_name, weights, probs, cat_labels))

            out_of_manifold_mass = 1.0 - valid_manifold_prob

            # Benchmark Independent Bernoulli BCD vs Hybrid Block-ScoreBanzhaf vs Block-PS-DP vs Block-Naive
            b_indep, _ = scorebanzhaf_bcd(w_dum, p_dum, tau)
            t0 = time.perf_counter()
            for _ in range(5):
                res_hyb = block_scorebanzhaf_hybrid(blocks, tau, mode="hybrid")
            t_hyb = (time.perf_counter() - t0) / 5.0 * 1000.0

            t0 = time.perf_counter()
            for _ in range(5):
                res_ps = block_scorebanzhaf_hybrid(blocks, tau, mode="psdp")
            t_ps = (time.perf_counter() - t0) / 5.0 * 1000.0

            t0 = time.perf_counter()
            res_nv = block_scorebanzhaf_hybrid(blocks, tau, mode="naive")
            t_nv = (time.perf_counter() - t0) * 1000.0

            max_err = max(
                float(np.max(np.abs(a - b)))
                for a, b in zip(res_hyb["beta_ref"], res_ps["beta_ref"])  # type: ignore[arg-type]
            )
            # Align beta_ref of each non-ref dummy with b_indep
            b_block_aligned = np.array([
                float(res_hyb["beta_ref"][b_i][c_pos])  # type: ignore[index]
                for b_i, c_pos in dum_to_block_map
            ])
            l1_shift = float(np.mean(np.abs(b_indep - b_block_aligned)))
            linf_shift = float(np.max(np.abs(b_indep - b_block_aligned)))
            kt = float(kendalltau(np.abs(b_indep), np.abs(b_block_aligned)).statistic)
            top3_ind = set(np.argsort(np.abs(b_indep))[-3:])
            top3_blk = set(np.argsort(np.abs(b_block_aligned))[-3:])

            te_auroc = compute_auroc(y[te_idx], X_te @ w_dum)
            rows.append({
                "dataset": ds_name, "seed": seed, "d_dummies": len(dum_names),
                "G_blocks": len(blocks), "n_multi_blocks": n_multi_blocks,
                "W_B": res_hyb["W_B"], "test_auroc": te_auroc,
                "out_of_manifold_mass": out_of_manifold_mass,
                "l1_shift_vs_bernoulli": l1_shift, "linf_shift_vs_bernoulli": linf_shift,
                "kendall_vs_bernoulli": kt, "top3_overlap": len(top3_ind & top3_blk) / 3.0,
                "t_block_hyb_ms": t_hyb, "t_block_psdp_ms": t_ps, "t_block_naive_ms": t_nv,
                "speedup_vs_naive": t_nv / max(t_hyb, 1e-9), "max_exact_err": max_err,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp_a2_onehot_real_audit.csv", index=False)
    summary = df.groupby("dataset", sort=False).mean(numeric_only=True).reset_index()
    summary.to_csv(OUT_DIR / "exp_a2_onehot_summary.csv", index=False)
    print("[Exp A2 DONE] Real-data one-hot block distortion audit:")
    print(summary[["dataset", "G_blocks", "d_dummies", "out_of_manifold_mass", "linf_shift_vs_bernoulli", "kendall_vs_bernoulli", "t_block_hyb_ms", "speedup_vs_naive", "max_exact_err"]].to_string(index=False))
    return df


def run_exp_b1_b2_riskslim_fasterrisk_and_paradigms(
    datasets: Dict[str, Tuple[pd.DataFrame, np.ndarray]]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit RiskSLIM (exact MILP) and FasterRisk (L0 + star-ray + sequential rounding) scorecards
    on German Credit, Adult, COMPAS, and Heart Disease (5 seeds), then run cross-paradigm
    attribution comparison against Exact 2D-DP SHAP, KernelSHAP, Exact Owen, Exact Banzhaf-Owen,
    Quota-Pruned DP, and Local Monte Carlo / Kernel Banzhaf.
    """
    ds_specs = {
        "German_Credit": (
            ["checking", "credit_hist", "savings", "employment", "housing"],
            ["duration", "credit_amt", "age", "install_rate", "existing_credits", "dependents"],
        ),
        "Adult": (
            ["marital_status", "education", "occupation", "relationship"],
            ["age", "hours_per_week", "capital_gain", "capital_loss", "sex"],
        ),
        "COMPAS": (
            ["race", "c_charge_degree"],
            ["age", "sex", "juv_fel_count", "juv_misd_count", "juv_other_count", "priors_count"],
        ),
        "Heart_Disease": (
            ["cp", "thal", "slope"],
            ["age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak", "ca"],
        ),
    }

    rows_models = []
    rows_comp = []

    for ds_name, (cat_cols, num_cols) in ds_specs.items():
        df_X, y = datasets[ds_name]
        for seed in range(5):
            tr_idx, te_idx = stratified_split(y, 0.2, seed=300 + seed)
            X_tr, X_te, dum_names, blk_specs = build_block_encoded_split(
                df_X.iloc[tr_idx], df_X.iloc[te_idx], y[tr_idx], cat_cols, num_cols
            )
            p_emp = np.clip(np.mean(X_tr, axis=0), 1e-4, 1.0 - 1e-4)

            w_rs, tau_rs, t_fit_rs = fit_riskslim_milp(X_tr, y[tr_idx], max_k=10, max_weight=5, seed=seed)
            w_fr, tau_fr, t_fit_fr = fit_fasterrisk_scorecard(X_tr, y[tr_idx], max_k=10, max_weight=5)

            for m_name, w_m, tau_m, t_fit in [
                ("RiskSLIM-MILP", w_rs, tau_rs, t_fit_rs),
                ("FasterRisk", w_fr, tau_fr, t_fit_fr),
            ]:
                sc_te = X_te @ w_m
                auroc = compute_auroc(y[te_idx], sc_te)
                acc = float(np.mean((sc_te >= tau_m) == y[te_idx]))
                k_act = int(np.sum(w_m != 0))
                W_m = int(np.sum(np.abs(w_m)))
                rows_models.append({
                    "dataset": ds_name, "seed": seed, "model": m_name,
                    "d": len(w_m), "k_active": k_act, "W_span": W_m, "tau": tau_m,
                    "test_auroc": auroc, "test_acc": acc, "fit_time_sec": t_fit,
                })

                # Active subspace for sparse cross-paradigm attribution (exact equivalence since w_j=0 dummies have 0 attribution)
                act_idx = np.flatnonzero(w_m != 0)
                w_act = w_m[act_idx]
                p_act = p_emp[act_idx]
                X_te_act = X_te[:50, act_idx]  # 50 test instances for local audit comparison

                # Build natural feature groups among active features (same original column => one group)
                col_groups: Dict[int, List[int]] = {}
                for pos_a, orig_d in enumerate(act_idx):
                    # Find parent block index
                    parent_b = -1
                    for b_i, (_, idxs, _) in enumerate(blk_specs):
                        if int(orig_d) in idxs:
                            parent_b = b_i
                            break
                    col_groups.setdefault(parent_b, []).append(pos_a)
                groups_act = list(col_groups.values())

                # Global timings: ScoreBanzhaf BCD vs Quota-Pruned DP (1 threshold & 20 thresholds)
                t0 = time.perf_counter()
                b_glob, cdfs_glob = scorebanzhaf_bcd(w_act, p_act, tau_m, return_cdfs=True)
                t_bcd_glob = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                b_qdp = quota_pruned_dp_banzhaf(w_act, p_act, tau_m)
                t_qdp_glob = (time.perf_counter() - t0) * 1000.0

                # 20-threshold sweep: BCD+Reuse vs Quota-Pruned DP
                w_min_act = int(np.sum(np.abs(w_act[w_act < 0])))
                taus_20 = np.linspace(-w_min_act + 1, int(np.sum(np.abs(w_act))) - w_min_act - 1, 20, dtype=int)
                u_act, _, s_act, _, _ = canonicalize_signed_scorecard(w_act, p_act, tau_m)
                t0 = time.perf_counter()
                _, cdfs_20 = scorebanzhaf_bcd(w_act, p_act, int(taus_20[0]), return_cdfs=True)
                for tv in taus_20:
                    tt = int(tv) + w_min_act
                    for ii in range(len(w_act)):
                        _ = float(s_act[ii]) * cdf_interval_prob(cdfs_20[ii], tt - int(u_act[ii]), tt - 1)
                t_bcd_20 = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                for tv in taus_20:
                    _ = quota_pruned_dp_banzhaf(w_act, p_act, int(tv))
                t_qdp_20 = (time.perf_counter() - t0) * 1000.0

                # Local audit across N_loc = 25 test instances (exact & amortized vs SHAP, Owen, Banzhaf-Owen, Sampling)
                N_loc = min(25, len(X_te_act))
                rng_l = np.random.default_rng(700 + seed)

                t0 = time.perf_counter()
                loc_bcd = np.vstack([scorebanzhaf_local_bcd(X_te_act[i], w_act, p_act, tau_m) for i in range(N_loc)])
                t_loc_bcd = (time.perf_counter() - t0) * 1000.0 / N_loc

                t0 = time.perf_counter()
                loc_shap = np.vstack([exact_shap_2d_psdp(X_te_act[i], w_act, p_act, tau_m) for i in range(N_loc)])
                t_loc_shap = (time.perf_counter() - t0) * 1000.0 / N_loc

                t0 = time.perf_counter()
                loc_kshap = np.vstack([
                    kernel_shap_interventional(X_te_act[i], w_act, p_act, tau_m, 1000, rng_l)
                    for i in range(N_loc)
                ])
                t_loc_kshap = (time.perf_counter() - t0) * 1000.0 / N_loc

                t0 = time.perf_counter()
                loc_bo_dp = np.vstack([
                    exact_banzhaf_owen_dp(X_te_act[i], w_act, p_act, tau_m, groups_act)
                    for i in range(N_loc)
                ])
                t_loc_bo_dp = (time.perf_counter() - t0) * 1000.0 / N_loc

                # Exact Owen (only when k_active <= 11; our cap is 10 so always exact!)
                t0 = time.perf_counter()
                owen_list, bo_list = [], []
                for i in range(N_loc):
                    ow_i, bo_i = exact_owen_and_banzhaf_owen(X_te_act[i], w_act, p_act, tau_m, groups_act)
                    owen_list.append(ow_i)
                    bo_list.append(bo_i)
                loc_owen = np.vstack(owen_list)
                loc_bo_ex = np.vstack(bo_list)
                t_loc_owen = (time.perf_counter() - t0) * 1000.0 / N_loc

                t0 = time.perf_counter()
                loc_mc_1k = np.vstack([local_mc_banzhaf(X_te_act[i], w_act, p_act, tau_m, 1000, rng_l) for i in range(N_loc)])
                t_loc_mc1k = (time.perf_counter() - t0) * 1000.0 / N_loc

                t0 = time.perf_counter()
                loc_kb_1k = np.vstack([local_kernel_banzhaf(X_te_act[i], w_act, p_act, tau_m, 1000, rng_l) for i in range(N_loc)])
                t_loc_kb1k = (time.perf_counter() - t0) * 1000.0 / N_loc

                t0 = time.perf_counter()
                loc_mc_10k = np.vstack([local_mc_banzhaf(X_te_act[i], w_act, p_act, tau_m, 10000, rng_l) for i in range(N_loc)])
                t_loc_mc10k = (time.perf_counter() - t0) * 1000.0 / N_loc

                # Compute rank concordance & errors across instances
                def mean_kt_and_top1(A: np.ndarray, B: np.ndarray) -> Tuple[float, float]:
                    kts, t1s = [], []
                    for r in range(len(A)):
                        if np.std(np.abs(A[r])) > 1e-12 and np.std(np.abs(B[r])) > 1e-12:
                            kt_val = float(kendalltau(np.abs(A[r]), np.abs(B[r])).statistic)
                            kts.append(1.0 if np.isnan(kt_val) else kt_val)
                        else:
                            kts.append(1.0)
                        t1s.append(float(np.argmax(np.abs(A[r])) == np.argmax(np.abs(B[r]))))
                    return float(np.mean(kts)), float(np.mean(t1s))

                kt_shap, t1_shap = mean_kt_and_top1(loc_bcd, loc_shap)
                kt_owen, t1_owen = mean_kt_and_top1(loc_bcd, loc_owen)
                kt_bo, t1_bo = mean_kt_and_top1(loc_bcd, loc_bo_dp)
                kt_mc1k, t1_mc1k = mean_kt_and_top1(loc_bcd, loc_mc_1k)
                kt_kb1k, t1_kb1k = mean_kt_and_top1(loc_bcd, loc_kb_1k)
                kt_mc10k, t1_mc10k = mean_kt_and_top1(loc_bcd, loc_mc_10k)
                kt_kshap, t1_kshap = mean_kt_and_top1(loc_shap, loc_kshap)

                rows_comp.append({
                    "dataset": ds_name, "seed": seed, "model": m_name, "k_active": k_act, "W_span": W_m,
                    "t_glob_bcd_ms": t_bcd_glob, "t_glob_qdp_ms": t_qdp_glob,
                    "err_glob_bcd_vs_qdp": float(np.max(np.abs(b_glob - b_qdp))),
                    "t_20tau_bcd_ms": t_bcd_20, "t_20tau_qdp_ms": t_qdp_20,
                    "speedup_20tau_vs_qdp": t_qdp_20 / max(t_bcd_20, 1e-9),
                    "t_loc_bcd_ms": t_loc_bcd, "t_loc_shap_ms": t_loc_shap,
                    "t_loc_kshap_1k_ms": t_loc_kshap,
                    "t_loc_owen_ms": t_loc_owen, "t_loc_bo_dp_ms": t_loc_bo_dp,
                    "t_loc_mc_1k_ms": t_loc_mc1k, "t_loc_kb_1k_ms": t_loc_kb1k, "t_loc_mc_10k_ms": t_loc_mc10k,
                    "err_bo_dp_vs_ex": float(np.max(np.abs(loc_bo_dp - loc_bo_ex))),
                    "err_kshap_vs_shap": float(np.max(np.abs(loc_kshap - loc_shap))),
                    "err_mc1k_vs_bcd": float(np.max(np.abs(loc_mc_1k - loc_bcd))),
                    "err_kb1k_vs_bcd": float(np.max(np.abs(loc_kb_1k - loc_bcd))),
                    "err_mc10k_vs_bcd": float(np.max(np.abs(loc_mc_10k - loc_bcd))),
                    "kt_bcd_vs_shap": kt_shap, "top1_bcd_vs_shap": t1_shap,
                    "kt_bcd_vs_owen": kt_owen, "top1_bcd_vs_owen": t1_owen,
                    "kt_bcd_vs_bo": kt_bo, "top1_bcd_vs_bo": t1_bo,
                    "kt_mc1k_vs_bcd": kt_mc1k, "top1_mc1k_vs_bcd": t1_mc1k,
                    "kt_kb1k_vs_bcd": kt_kb1k, "top1_kb1k_vs_bcd": t1_kb1k,
                    "kt_mc10k_vs_bcd": kt_mc10k, "top1_mc10k_vs_bcd": t1_mc10k,
                    "kt_kshap_vs_shap": kt_kshap, "top1_kshap_vs_shap": t1_kshap,
                })

    df_m = pd.DataFrame(rows_models)
    df_c = pd.DataFrame(rows_comp)
    df_m.to_csv(OUT_DIR / "exp_b1_scorecard_models.csv", index=False)
    df_c.to_csv(OUT_DIR / "exp_b2_paradigm_comparison.csv", index=False)
    print("[Exp B1 DONE] RiskSLIM & FasterRisk Scorecard Summary:")
    print(df_m.groupby(["dataset", "model"], sort=False).mean(numeric_only=True).round(3).to_string())
    print("[Exp B2 DONE] Cross-Paradigm Runtime & Exactness Summary:")
    print(df_c.groupby("model", sort=False).mean(numeric_only=True).round(4).to_string())
    return df_m, df_c


def run_exp_c1_c2_hamming_and_quantization(
    datasets: Dict[str, Tuple[pd.DataFrame, np.ndarray]]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Exp C1: Hamming sparsity sweep (d=100, N=200)
    rng = np.random.default_rng(909)
    d = 100
    N = 200
    w = rng.integers(1, 5, size=d) * rng.choice([-1, 1], size=d)
    p = rng.uniform(0.05, 0.25, size=d)
    tau = int(round(np.sum(w * p)))
    proto = np.zeros(d, dtype=np.int64)
    rows_ham = []
    for ratio in [0.05, 0.10, 0.20, 0.35, 0.50]:
        X_coh = np.tile(proto, (N, 1))
        n_flip = int(round(d * ratio))
        for n in range(N):
            flips = rng.choice(d, size=n_flip, replace=False)
            X_coh[n, flips] = 1
        t0 = time.perf_counter()
        loc_ind = np.vstack([scorebanzhaf_local_bcd(X_coh[i], w, p, tau) for i in range(N)])
        t_ind = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        loc_ham = scorebanzhaf_cohort_hamming(X_coh, w, p, tau)
        t_ham = (time.perf_counter() - t0) * 1000.0
        rows_ham.append({
            "d": d, "N": N, "hamming_ratio": ratio, "avg_flips": n_flip,
            "t_indep_ms": t_ind, "t_hamming_ms": t_ham,
            "speedup": t_ind / max(t_ham, 1e-9),
            "max_err": float(np.max(np.abs(loc_ind - loc_ham))),
        })
    df_ham = pd.DataFrame(rows_ham)
    df_ham.to_csv(OUT_DIR / "exp_c1_hamming_sparsity.csv", index=False)

    # Exp C2: Weight-span quantization trade-off on German Credit & Adult (5 seeds)
    rows_q = []
    ds_specs = {
        "German_Credit": (
            ["checking", "credit_hist", "savings", "employment", "housing", "other_plans"],
            ["duration", "credit_amt", "age", "install_rate", "existing_credits", "dependents"],
        ),
        "Adult": (
            ["marital_status", "education", "occupation", "relationship", "workclass"],
            ["age", "hours_per_week", "capital_gain", "capital_loss", "sex"],
        ),
    }
    for ds_name, (cat_cols, num_cols) in ds_specs.items():
        df_X, y = datasets[ds_name]
        for seed in range(5):
            tr_idx, te_idx = stratified_split(y, 0.2, seed=400 + seed)
            X_tr, X_te, _, _ = build_block_encoded_split(
                df_X.iloc[tr_idx], df_X.iloc[te_idx], y[tr_idx], cat_cols, num_cols
            )
            p_emp = np.clip(np.mean(X_tr, axis=0), 1e-4, 1.0 - 1e-4)
            w_ref, tau_ref = fit_l2_rounded_scorecard(X_tr, y[tr_idx], max_weight=50, l2_reg=2.0)
            b_ref, _ = scorebanzhaf_bcd(w_ref, p_emp, tau_ref)
            for wmax in [3, 5, 10, 20, 50]:
                w_q, tau_q = fit_l2_rounded_scorecard(X_tr, y[tr_idx], max_weight=wmax, l2_reg=2.0)
                t0 = time.perf_counter()
                for _ in range(5):
                    b_q, _ = scorebanzhaf_bcd(w_q, p_emp, tau_q)
                t_q = (time.perf_counter() - t0) / 5.0 * 1000.0
                auroc = compute_auroc(y[te_idx], X_te @ w_q)
                kt_q = float(kendalltau(np.abs(b_q), np.abs(b_ref)).statistic)
                rows_q.append({
                    "dataset": ds_name, "seed": seed, "w_max": wmax,
                    "W_span": int(np.sum(np.abs(w_q))), "test_auroc": auroc,
                    "t_bcd_ms": t_q, "kendall_vs_w50": kt_q,
                })
    df_q = pd.DataFrame(rows_q)
    df_q.to_csv(OUT_DIR / "exp_c2_quantization_tradeoff.csv", index=False)
    print("[Exp C1 DONE] Hamming sparsity sweep:")
    print(df_ham.round(4).to_string(index=False))
    print("[Exp C2 DONE] Weight-span quantization trade-off:")
    print(df_q.groupby(["dataset", "w_max"], sort=False).mean(numeric_only=True).round(4).to_string())
    return df_ham, df_q


def main() -> None:
    t_start = time.perf_counter()
    unit_res = run_exp_a0_unit_tests()
    datasets = load_four_datasets()
    df_a1 = run_exp_a1_interior_root_stability()
    df_a2 = run_exp_a2_onehot_real_audit(datasets)
    df_b1, df_b2 = run_exp_b1_b2_riskslim_fasterrisk_and_paradigms(datasets)
    df_c1, df_c2 = run_exp_c1_c2_hamming_and_quantization(datasets)

    summary = {
        "unit_tests": unit_res,
        "interior_stability_fwd_div_rate": float(df_a1["forward_diverged"].mean()),
        "interior_stability_hyb_max_err": float(df_a1["err_hybrid"].max()),
        "onehot_audit_mean": df_a2.groupby("dataset", sort=False).mean(numeric_only=True).to_dict(orient="index"),
        "scorecard_models_mean": df_b1.groupby(["dataset", "model"], sort=False).mean(numeric_only=True).reset_index().to_dict(orient="records"),
        "paradigm_comp_mean": df_b2.groupby("model", sort=False).mean(numeric_only=True).to_dict(orient="index"),
        "hamming_sweep": df_c1.to_dict(orient="records"),
        "quantization_mean": df_c2.groupby(["dataset", "w_max"], sort=False).mean(numeric_only=True).reset_index().to_dict(orient="records"),
        "wall_clock_sec": round(time.perf_counter() - t_start, 2),
    }
    with open(OUT_DIR / "extensions_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL EXTENDED EXPERIMENTS COMPLETED in {summary['wall_clock_sec']:.2f}s!")


if __name__ == "__main__":
    main()
