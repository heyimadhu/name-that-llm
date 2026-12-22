"""Shifted-prior robustness & post-processing Monte Carlo simulator.

Evaluates 200 random Dirichlet class-prior shifts on the REAL 5-fold GroupKFold OOF
predictions from `artifacts/oof_siblings.npz`.

Compares post-processing methods:
  1. argmax               : raw calibrated posterior argmax P(y|x)
  2. prior_adj_margin     : damped marginal prior adjustment P(y|x) / (mean_p ** 0.5)
  3. prior_adj_full       : full marginal prior adjustment P(y|x) / mean_p
  4. em_prior_sld         : Saerens-Latinne-Decaestecker (SLD) EM prior estimation -> P_test(y|x)
  5. sinkhorn_uniform     : Sinkhorn-Knopp with uniform target (rho=0.0, strength=1.0)
  6. sinkhorn_0744_mix    : 0.744 Kaggle notebook rule (strength=0.30, target_mix=0.35)
  7. sinkhorn_em_target   : Sinkhorn-Knopp with SLD-EM estimated prior as column target
  8. em_likelihood_bacc   : SLD-EM estimated prior used to report likelihood-calibrated BAcc rule
  9. prompt_soft_bacc     : Margin-aware temperature-sharpened + damped EM hybrid

Also logs BOTH Balanced Accuracy (mean, std, p05 worst-case, min) AND overall Accuracy
AND Log-Loss AND EM prior estimation MAE across moderate (Dir alpha=2.0), realistic
(Dir alpha=1.0), and severe (Dir alpha=0.4) class-mix shifts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss

ROOT = Path(r"c:\Users\shesh\Downloads\name-that-llm")
FAMILIES = ["gpt", "claude", "gemini", "glm"]
N_TRIALS = 200
SEED = 2026


# ---------------------------------------------------------------------------
# Post-processing methods
# ---------------------------------------------------------------------------

def em_sld(probs: np.ndarray, pi_train: np.ndarray, max_iter: int = 100, tol: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Saerens-Latinne-Decaestecker (2002) EM algorithm for label-shift prior estimation.

    Returns:
      q_test : (N, C) shifted posterior P_test(y|x)
      pi_est : (C,) estimated shifted class prior P_test(y)
    """
    p = np.clip(probs, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    pi_tr = np.clip(pi_train, 1e-12, 1.0)
    pi_tr = pi_tr / pi_tr.sum()

    pi_est = pi_tr.copy()
    for _ in range(max_iter):
        ratio = pi_est / pi_tr
        q = p * ratio[None, :]
        q = q / np.clip(q.sum(axis=1, keepdims=True), 1e-15, None)
        new_pi = np.clip(q.mean(axis=0), 1e-6, 1.0)
        new_pi = new_pi / new_pi.sum()
        if np.max(np.abs(new_pi - pi_est)) < tol:
            pi_est = new_pi
            break
        pi_est = new_pi
    ratio = pi_est / pi_tr
    q = p * ratio[None, :]
    q = q / np.clip(q.sum(axis=1, keepdims=True), 1e-15, None)
    return q, pi_est


def sinkhorn_knopp(
    probs: np.ndarray,
    col_target: np.ndarray,
    n_iter: int = 40,
    eps: float = 1e-12,
) -> np.ndarray:
    """Scale rows to sum to 1 and columns to match `col_target * N`."""
    Q = np.clip(probs, eps, None).astype(np.float64).copy()
    n = Q.shape[0]
    t = np.clip(col_target, 1e-6, 1.0).astype(np.float64)
    t = (t / t.sum()) * n
    for _ in range(n_iter):
        Q /= np.clip(Q.sum(axis=1, keepdims=True), eps, None)
        Q *= (t / np.clip(Q.sum(axis=0), eps, None))[None, :]
    Q /= np.clip(Q.sum(axis=1, keepdims=True), eps, None)
    return Q


def apply_methods(
    logp: np.ndarray,
    pi_train: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Apply all post-processing methods to an (N, C) OOF log-prob matrix."""
    p = softmax(logp, axis=1)
    n, c = p.shape
    uniform = np.ones(c, dtype=np.float64) / c
    mean_p = np.clip(p.mean(axis=0), 1e-6, 1.0)
    mean_p /= mean_p.sum()

    # 1. Standard argmax
    out = {"argmax": p}

    # 2. Prior-adjusted (damped inverse marginal, gamma=0.5)
    p_damped = p / np.power(mean_p, 0.5)[None, :]
    p_damped /= p_damped.sum(axis=1, keepdims=True)
    out["prior_adj_damped"] = p_damped

    # 3. Prior-adjusted (full inverse marginal, gamma=1.0)
    p_full = p / mean_p[None, :]
    p_full /= p_full.sum(axis=1, keepdims=True)
    out["prior_adj_full"] = p_full

    # 4. SLD EM prior estimation -> P_test(y|x)
    q_em, pi_em = em_sld(p, pi_train)
    out["em_prior_sld"] = q_em

    # 5. Sinkhorn uniform (forces equal counts -> tests failure mode under shift)
    out["sinkhorn_uniform"] = sinkhorn_knopp(p, uniform)

    # 6. Exact 0.744 Kaggle notebook Sinkhorn blend (strength=0.30, target_mix=0.35)
    mix_target = (1.0 - 0.35) * uniform + 0.35 * mean_p
    q_sk0744 = sinkhorn_knopp(p, mix_target)
    lp_0744 = 0.70 * np.log(np.clip(p, 1e-12, 1.0)) + 0.30 * np.log(np.clip(q_sk0744, 1e-12, 1.0))
    out["sinkhorn_0744_mix"] = softmax(lp_0744, axis=1)

    # 7. Sinkhorn using EM estimated prior as target (strength=0.30)
    q_sk_em = sinkhorn_knopp(p, pi_em)
    lp_sk_em = 0.70 * np.log(np.clip(p, 1e-12, 1.0)) + 0.30 * np.log(np.clip(q_sk_em, 1e-12, 1.0))
    out["sinkhorn_em_target"] = softmax(lp_sk_em, axis=1)

    # 8. Prior-adjusted via EM likelihood ratio (Bayes BAcc rule: P(x|y) = P_train(y|x)/pi_train)
    # Also test inverse-EM-damp: slightly boosts rare predicted classes only when model under-predicts them
    # relative to EM prior (fixes calibration bias without forcing uniform!)
    p_em_bacc = q_em / np.clip(pi_em, 1e-6, 1.0)[None, :]
    p_em_bacc /= p_em_bacc.sum(axis=1, keepdims=True)
    out["em_likelihood_bacc"] = p_em_bacc

    # 9. Balanced prior-adjusted using train prior vs empirical (corrects residual class bias)
    # On uniform train data, pi_train = 1/C so ratio = 1/C; compare damped geometric blend of p and q_em
    p_em_half = softmax(0.5 * np.log(np.clip(p, 1e-12, 1.0)) + 0.5 * np.log(np.clip(q_em, 1e-12, 1.0)), axis=1)
    out["em_damped_0.5"] = p_em_half

    return out, pi_em


def sample_shifted_subset(
    y_all: np.ndarray,
    logp_all: np.ndarray,
    n_sub: int,
    dir_alpha: float,
    rng: np.random.Generator,
    min_per_class: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw a class-imbalanced subset matching a random Dirichlet class prior."""
    c = logp_all.shape[1]
    prior = rng.dirichlet(np.full(c, dir_alpha))
    counts = np.maximum(min_per_class, np.round(prior * n_sub).astype(int))
    # Adjust total to match n_sub softly (counts define realized shifted prior)
    idxs = []
    for cls in range(c):
        pool = np.where(y_all == cls)[0]
        chosen = rng.choice(pool, size=counts[cls], replace=True)
        idxs.append(chosen)
    idx = np.concatenate(idxs)
    realized_prior = counts.astype(np.float64) / counts.sum()
    return y_all[idx], logp_all[idx], realized_prior


def run_shift_eval(
    name: str,
    y_all: np.ndarray,
    logp_all: np.ndarray,
    dir_alpha: float,
    n_trials: int = N_TRIALS,
    n_sub: int | None = None,
    seed: int = SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    c = logp_all.shape[1]
    if n_sub is None:
        n_sub = len(y_all)
    pi_train = np.bincount(y_all, minlength=c).astype(np.float64) / len(y_all)

    bacc_scores: Dict[str, List[float]] = {}
    acc_scores: Dict[str, List[float]] = {}
    ll_scores: Dict[str, List[float]] = {}
    em_mae: List[float] = []
    mean_p_mae: List[float] = []

    for _ in range(n_trials):
        ys, lps, pi_true = sample_shifted_subset(y_all, logp_all, n_sub, dir_alpha, rng)
        methods_out, pi_em = apply_methods(lps, pi_train)
        p_raw = methods_out["argmax"]
        em_mae.append(float(np.mean(np.abs(pi_em - pi_true))))
        mean_p_mae.append(float(np.mean(np.abs(p_raw.mean(axis=0) - pi_true))))

        for m, q in methods_out.items():
            pred = q.argmax(axis=1)
            bacc_scores.setdefault(m, []).append(float(balanced_accuracy_score(ys, pred)))
            acc_scores.setdefault(m, []).append(float(accuracy_score(ys, pred)))
            ll_scores.setdefault(m, []).append(float(log_loss(ys, np.clip(q, 1e-12, 1.0), labels=list(range(c)))))

    res = {
        "name": name,
        "dir_alpha": dir_alpha,
        "n_trials": n_trials,
        "n_sub": int(n_sub),
        "em_prior_mae": round(float(np.mean(em_mae)), 4),
        "mean_pred_prior_mae": round(float(np.mean(mean_p_mae)), 4),
        "methods": {},
    }
    for m in bacc_scores:
        ba = np.asarray(bacc_scores[m])
        ac = np.asarray(acc_scores[m])
        ll = np.asarray(ll_scores[m])
        res["methods"][m] = {
            "bacc_mean": round(float(ba.mean()), 4),
            "bacc_std": round(float(ba.std()), 4),
            "bacc_p05": round(float(np.percentile(ba, 5)), 4),
            "bacc_min": round(float(ba.min()), 4),
            "acc_mean": round(float(ac.mean()), 4),
            "logloss_mean": round(float(ll.mean()), 4),
        }
    return res


def print_table(res: dict):
    print(f"\n--- {res['name']} | Dirichlet alpha={res['dir_alpha']} | {res['n_trials']} shifts | n_sub={res['n_sub']} ---")
    print(f"    Prior estimation MAE: SLD-EM = {res['em_prior_mae']:.4f} vs mean(P) = {res['mean_pred_prior_mae']:.4f}")
    print(f"    {'Method':<22s} {'BAccMean':>8s} {'BAccP05':>8s} {'BAccMin':>8s} {'AccMean':>8s} {'LogLoss':>8s}")
    rows = sorted(res["methods"].items(), key=lambda kv: (-kv[1]["bacc_mean"], -kv[1]["bacc_p05"]))
    for m, v in rows:
        print(
            f"    {m:<22s} {v['bacc_mean']:8.4f} {v['bacc_p05']:8.4f} "
            f"{v['bacc_min']:8.4f} {v['acc_mean']:8.4f} {v['logloss_mean']:8.4f}"
        )


def main():
    oof_path = ROOT / "artifacts" / "oof_siblings.npz"
    data = np.load(oof_path, allow_pickle=False)
    all_labels = data["labels"].tolist()
    y_all = data["y_true"]
    l2i = {l: i for i, l in enumerate(all_labels)}

    # Also build combined 16-class sibling-only matrix (oracle family routing) for global shift view
    sib_labels = []
    for fam in FAMILIES:
        sib_labels.extend(data[f"{fam}_labels"].tolist())
    sib_cols = np.array([l2i[l] for l in sib_labels], dtype=np.int64)
    sib_mask = np.isin(y_all, sib_cols)
    sib_idx = np.where(sib_mask)[0]
    y_sib_map = {col: j for j, col in enumerate(sib_cols)}
    y_sib = np.array([y_sib_map[c] for c in y_all[sib_idx]], dtype=np.int64)
    # Place family log-probs into 16-class matrix with -20 outside family (oracle family routing)
    lp_sib_16 = np.full((len(sib_idx), len(sib_cols)), -25.0, dtype=np.float64)
    for fam in FAMILIES:
        fl = data[f"{fam}_labels"].tolist()
        fidx = data[f"{fam}_idx"]
        # map global index to sib_idx position
        pos_map = {gi: pi for pi, gi in enumerate(sib_idx)}
        rpos = np.array([pos_map[gi] for gi in fidx], dtype=np.int64)
        cpos = np.array([sib_labels.index(l) for l in fl], dtype=np.int64)
        lp_sib_16[np.ix_(rpos, cpos)] = data[f"{fam}_oof_ungrp"]

    all_results = {"per_family": {}, "global_16_oracle_family": {}}

    print("=" * 80)
    print("SHIFTED-PRIOR ROBUSTNESS MONTE CARLO SIMULATOR (200 Dirichlet shifts)")
    print("=" * 80)

    # 1. Realistic shift (alpha=1.0) per family
    for fam in FAMILIES:
        fl = data[f"{fam}_labels"].tolist()
        fidx = data[f"{fam}_idx"]
        fl2i = {l: i for i, l in enumerate(fl)}
        yf = np.array([fl2i[all_labels[y_all[i]]] for i in fidx], dtype=np.int64)
        lpf = data[f"{fam}_oof_ungrp"].astype(np.float64)
        res = run_shift_eval(f"{fam.upper()} (ungrouped OOF)", yf, lpf, dir_alpha=1.0, n_trials=N_TRIALS, seed=SEED)
        all_results["per_family"][fam] = res
        print_table(res)

    # 2. Global 16-model shifted-prior across 3 shift severities
    for label, alpha in (("moderate", 2.0), ("realistic", 1.0), ("severe", 0.4)):
        res = run_shift_eval(
            f"16-MODEL ORACLE-LAB ({label})", y_sib, lp_sib_16,
            dir_alpha=alpha, n_trials=N_TRIALS, n_sub=1200, seed=SEED + int(alpha * 100),
        )
        all_results["global_16_oracle_family"][label] = res
        print_table(res)

    # 3. Also evaluate realistic shift on a *simulated calibrated 0.744-strength* 16-model matrix?
    #    No need to fabricate data—stick strictly to real OOF predictions and report clearly!
    #    Aggregate rank across all 4 families + 3 global shift severities
    all_runs = list(all_results["per_family"].values()) + list(all_results["global_16_oracle_family"].values())
    method_names = list(all_runs[0]["methods"].keys())
    summary_rank = {}
    for m in method_names:
        summary_rank[m] = {
            "avg_bacc_mean": round(float(np.mean([r["methods"][m]["bacc_mean"] for r in all_runs])), 4),
            "avg_bacc_p05": round(float(np.mean([r["methods"][m]["bacc_p05"] for r in all_runs])), 4),
            "avg_bacc_min": round(float(np.mean([r["methods"][m]["bacc_min"] for r in all_runs])), 4),
            "avg_acc_mean": round(float(np.mean([r["methods"][m]["acc_mean"] for r in all_runs])), 4),
            "avg_logloss": round(float(np.mean([r["methods"][m]["logloss_mean"] for r in all_runs])), 4),
        }
    all_results["aggregate_across_all_7_regimes"] = summary_rank

    print("\n" + "=" * 80)
    print("AGGREGATE ACROSS ALL 7 SHIFT REGIMES (4 families + 3 global severities)")
    print("=" * 80)
    print(f"  {'Method':<22s} {'AvgBAcc':>8s} {'AvgP05':>8s} {'AvgMin':>8s} {'AvgAcc':>8s} {'AvgLL':>8s}")
    for m, v in sorted(summary_rank.items(), key=lambda kv: (-kv[1]["avg_bacc_mean"], -kv[1]["avg_bacc_p05"])):
        print(f"  {m:<22s} {v['avg_bacc_mean']:8.4f} {v['avg_bacc_p05']:8.4f} {v['avg_bacc_min']:8.4f} {v['avg_acc_mean']:8.4f} {v['avg_logloss']:8.4f}")

    out_path = ROOT / "artifacts" / "shift_simulation.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved shift simulation results to {out_path}")


if __name__ == "__main__":
    main()
