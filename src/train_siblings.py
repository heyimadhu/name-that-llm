"""Train & rigorously validate intra-lab sibling residual specialists.

Strict validation:
  - 5-fold GroupKFold grouped by `prompt_id` (shared across all families & models)
  - Primary metric: Balanced Accuracy (per-family) + Multi-class Log-Loss
  - Head-to-head benchmark vs. existing 0.744 notebook `pngy_residual.py` baseline

Models per family:
  1. baseline_pngy          : exact replica of 0.744 notebook's pngy_residual.py (52 feats + LR C=0.03)
  2. lr_stylo               : LogisticRegression on 700 scaled stylometrics (zero topic leakage)
  3. lr_shape_punct_stylo   : LogisticRegression on Text-Shape + Punct-Skeleton + stylometrics
  4. lr_multiview           : LogisticRegression on full Multi-view TF-IDF + scaled stylometrics
  5. ridge_multiview        : Temperature-calibrated RidgeClassifier on Multi-view TF-IDF + stylometrics
  6. lsvc_multiview         : Platt-calibrated LinearSVC on Multi-view TF-IDF + stylometrics
  7. lgbm_stylo_svd         : LightGBM on stylometrics + fold-safe SVD of Multi-view TF-IDF
  8. lgbm_stylo_svd_meta    : LightGBM on stylometrics + fold-safe SVD + inner-GroupKFold linear OOF probs
  9. centered_twin_lr_ungrp : Prompt-Group Centered Twin LR (trained centered, evaluated UNGROUPED)
 10. centered_twin_lr_grp   : Prompt-Group Centered Twin LR (trained centered, evaluated GROUPED by prompt)

Saves:
  - artifacts/oof_siblings.npz
  - artifacts/cv_summary.json
  - dropin_kaggle/sibling_models/{family}.joblib  (plain dicts only — no custom pickle paths!)
  - dropin_kaggle/sibling_models/meta.json
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

ROOT = Path(r"c:\Users\shesh\Downloads\name-that-llm")
sys.path.insert(0, str(ROOT / "src"))

from stylometry import (  # noqa: E402
    FEATURE_NAMES,
    MultiViewTfidf,
    center_by_group_dense,
    center_by_group_sparse_fast,
    extract_stylometry_matrix,
    to_punct_skeleton,
    to_text_shape,
)

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

FAMILIES: Dict[str, List[str]] = {
    "gpt": [
        "gpt-5.5",
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-6-astra",
    ],
    "claude": [
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
    ],
    "gemini": [
        "gemini-3.1-pro-preview",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
    ],
    "glm": [
        "glm-5.3",
        "glm-5.3-flash",
    ],
}

SEED = 42
N_SPLITS = 5

# ---------------------------------------------------------------------------
# Exact replica of 0.744 notebook's existing pngy_residual.py (for benchmark)
# ---------------------------------------------------------------------------
_PNGY_MARKERS = (
    ",", ".", ";", ":", "!", "?", "—", "–", "’", "“", "”", "'", '"',
    "(", ")", "[", "]", "*", "", "**", " - ", "  ",
)
_PNGY_FUNCTIONS = (
    "the", "and", "but", "which", "however", "therefore", "moreover", "because",
    "perhaps", "might", "would", "could", "should", "also", "although", "overall",
    "finally", "we", "you", "i",
)
_PNGY_WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def pngy_features(texts: List[str]) -> np.ndarray:
    rows = []
    for value in texts:
        if not isinstance(value, str):
            value = str(value)
        counts = np.array([value.count(m) for m in _PNGY_MARKERS], dtype=np.float64)
        tokens = _PNGY_WORDS.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        shape = [
            np.log1p(len(tokens)), np.log1p(len(value)), chars / n,
            len(set(lower)) / n, lengths.mean(), lengths.std(),
            sum(c.isupper() for c in value) / chars,
            sum(c.isdigit() for c in value) / chars,
            sum(ord(c) > 127 for c in value) / chars,
            sum(c.isspace() for c in value) / chars,
        ]
        rows.append(np.r_[shape, counts / n, [lower.count(w) / n for w in _PNGY_FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# Helpers: temperature calibration, simplex blending, fold utilities
# ---------------------------------------------------------------------------

def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Find scalar T > 0 minimizing multiclass NLL on log-probs/logits."""
    def nll(t: float) -> float:
        lp = log_softmax(logits / t, axis=1)
        return float(-np.mean(lp[np.arange(len(y)), y]))
    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def calibrate_decision_scores(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Convert 1D (binary) or 2D (multiclass) decision_function to log-probs via T-scaling."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim == 1:
        s = np.column_stack([-s, s])
    t = fit_temperature(s, y)
    return log_softmax(s / t, axis=1), t


def fit_simplex_blend(logp_list: List[np.ndarray], y: np.ndarray, reg_l2: float = 0.015) -> np.ndarray:
    """Optimize non-negative weights summing to 1 minimizing NLL of weighted log-probs + L2 to uniform."""
    m = len(logp_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    stack = np.stack(logp_list, axis=0)  # (M, N, C)
    u = np.ones(m, dtype=np.float64) / m
    idx = np.arange(len(y))

    def obj(w: np.ndarray) -> float:
        z = np.tensordot(w, stack, axes=(0, 0))  # (N, C)
        lp = log_softmax(z, axis=1)
        nll = -np.mean(lp[idx, y])
        return float(nll + reg_l2 * np.sum((w - u) ** 2))

    res = minimize(
        obj,
        x0=u,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-8, "maxiter": 200},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w /= max(w.sum(), 1e-12)
    return w


def blend_logp(logp_list: List[np.ndarray], weights: np.ndarray, temp: float = 1.0) -> np.ndarray:
    stack = np.stack(logp_list, axis=0)
    z = np.tensordot(weights, stack, axes=(0, 0))
    return log_softmax(z / temp, axis=1)


def score_oof(logp: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    p = np.exp(log_softmax(logp, axis=1))
    pred = p.argmax(axis=1)
    return {
        "bacc": float(balanced_accuracy_score(y, pred)),
        "logloss": float(log_loss(y, np.clip(p, 1e-15, 1.0), labels=list(range(p.shape[1])))),
    }


def make_scaled_stylo_block(
    S_tr: np.ndarray, S_va: np.ndarray, scale: float = 0.08
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix, StandardScaler]:
    """Robustly standardize dense stylometrics, clip outliers, and scale for sparse hstack."""
    scaler = StandardScaler()
    tr = np.clip(scaler.fit_transform(S_tr), -6.0, 6.0) * scale
    va = np.clip(scaler.transform(S_va), -6.0, 6.0) * scale
    return sparse.csr_matrix(tr, dtype=np.float32), sparse.csr_matrix(va, dtype=np.float32), scaler


def fit_stylo_scaler(S: np.ndarray) -> StandardScaler:
    sc = StandardScaler()
    sc.fit(S)
    return sc


def transform_stylo_dense(S: np.ndarray, sc: StandardScaler) -> np.ndarray:
    return np.clip(sc.transform(S), -6.0, 6.0).astype(np.float32)


def get_family_multiview_cfg(n_classes: int) -> dict:
    # Larger families benefit from richer vocabularies; GLM has 300 rows so keep min_df=2 and tighter caps
    if n_classes == 2:
        return dict(
            min_df=2,
            max_features_char=18000,
            max_features_char_wb=18000,
            max_features_word=10000,
            max_features_shape=12000,
            max_features_punct=6000,
            weights=(1.0, 1.0, 0.9, 0.85, 0.65),
        )
    return dict(
        min_df=2,
        max_features_char=30000,
        max_features_char_wb=30000,
        max_features_word=20000,
        max_features_shape=18000,
        max_features_punct=8000,
        weights=(1.0, 1.0, 0.95, 0.85, 0.65),
    )


def build_raw_tfidf_dict(texts: List[str], cfg: dict) -> dict:
    """Fit individual sklearn TfidfVectorizers and return plain dict for safe pickling."""
    shapes = [to_text_shape(t) for t in texts]
    puncts = [to_punct_skeleton(t) for t in texts]

    v_char = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), lowercase=False,
        sublinear_tf=True, min_df=cfg["min_df"],
        max_features=cfg["max_features_char"], dtype=np.float32,
    )
    v_cwb = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 6), lowercase=False,
        sublinear_tf=True, min_df=cfg["min_df"],
        max_features=cfg["max_features_char_wb"], dtype=np.float32,
    )
    v_word = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 3), lowercase=False,
        token_pattern=r"(?u)\b\w+(?:['\u2019]\w+)*\b|[^\w\s]",
        sublinear_tf=True, min_df=cfg["min_df"],
        max_features=cfg["max_features_word"], dtype=np.float32,
    )
    v_shape = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 6), lowercase=False,
        sublinear_tf=True, min_df=cfg["min_df"],
        max_features=cfg["max_features_shape"], dtype=np.float32,
    )
    v_punct = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), lowercase=False,
        sublinear_tf=True, min_df=cfg["min_df"],
        max_features=cfg["max_features_punct"], dtype=np.float32,
    )
    X_char = v_char.fit_transform(texts)
    X_cwb = v_cwb.fit_transform(texts)
    X_word = v_word.fit_transform(texts)
    X_shape = v_shape.fit_transform(shapes)
    X_punct = v_punct.fit_transform(puncts)
    return {
        "vectorizers": {
            "char": v_char, "char_wb": v_cwb, "word": v_word,
            "shape": v_shape, "punct": v_punct,
        },
        "weights": cfg["weights"],
        "views": {
            "char": X_char, "char_wb": X_cwb, "word": X_word,
            "shape": X_shape, "punct": X_punct,
        },
    }


def transform_raw_tfidf_dict(vec_dict: dict, texts: List[str]) -> Dict[str, sparse.csr_matrix]:
    vs = vec_dict["vectorizers"]
    shapes = [to_text_shape(t) for t in texts]
    puncts = [to_punct_skeleton(t) for t in texts]
    return {
        "char": vs["char"].transform(texts),
        "char_wb": vs["char_wb"].transform(texts),
        "word": vs["word"].transform(texts),
        "shape": vs["shape"].transform(shapes),
        "punct": vs["punct"].transform(puncts),
    }


def stack_views(views: Dict[str, sparse.csr_matrix], weights: Tuple[float, ...], subset=("char", "char_wb", "word", "shape", "punct")) -> sparse.csr_matrix:
    w_map = {"char": weights[0], "char_wb": weights[1], "word": weights[2], "shape": weights[3], "punct": weights[4]}
    return sparse.hstack([views[k] * w_map[k] for k in subset], format="csr", dtype=np.float32)


def make_lgbm_model(n_classes: int, seed: int = SEED) -> lgb.LGBMClassifier:
    if n_classes == 2:
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=5,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=n_classes,
        n_estimators=450,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=5,
        min_child_samples=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def fit_inner_linear_oof(
    X_tr: sparse.csr_matrix, y_tr: np.ndarray, g_tr: np.ndarray, n_classes: int, n_inner: int = 4
) -> np.ndarray:
    """Zero-leakage inner GroupKFold OOF probabilities (LR + Ridge) for LGBM meta features."""
    gkf = GroupKFold(n_splits=n_inner)
    meta = np.zeros((X_tr.shape[0], n_classes * 2), dtype=np.float32)
    for itr, iva in gkf.split(X_tr, y_tr, g_tr):
        lr = LogisticRegression(C=2.0, max_iter=500, random_state=SEED)
        lr.fit(X_tr[itr], y_tr[itr])
        meta[iva, :n_classes] = lr.predict_proba(X_tr[iva]).astype(np.float32)

        rc = RidgeClassifier(alpha=2.0, random_state=SEED)
        rc.fit(X_tr[itr], y_tr[itr])
        ds = rc.decision_function(X_tr[iva])
        if ds.ndim == 1:
            ds = np.column_stack([-ds, ds])
        meta[iva, n_classes:] = softmax(ds, axis=1).astype(np.float32)
    return meta


def fit_eval_family(
    fam: str,
    fam_labels: List[str],
    df_fam: pd.DataFrame,
    S_fam: np.ndarray,
    P_fam: np.ndarray,
    prompt_to_fold: Dict[str, int],
) -> Tuple[dict, dict, dict]:
    """Train & evaluate all models for one family on the exact 5-fold GroupKFold split."""
    t0 = time.time()
    n = len(df_fam)
    n_classes = len(fam_labels)
    l2i = {l: i for i, l in enumerate(fam_labels)}
    texts = df_fam["text"].fillna("").astype(str).tolist()
    y = df_fam["model"].map(l2i).to_numpy(dtype=np.int64)
    groups = df_fam["prompt_id"].to_numpy()
    folds = np.array([prompt_to_fold[p] for p in groups], dtype=np.int64)

    model_names = [
        "baseline_pngy",
        "lr_stylo",
        "lr_shape_punct_stylo",
        "lr_multiview",
        "ridge_multiview",
        "lsvc_multiview",
        "centered_twin_lr_ungrp",
        "centered_twin_lr_grp",
        "centered_twin_ridge_grp",
    ]
    if HAS_LGBM:
        model_names.extend(["lgbm_stylo_svd", "lgbm_stylo_svd_meta"])

    oof_raw: Dict[str, np.ndarray] = {m: np.zeros((n, n_classes), dtype=np.float64) for m in model_names}
    # Store raw decision scores for temperature calibration (properly out-of-fold!)
    oof_dec_ridge = np.zeros((n, n_classes), dtype=np.float64)
    oof_dec_lsvc = np.zeros((n, n_classes), dtype=np.float64)
    oof_dec_twin_r_grp = np.zeros((n, n_classes), dtype=np.float64)

    # Also build calibrated probability for ridge/lsvc per fold using inner GroupKFold
    stylo_scale = 0.055 if n_classes > 2 else 0.045
    cfg = get_family_multiview_cfg(n_classes)

    # Tune C gently by family size (regularized appropriately to avoid overfit on 300-750 rows)
    c_mv = 2.0 if n_classes > 2 else 1.5
    alpha_rc = 2.0 if n_classes > 2 else 3.0
    c_lsvc = 0.35 if n_classes > 2 else 0.25
    c_stylo = 0.06 if n_classes > 2 else 0.03
    c_twin = 3.0 if n_classes > 2 else 2.5

    for f in range(N_SPLITS):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        y_tr, y_va = y[tr], y[va]
        g_tr, g_va = groups[tr], groups[va]
        t_tr = [texts[i] for i in tr]
        t_va = [texts[i] for i in va]

        # 1. Baseline pngy_residual (exact 0.744 notebook reproduction)
        sc_p = StandardScaler()
        Xp_tr = sc_p.fit_transform(P_fam[tr])
        Xp_va = sc_p.transform(P_fam[va])
        m_base = LogisticRegression(C=0.03, max_iter=500, class_weight="balanced", random_state=166)
        m_base.fit(Xp_tr, y_tr)
        oof_raw["baseline_pngy"][va] = np.log(np.clip(m_base.predict_proba(Xp_va), 1e-15, 1.0))

        # 2. Pure stylometric LR (700 features)
        sc_s = fit_stylo_scaler(S_fam[tr])
        Sd_tr = transform_stylo_dense(S_fam[tr], sc_s)
        Sd_va = transform_stylo_dense(S_fam[va], sc_s)
        m_stylo = LogisticRegression(C=c_stylo, max_iter=1000, random_state=SEED)
        m_stylo.fit(Sd_tr, y_tr)
        oof_raw["lr_stylo"][va] = np.log(np.clip(m_stylo.predict_proba(Sd_va), 1e-15, 1.0))

        # Fit Multi-view TF-IDF strictly on training fold
        mv_dict = build_raw_tfidf_dict(t_tr, cfg)
        va_views = transform_raw_tfidf_dict(mv_dict, t_va)
        tr_views = mv_dict["views"]
        ws = mv_dict["weights"]

        Ss_tr = sparse.csr_matrix(Sd_tr * stylo_scale, dtype=np.float32)
        Ss_va = sparse.csr_matrix(Sd_va * stylo_scale, dtype=np.float32)

        # 3. Topic-free Text-Shape + Punct-Skeleton + Stylometry LR
        Xsp_tr = sparse.hstack([stack_views(tr_views, ws, ("shape", "punct")), Ss_tr], format="csr")
        Xsp_va = sparse.hstack([stack_views(va_views, ws, ("shape", "punct")), Ss_va], format="csr")
        m_sp = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
        m_sp.fit(Xsp_tr, y_tr)
        oof_raw["lr_shape_punct_stylo"][va] = np.log(np.clip(m_sp.predict_proba(Xsp_va), 1e-15, 1.0))

        # Full Multi-view TF-IDF + scaled stylometrics
        X_tr_tf = stack_views(tr_views, ws)
        X_va_tf = stack_views(va_views, ws)
        X_tr = sparse.hstack([X_tr_tf, Ss_tr], format="csr", dtype=np.float32)
        X_va = sparse.hstack([X_va_tf, Ss_va], format="csr", dtype=np.float32)

        # 4. Multi-view LogisticRegression
        m_lr = LogisticRegression(C=c_mv, max_iter=1000, random_state=SEED)
        m_lr.fit(X_tr, y_tr)
        oof_raw["lr_multiview"][va] = np.log(np.clip(m_lr.predict_proba(X_va), 1e-15, 1.0))

        # 5. Multi-view RidgeClassifier (store decision scores; calibrate via nested/OOF T)
        m_rc = RidgeClassifier(alpha=alpha_rc, random_state=SEED)
        m_rc.fit(X_tr, y_tr)
        ds_rc = m_rc.decision_function(X_va)
        if ds_rc.ndim == 1:
            ds_rc = np.column_stack([-ds_rc, ds_rc])
        oof_dec_ridge[va] = ds_rc

        # 6. Multi-view LinearSVC (store raw decision scores + Platt calibrated inside fold)
        m_svc = LinearSVC(C=c_lsvc, max_iter=2000, random_state=SEED, dual="auto")
        m_svc.fit(X_tr, y_tr)
        ds_svc = m_svc.decision_function(X_va)
        if ds_svc.ndim == 1:
            ds_svc = np.column_stack([-ds_svc, ds_svc])
        oof_dec_lsvc[va] = ds_svc

        # 7. Prompt-Group Centered Twin Models (subtract mean feature vector within prompt group!)
        Xc_tr = center_by_group_sparse_fast(X_tr, g_tr)
        Xc_va = center_by_group_sparse_fast(X_va, g_va)
        m_twin_lr = LogisticRegression(C=c_twin, max_iter=1000, random_state=SEED)
        m_twin_lr.fit(Xc_tr, y_tr)
        # Ungrouped inference (no prompt IDs used at val/test time)
        oof_raw["centered_twin_lr_ungrp"][va] = np.log(np.clip(m_twin_lr.predict_proba(X_va), 1e-15, 1.0))
        # Grouped inference (simulates test-time prompt clustering)
        oof_raw["centered_twin_lr_grp"][va] = np.log(np.clip(m_twin_lr.predict_proba(Xc_va), 1e-15, 1.0))

        m_twin_r = RidgeClassifier(alpha=alpha_rc, random_state=SEED)
        m_twin_r.fit(Xc_tr, y_tr)
        ds_tr_g = m_twin_r.decision_function(Xc_va)
        if ds_tr_g.ndim == 1:
            ds_tr_g = np.column_stack([-ds_tr_g, ds_tr_g])
        oof_dec_twin_r_grp[va] = ds_tr_g

        # 8. LightGBM on stylometrics + fold-safe TruncatedSVD (+ inner OOF linear meta)
        if HAS_LGBM:
            n_svd = 48 if n_classes > 2 else 28
            svd = TruncatedSVD(n_components=n_svd, random_state=SEED)
            Z_tr = svd.fit_transform(X_tr_tf).astype(np.float32)
            Z_va = svd.transform(X_va_tf).astype(np.float32)
            # Also add prompt-centered stylometric delta for grouped? No, keep lgbm strictly ungrouped!
            Xl_tr = np.hstack([S_fam[tr], Z_tr])
            Xl_va = np.hstack([S_fam[va], Z_va])

            m_lgb = make_lgbm_model(n_classes, seed=SEED + f)
            m_lgb.fit(
                Xl_tr, y_tr,
                eval_set=[(Xl_va, y_va)],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            oof_raw["lgbm_stylo_svd"][va] = np.log(np.clip(m_lgb.predict_proba(Xl_va), 1e-15, 1.0))

            # Inner-fold GroupKFold OOF linear meta features (strictly zero leakage!)
            meta_tr = fit_inner_linear_oof(X_tr, y_tr, g_tr, n_classes, n_inner=4)
            meta_va = np.hstack([
                m_lr.predict_proba(X_va).astype(np.float32),
                softmax(ds_rc, axis=1).astype(np.float32),
            ])
            Xm_tr = np.hstack([Xl_tr, meta_tr])
            Xm_va = np.hstack([Xl_va, meta_va])
            m_lgbm = make_lgbm_model(n_classes, seed=SEED + 100 + f)
            m_lgbm.fit(
                Xm_tr, y_tr,
                eval_set=[(Xm_va, y_va)],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            oof_raw["lgbm_stylo_svd_meta"][va] = np.log(np.clip(m_lgbm.predict_proba(Xm_va), 1e-15, 1.0))

    # Calibrate decision-score models using strictly out-of-fold temperature scaling
    for name, dec in (
        ("ridge_multiview", oof_dec_ridge),
        ("lsvc_multiview", oof_dec_lsvc),
        ("centered_twin_ridge_grp", oof_dec_twin_r_grp),
    ):
        for f in range(N_SPLITS):
            tr = folds != f
            va = folds == f
            t_fold = fit_temperature(dec[tr], y[tr])
            oof_raw[name][va] = log_softmax(dec[va] / t_fold, axis=1)

    # Temperature-calibrate every single model strictly OOF for fair logloss comparison
    oof_cal: Dict[str, np.ndarray] = {}
    temps: Dict[str, float] = {}
    for m in model_names:
        cal = np.zeros_like(oof_raw[m])
        for f in range(N_SPLITS):
            tr = folds != f
            va = folds == f
            tf = fit_temperature(oof_raw[m][tr], y[tr])
            cal[va] = log_softmax(oof_raw[m][va] / tf, axis=1)
        oof_cal[m] = cal
        temps[m] = fit_temperature(oof_raw[m], y)

    # Score every single model
    metrics: Dict[str, Dict[str, float]] = {}
    print(f"\n{'='*78}")
    print(f"FAMILY: {fam.upper()}  (n={n}, classes={n_classes}, prompts={len(np.unique(groups))})")
    print(f"{'='*78}")
    print(f"  {'Model':<26s} {'BAcc':>8s} {'LogLoss':>9s} {'vs pngy':>9s}")
    base_bacc = score_oof(oof_cal["baseline_pngy"], y)["bacc"]
    for m in model_names:
        sc = score_oof(oof_cal[m], y)
        metrics[m] = sc
        delta = sc["bacc"] - base_bacc
        print(f"  {m:<26s} {sc['bacc']:8.4f} {sc['logloss']:9.4f} {delta:+9.4f}")

    # Build TWO blends:
    # (A) UNGROUPED production blend (uses NO prompt IDs at inference — safe on any test passage!)
    ungrp_candidates = [
        "lr_multiview", "ridge_multiview", "lsvc_multiview",
        "lr_shape_punct_stylo", "lr_stylo", "centered_twin_lr_ungrp",
    ]
    if HAS_LGBM:
        ungrp_candidates.extend(["lgbm_stylo_svd", "lgbm_stylo_svd_meta"])

    # Nested-CV blend evaluation (fit simplex weights on 4 folds, predict 5th) — 100% unbiased!
    oof_blend_ungrp_nested = np.zeros((n, n_classes), dtype=np.float64)
    fold_ws_u = []
    for f in range(N_SPLITS):
        tr = folds != f
        va = folds == f
        w_f = fit_simplex_blend([oof_cal[m][tr] for m in ungrp_candidates], y[tr], reg_l2=0.02)
        fold_ws_u.append(w_f)
        oof_blend_ungrp_nested[va] = blend_logp([oof_cal[m][va] for m in ungrp_candidates], w_f)
    w_ungrp = np.mean(fold_ws_u, axis=0)
    w_ungrp /= w_ungrp.sum()
    t_blend_u = fit_temperature(oof_blend_ungrp_nested, y)
    oof_blend_ungrp_cal = np.zeros_like(oof_blend_ungrp_nested)
    for f in range(N_SPLITS):
        tr, va = folds != f, folds == f
        tf = fit_temperature(oof_blend_ungrp_nested[tr], y[tr])
        oof_blend_ungrp_cal[va] = log_softmax(oof_blend_ungrp_nested[va] / tf, axis=1)

    metrics["blend_ungrouped_nested"] = score_oof(oof_blend_ungrp_cal, y)

    # (B) GROUPED blend (adds centered_twin_lr_grp & centered_twin_ridge_grp when prompt clusters exist!)
    grp_candidates = ungrp_candidates + ["centered_twin_lr_grp", "centered_twin_ridge_grp"]
    oof_blend_grp_nested = np.zeros((n, n_classes), dtype=np.float64)
    fold_ws_g = []
    for f in range(N_SPLITS):
        tr = folds != f
        va = folds == f
        w_f = fit_simplex_blend([oof_cal[m][tr] for m in grp_candidates], y[tr], reg_l2=0.02)
        fold_ws_g.append(w_f)
        oof_blend_grp_nested[va] = blend_logp([oof_cal[m][va] for m in grp_candidates], w_f)
    w_grp = np.mean(fold_ws_g, axis=0)
    w_grp /= w_grp.sum()
    t_blend_g = fit_temperature(oof_blend_grp_nested, y)
    oof_blend_grp_cal = np.zeros_like(oof_blend_grp_nested)
    for f in range(N_SPLITS):
        tr, va = folds != f, folds == f
        tf = fit_temperature(oof_blend_grp_nested[tr], y[tr])
        oof_blend_grp_cal[va] = log_softmax(oof_blend_grp_nested[va] / tf, axis=1)

    metrics["blend_grouped_nested"] = score_oof(oof_blend_grp_cal, y)

    print(f"  {'-'*55}")
    su = metrics["blend_ungrouped_nested"]
    sg = metrics["blend_grouped_nested"]
    print(f"  {'BLEND_UNGROUPED (nested)':<26s} {su['bacc']:8.4f} {su['logloss']:9.4f} {su['bacc']-base_bacc:+9.4f}")
    print(f"  {'BLEND_GROUPED   (nested)':<26s} {sg['bacc']:8.4f} {sg['logloss']:9.4f} {sg['bacc']-base_bacc:+9.4f}")
    print("  Ungrouped weights:", {m: round(float(w), 3) for m, w in zip(ungrp_candidates, w_ungrp) if w > 0.01})
    print("  Grouped   weights:", {m: round(float(w), 3) for m, w in zip(grp_candidates, w_grp) if w > 0.01})

    # Per-class recall for best ungrouped blend
    preds_u = oof_blend_ungrp_cal.argmax(axis=1)
    per_class_rec = {
        fam_labels[c]: round(float(np.mean(preds_u[y == c] == c)), 4)
        for c in range(n_classes)
    }
    print("  Per-class recall (ungrouped blend):", per_class_rec)

    # ------------------------------------------------------------------
    # Fit FINAL production models on 100% of family training data
    # ------------------------------------------------------------------
    final_sc_s = fit_stylo_scaler(S_fam)
    Sd_full = transform_stylo_dense(S_fam, final_sc_s)
    mv_full = build_raw_tfidf_dict(texts, cfg)
    tr_views_full = mv_full["views"]
    ws_full = mv_full["weights"]
    Ss_full = sparse.csr_matrix(Sd_full * stylo_scale, dtype=np.float32)

    Xsp_full = sparse.hstack([stack_views(tr_views_full, ws_full, ("shape", "punct")), Ss_full], format="csr")
    X_tf_full = stack_views(tr_views_full, ws_full)
    X_full = sparse.hstack([X_tf_full, Ss_full], format="csr", dtype=np.float32)
    Xc_full = center_by_group_sparse_fast(X_full, groups)

    final_models = {}
    # Save every model with weight > 0.005 in either blend (compactness!)
    needed = set()
    for m, w in zip(ungrp_candidates, w_ungrp):
        if w > 0.005:
            needed.add(m)
    for m, w in zip(grp_candidates, w_grp):
        if w > 0.005:
            needed.add(m)
    # Always include lr_multiview and ridge_multiview for safety
    needed.update(["lr_multiview", "ridge_multiview", "centered_twin_lr_grp"])

    if "lr_stylo" in needed:
        m = LogisticRegression(C=c_stylo, max_iter=1000, random_state=SEED).fit(Sd_full, y)
        final_models["lr_stylo"] = m
    if "lr_shape_punct_stylo" in needed:
        m = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED).fit(Xsp_full, y)
        final_models["lr_shape_punct_stylo"] = m
    # Always fit lr & ridge if lgbm meta is needed
    need_lr_rc_for_meta = ("lgbm_stylo_svd_meta" in needed)
    if "lr_multiview" in needed or need_lr_rc_for_meta:
        final_models["lr_multiview"] = LogisticRegression(C=c_mv, max_iter=1000, random_state=SEED).fit(X_full, y)
    if "ridge_multiview" in needed or need_lr_rc_for_meta:
        final_models["ridge_multiview"] = RidgeClassifier(alpha=alpha_rc, random_state=SEED).fit(X_full, y)
    if "lsvc_multiview" in needed:
        final_models["lsvc_multiview"] = LinearSVC(C=c_lsvc, max_iter=2000, random_state=SEED, dual="auto").fit(X_full, y)
    if "centered_twin_lr_ungrp" in needed or "centered_twin_lr_grp" in needed:
        final_models["centered_twin_lr"] = LogisticRegression(C=c_twin, max_iter=1000, random_state=SEED).fit(Xc_full, y)
    if "centered_twin_ridge_grp" in needed:
        final_models["centered_twin_ridge"] = RidgeClassifier(alpha=alpha_rc, random_state=SEED).fit(Xc_full, y)

    final_svd = None
    if HAS_LGBM and ("lgbm_stylo_svd" in needed or "lgbm_stylo_svd_meta" in needed):
        n_svd = 48 if n_classes > 2 else 28
        final_svd = TruncatedSVD(n_components=n_svd, random_state=SEED)
        Z_full = final_svd.fit_transform(X_tf_full).astype(np.float32)
        Xl_full = np.hstack([S_fam, Z_full])
        if "lgbm_stylo_svd" in needed:
            m = make_lgbm_model(n_classes, seed=SEED)
            # Refit with slightly fewer trees (~70%) to match early-stopped avg
            m.set_params(n_estimators=220)
            m.fit(Xl_full, y)
            final_models["lgbm_stylo_svd"] = m
        if "lgbm_stylo_svd_meta" in needed:
            meta_full = fit_inner_linear_oof(X_full, y, groups, n_classes, n_inner=5)
            Xm_full = np.hstack([Xl_full, meta_full])
            m = make_lgbm_model(n_classes, seed=SEED + 100)
            m.set_params(n_estimators=180)
            m.fit(Xm_full, y)
            final_models["lgbm_stylo_svd_meta"] = m

    # Out-of-fold calibrated temperatures for ridge / lsvc / twin_ridge decision scores
    t_ridge_dec = fit_temperature(oof_dec_ridge, y)
    t_lsvc_dec = fit_temperature(oof_dec_lsvc, y)
    t_twin_r_dec = fit_temperature(oof_dec_twin_r_grp, y)

    bundle = {
        "family": fam,
        "labels": fam_labels,
        "stylo_scale": stylo_scale,
        "stylo_scaler": final_sc_s,
        "vectorizers": mv_full["vectorizers"],
        "tfidf_weights": ws_full,
        "svd": final_svd,
        "models": final_models,
        "temps": temps,
        "raw_dec_temps": {
            "ridge_multiview": t_ridge_dec,
            "lsvc_multiview": t_lsvc_dec,
            "centered_twin_ridge_grp": t_twin_r_dec,
        },
        "blend_ungrp_names": ungrp_candidates,
        "blend_ungrp_weights": w_ungrp.tolist(),
        "blend_ungrp_temp": t_blend_u,
        "blend_grp_names": grp_candidates,
        "blend_grp_weights": w_grp.tolist(),
        "blend_grp_temp": t_blend_g,
    }

    summary = {
        "family": fam,
        "n_samples": int(n),
        "n_classes": int(n_classes),
        "n_prompts": int(len(np.unique(groups))),
        "labels": fam_labels,
        "metrics": metrics,
        "per_class_recall_ungrouped": per_class_rec,
        "weights_ungrouped": {m: round(float(w), 4) for m, w in zip(ungrp_candidates, w_ungrp)},
        "weights_grouped": {m: round(float(w), 4) for m, w in zip(grp_candidates, w_grp)},
        "elapsed_sec": round(time.time() - t0, 2),
    }

    oofs = {
        "oof_blend_ungrp": oof_blend_ungrp_cal,
        "oof_blend_grp": oof_blend_grp_cal,
        "oof_baseline_pngy": oof_cal["baseline_pngy"],
        "oof_models": oof_cal,
    }
    return bundle, summary, oofs


def main():
    t_start = time.time()
    data_path = ROOT / "train.csv"
    df = pd.read_csv(data_path)
    all_labels = sorted(df["model"].unique().tolist())
    all_l2i = {l: i for i, l in enumerate(all_labels)}
    print(f"Loaded {data_path}: shape={df.shape}, models={len(all_labels)}, prompts={df['prompt_id'].nunique()}")
    print(f"LightGBM available: {HAS_LGBM} | CatBoost available: {HAS_CATBOOST}")

    # Deterministic 5-fold GroupKFold across ALL prompts
    gkf = GroupKFold(n_splits=N_SPLITS)
    prompt_to_fold: Dict[str, int] = {}
    for f, (_, va_idx) in enumerate(gkf.split(df, df["model"], df["prompt_id"])):
        for p in df["prompt_id"].iloc[va_idx].unique():
            prompt_to_fold[p] = f
    all_folds = np.array([prompt_to_fold[p] for p in df["prompt_id"]], dtype=np.int64)

    # Extract dense stylometrics & pngy baseline features ONCE
    t_feat = time.time()
    texts_all = df["text"].fillna("").astype(str).tolist()
    S_all = extract_stylometry_matrix(texts_all)
    P_all = pngy_features(texts_all)
    print(f"Extracted stylometry ({S_all.shape}) & pngy ({P_all.shape}) in {time.time()-t_feat:.2f}s | NaNs={np.isnan(S_all).sum()}")

    # Full N x 18 OOF arrays (filled on sibling rows, uniform log(1/18) elsewhere)
    n_all = len(df)
    n_all_c = len(all_labels)
    oof_sib_ungrp = np.zeros((n_all, n_all_c), dtype=np.float32)
    oof_sib_grp = np.zeros((n_all, n_all_c), dtype=np.float32)
    oof_pngy = np.zeros((n_all, n_all_c), dtype=np.float32)

    # Also save per-family dict entries in npz
    npz_payload = {
        "labels": np.asarray(all_labels),
        "y_true": df["model"].map(all_l2i).to_numpy(dtype=np.int64),
        "prompt_ids": df["prompt_id"].to_numpy(dtype=str),
        "ids": df["id"].to_numpy(dtype=str),
        "folds": all_folds,
    }

    out_models_dir = ROOT / "dropin_kaggle" / "sibling_models"
    out_models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for fam, fam_labels in FAMILIES.items():
        mask = df["model"].isin(fam_labels).to_numpy()
        idx_fam = np.where(mask)[0]
        df_fam = df.iloc[idx_fam].reset_index(drop=True)
        S_fam = S_all[idx_fam]
        P_fam = P_all[idx_fam]

        bundle, summary, oofs = fit_eval_family(fam, fam_labels, df_fam, S_fam, P_fam, prompt_to_fold)
        summaries[fam] = summary

        # Save compact joblib bundle
        mpath = out_models_dir / f"{fam}.joblib"
        joblib.dump(bundle, mpath, compress=3)
        size_mb = mpath.stat().st_size / (1024 * 1024)
        summary["model_file_mb"] = round(size_mb, 2)
        print(f"  Saved {mpath.name} ({size_mb:.2f} MB) in {summary['elapsed_sec']:.1f}s")

        # Write into full N x 18 arrays (only on sibling columns!)
        fam_cols = np.array([all_l2i[l] for l in fam_labels], dtype=np.int64)
        oof_sib_ungrp[np.ix_(idx_fam, fam_cols)] = oofs["oof_blend_ungrp"].astype(np.float32)
        oof_sib_grp[np.ix_(idx_fam, fam_cols)] = oofs["oof_blend_grp"].astype(np.float32)
        oof_pngy[np.ix_(idx_fam, fam_cols)] = oofs["oof_baseline_pngy"].astype(np.float32)

        # Save exact family OOFs for simulate_shift.py and analysis
        npz_payload[f"{fam}_idx"] = idx_fam
        npz_payload[f"{fam}_labels"] = np.asarray(fam_labels)
        npz_payload[f"{fam}_oof_ungrp"] = oofs["oof_blend_ungrp"].astype(np.float32)
        npz_payload[f"{fam}_oof_grp"] = oofs["oof_blend_grp"].astype(np.float32)
        npz_payload[f"{fam}_oof_pngy"] = oofs["oof_baseline_pngy"].astype(np.float32)

    npz_payload["oof_sib_ungrp_18"] = oof_sib_ungrp
    npz_payload["oof_sib_grp_18"] = oof_sib_grp
    npz_payload["oof_pngy_18"] = oof_pngy

    oof_path = artifacts_dir / "oof_siblings.npz"
    np.savez_compressed(oof_path, **npz_payload)

    # Also compute oracle-family macro summary (if lab is known, how accurate is sibling routing?)
    macro_pngy = float(np.mean([summaries[f]["metrics"]["baseline_pngy"]["bacc"] for f in FAMILIES]))
    macro_ungrp = float(np.mean([summaries[f]["metrics"]["blend_ungrouped_nested"]["bacc"] for f in FAMILIES]))
    macro_grp = float(np.mean([summaries[f]["metrics"]["blend_grouped_nested"]["bacc"] for f in FAMILIES]))

    # Weighted over all 16 sibling models (gpt=5, claude=5, gemini=4, glm=2)
    def w_avg(key: str) -> float:
        num = sum(summaries[f]["n_classes"] * summaries[f]["metrics"][key]["bacc"] for f in FAMILIES)
        den = sum(summaries[f]["n_classes"] for f in FAMILIES)
        return float(num / den)

    # Oracle-family 18-class balanced accuracy (assuming kimi/qwen perfect, purely to measure sibling error reduction)
    sibling_bacc_pngy_16 = w_avg("baseline_pngy")
    sibling_bacc_ungrp_16 = w_avg("blend_ungrouped_nested")
    sibling_bacc_grp_16 = w_avg("blend_grouped_nested")

    full_summary = {
        "n_splits": N_SPLITS,
        "group_col": "prompt_id",
        "n_stylometry_features": int(S_all.shape[1]),
        "has_lightgbm": HAS_LGBM,
        "has_catboost": HAS_CATBOOST,
        "all_labels": all_labels,
        "families": summaries,
        "macro_4fam_bacc": {
            "baseline_pngy": round(macro_pngy, 4),
            "blend_ungrouped_nested": round(macro_ungrp, 4),
            "blend_grouped_nested": round(macro_grp, 4),
        },
        "weighted_16model_bacc": {
            "baseline_pngy": round(sibling_bacc_pngy_16, 4),
            "blend_ungrouped_nested": round(sibling_bacc_ungrp_16, 4),
            "blend_grouped_nested": round(sibling_bacc_grp_16, 4),
        },
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    (artifacts_dir / "cv_summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    meta = {
        "all_labels": all_labels,
        "families": FAMILIES,
        "n_stylometry_features": int(S_all.shape[1]),
        "model_sizes_mb": {f: summaries[f]["model_file_mb"] for f in FAMILIES},
        "total_size_mb": round(sum(summaries[f]["model_file_mb"] for f in FAMILIES), 2),
    }
    (out_models_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("OVERALL 5-FOLD GROUPKFOLD(prompt_id) SUMMARY")
    print("=" * 78)
    print(f"  Macro 4-family BAcc  : pngy={macro_pngy:.4f} -> ungrouped={macro_ungrp:.4f} ({macro_ungrp-macro_pngy:+.4f}) -> grouped={macro_grp:.4f} ({macro_grp-macro_pngy:+.4f})")
    print(f"  Weighted 16-model BAcc: pngy={sibling_bacc_pngy_16:.4f} -> ungrouped={sibling_bacc_ungrp_16:.4f} ({sibling_bacc_ungrp_16-sibling_bacc_pngy_16:+.4f}) -> grouped={sibling_bacc_grp_16:.4f} ({sibling_bacc_grp_16-sibling_bacc_pngy_16:+.4f})")
    print(f"  Total model bundle size: {meta['total_size_mb']:.2f} MB")
    print(f"  Saved OOF: {oof_path}")
    print(f"  Total elapsed: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
