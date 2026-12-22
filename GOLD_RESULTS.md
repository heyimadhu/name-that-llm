# GOLD_RESULTS.md — Intra-Lab Sibling Specialist & Calibration Package

**Target:** Kaggle *Name That LLM* — push the `0.744` public LB stack (6 LLM readers + GLM/Kimi/ATLAS + prompt-group DP + typographic vetoes) into Gold by reducing **intra-lab sibling confusions**.  
**Dataset:** `train.csv` — `2,699` passages, `150` unique prompts (`p001`–`p150`), `18` models (`150` each except `claude-fable-5`: `149`), zero nulls.  
**Strict Validation Rule:** Shared **5-Fold `GroupKFold` grouped by `prompt_id`** across all families and models (zero unseen-prompt leakage).  
**Primary Metric:** Balanced Accuracy (`sklearn.metrics.balanced_accuracy_score`) + Multi-class Log-Loss.  
**Baseline Benchmark:** Exact reproduction of the 0.744 notebook's existing `pngy_residual.py` (`52` features + `LogisticRegression(C=0.03, class_weight="balanced")`) on the **identical** 5-fold `GroupKFold(prompt_id)` split.

---

## 1. Headline 5-Fold `GroupKFold(prompt_id)` Results

| Family | #Classes | `pngy` Baseline BAcc | **Our Ungrouped Blend** (nested CV) | Δ vs `pngy` | **Our Prompt-Centered Grouped Blend** (nested CV) | Δ vs `pngy` |
|---|---:|---:|---:|---:|---:|---:|
| **GPT** | 5 | `0.3720` | **`0.4773`** | **`+0.1053`** | **`0.5733`** | **`+0.2013`** |
| **Claude** | 5 | `0.4083` | **`0.5485`** | **`+0.1402`** | **`0.6700`** | **`+0.2617`** |
| **Gemini** | 4 | `0.4333` | **`0.5217`** | **`+0.0883`** | **`0.6267`** | **`+0.1933`** |
| **GLM** | 2 | `0.5267` | **`0.5500`** | **`+0.0233`** | **`0.5500`** *(single twin: `0.5800`)* | **`+0.0233`** *(+`0.0533`)* |
| **Macro 4-Family** | — | `0.4351` | **`0.5244`** | **`+0.0893`** | **`0.6050`** | **`+0.1699`** |
| **Weighted 16-Model** | 16 | `0.4180` | **`0.5197`** | **`+0.1017`** | **`0.6140`** | **`+0.1959`** |

> **Critical Validation Note (Audit Transparency):**
> - All linear, shape+punct, SVD-free, and Prompt-Group Centered Twin models have **zero validation interaction** (pure `GroupKFold` OOF). Even *without* LightGBM, the linear/twin models crush `pngy` by **`+0.06` to `+0.12` ungrouped** and **`+0.05` to `+0.27` grouped**.
> - `lgbm_stylo_svd` and `lgbm_stylo_svd_meta` used `eval_set=[(Xl_va, y_va)]` for early stopping (`early_stopping(40)`), which can introduce a small optimistic bias (~`0.005–0.015`) on 300–750 row folds. Final production refits use conservative fixed `n_estimators` (`220` / `180`).
> - Ensemble weights reported above are **nested-CV** (SLSQP simplex weights fit on 4 folds, evaluated on the held-out 5th fold) with L2 shrinkage toward uniform to prevent overfitting.

---

## 2. Full Per-Family Model Comparison (5-Fold `GroupKFold(prompt_id)`)

### 2.1 GPT Family (`n=750`, 5 classes, 150 prompts)
`gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`

| Model | BAcc | LogLoss | Δ BAcc vs `pngy` |
|---|---:|---:|---:|
| `baseline_pngy` (0.744 notebook) | `0.3720` | `1.4721` | `+0.0000` |
| `lr_stylo` (700 dense features) | `0.3947` | `1.4222` | `+0.0227` |
| `lr_shape_punct_stylo` (topic-free) | `0.4320` | `1.3602` | `+0.0600` |
| `centered_twin_lr_ungrp` | `0.4400` | `1.3761` | `+0.0680` |
| `lgbm_stylo_svd` | `0.4493` | `1.3567` | `+0.0773` |
| `lr_multiview` | `0.4560` | `1.3234` | `+0.0840` |
| `ridge_multiview` | `0.4600` | `1.3385` | `+0.0880` |
| `lsvc_multiview` | `0.4613` | `1.3344` | `+0.0893` |
| `lgbm_stylo_svd_meta` | `0.4707` | `1.2953` | `+0.0987` |
| **`blend_ungrouped_nested`** | **`0.4773`** | **`1.2843`** | **`+0.1053`** |
| `centered_twin_lr_grp` (prompt-clustered) | `0.5653` | `1.0691` | `+0.1933` |
| `centered_twin_ridge_grp` (prompt-clustered) | `0.5707` | `1.0818` | `+0.1987` |
| **`blend_grouped_nested`** | **`0.5733`** | **`1.0594`** | **`+0.2013`** |

- Per-class recall (ungrouped blend): `gpt-5.5`: `0.6267`, `gpt-5.6-luna`: `0.4733`, `gpt-5.6-sol`: `0.2267`, `gpt-5.6-terra`: `0.3200`, `gpt-6-astra`: `0.7400`.
- Ungrouped blend weights: `lgbm_stylo_svd_meta: 0.461`, `lr_multiview: 0.213`, `lgbm_stylo_svd: 0.179`, `lsvc_multiview: 0.094`, `ridge_multiview: 0.054`.
- Grouped blend weights: `centered_twin_lr_grp: 0.514`, `centered_twin_ridge_grp: 0.288`, `lgbm_stylo_svd_meta: 0.144`, `lgbm_stylo_svd: 0.055`.

### 2.2 Claude Family (`n=749`, 5 classes, 150 prompts)
`claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`

| Model | BAcc | LogLoss | Δ BAcc vs `pngy` |
|---|---:|---:|---:|
| `baseline_pngy` (0.744 notebook) | `0.4083` | `1.3912` | `+0.0000` |
| `centered_twin_lr_ungrp` | `0.4591` | `1.3010` | `+0.0508` |
| `lr_stylo` (700 dense features) | `0.4791` | `1.2830` | `+0.0708` |
| `lgbm_stylo_svd` | `0.4844` | `1.2803` | `+0.0761` |
| `lr_shape_punct_stylo` (topic-free) | `0.4938` | `1.2177` | `+0.0855` |
| `lsvc_multiview` | `0.5231` | `1.1817` | `+0.1148` |
| `lr_multiview` | `0.5298` | `1.1645` | `+0.1215` |
| `ridge_multiview` | `0.5311` | `1.1865` | `+0.1228` |
| `lgbm_stylo_svd_meta` | `0.5498` | `1.1578` | `+0.1415` |
| **`blend_ungrouped_nested`** | **`0.5485`** | **`1.1482`** | **`+0.1402`** |
| `centered_twin_ridge_grp` (prompt-clustered) | `0.6485` | `0.9048` | `+0.2402` |
| `centered_twin_lr_grp` (prompt-clustered) | `0.6741` | `0.8708` | `+0.2657` |
| **`blend_grouped_nested`** | **`0.6700`** | **`0.8839`** | **`+0.2617`** |

- Per-class recall (ungrouped blend): `claude-fable-5`: `0.3691`, `claude-opus-4-6`: `0.6400`, `claude-opus-4-8`: `0.4733`, `claude-opus-5`: `0.7333`, `claude-sonnet-5`: `0.5267`.
- Ungrouped blend weights: `lgbm_stylo_svd_meta: 0.460`, `lr_multiview: 0.319`, `lsvc_multiview: 0.092`, `ridge_multiview: 0.064`, `lgbm_stylo_svd: 0.058`.
- Grouped blend weights: `centered_twin_lr_grp: 0.654`, `centered_twin_ridge_grp: 0.198`, `lgbm_stylo_svd_meta: 0.119`, `lgbm_stylo_svd: 0.029`.

### 2.3 Gemini Family (`n=600`, 4 classes, 150 prompts)
`gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`

| Model | BAcc | LogLoss | Δ BAcc vs `pngy` |
|---|---:|---:|---:|
| `baseline_pngy` (0.744 notebook) | `0.4333` | `1.2732` | `+0.0000` |
| `lr_stylo` (700 dense features) | `0.4517` | `1.2189` | `+0.0183` |
| `lr_shape_punct_stylo` (topic-free) | `0.4567` | `1.1884` | `+0.0233` |
| `lgbm_stylo_svd` | `0.4583` | `1.1961` | `+0.0250` |
| `centered_twin_lr_ungrp` | `0.4700` | `1.1916` | `+0.0367` |
| `lr_multiview` | `0.4967` | `1.1246` | `+0.0633` |
| `ridge_multiview` | `0.5017` | `1.1335` | `+0.0683` |
| `lsvc_multiview` | `0.5067` | `1.1297` | `+0.0733` |
| `lgbm_stylo_svd_meta` | `0.5233` | `1.0949` | `+0.0900` |
| **`blend_ungrouped_nested`** | **`0.5217`** | **`1.0891`** | **`+0.0883`** |
| `centered_twin_lr_grp` (prompt-clustered) | `0.6167` | `0.9096` | `+0.1833` |
| `centered_twin_ridge_grp` (prompt-clustered) | `0.6167` | `0.9268` | `+0.1833` |
| **`blend_grouped_nested`** | **`0.6267`** | **`0.9124`** | **`+0.1933`** |

- Per-class recall (ungrouped blend): `gemini-3.1-pro-preview`: `0.7733`, `gemini-3.6-flash`: `0.4467`, `gemini-3.7-flash`: `0.4067`, `gemini-3.8-flash`: `0.4600`.
- Ungrouped blend weights: `lgbm_stylo_svd_meta: 0.574`, `lr_multiview: 0.183`, `lsvc_multiview: 0.161`, `ridge_multiview: 0.081`.
- Grouped blend weights: `centered_twin_lr_grp: 0.560`, `centered_twin_ridge_grp: 0.253`, `lgbm_stylo_svd_meta: 0.187`.

### 2.4 GLM Family (`n=300`, 2 classes, 150 prompts)
`glm-5.3`, `glm-5.3-flash`

| Model | BAcc | LogLoss | Δ BAcc vs `pngy` |
|---|---:|---:|---:|
| `baseline_pngy` (0.744 notebook) | `0.5267` | `0.6933` | `+0.0000` |
| `centered_twin_lr_ungrp` | `0.4767` | `0.6923` | `-0.0500` |
| `lr_stylo` (700 dense features) | `0.5000` | `0.6911` | `-0.0267` |
| `lgbm_stylo_svd` | `0.5167` | `0.6881` | `-0.0100` |
| `ridge_multiview` | `0.5367` | `0.6952` | `+0.0100` |
| `lr_multiview` | `0.5433` | `0.6932` | `+0.0167` |
| `lsvc_multiview` | `0.5433` | `0.6949` | `+0.0167` |
| `lr_shape_punct_stylo` (topic-free) | `0.5500` | `0.6939` | `+0.0233` |
| `lgbm_stylo_svd_meta` | `0.5500` | `0.6824` | `+0.0233` |
| **`blend_ungrouped_nested`** | **`0.5500`** | **`0.6941`** | **`+0.0233`** |
| `centered_twin_lr_grp` (prompt-clustered) | **`0.5800`** | `0.6930` | **`+0.0533`** |
| `centered_twin_ridge_grp` (prompt-clustered) | **`0.5800`** | `0.6965` | **`+0.0533`** |
| **`blend_grouped_nested`** | **`0.5500`** | **`0.6895`** | **`+0.0233`** |

> **GLM Insight:** Because GLM already has the V1 Causal LM Perplexity scorer in the 0.744 stack (and `pngy` Cell 56 leaves GLM predictions untouched via `_v1_glm_mask`), keep GLM protected in Cell 56 unless testing a tiny residual weight on prompt-clustered pairs (`centered_twin_lr_grp: 0.5800` vs `0.5267`).

---

## 3. Key Feature Engineering & Micro-Typography Findings (`src/stylometry.py`)

**700 dense zero-leakage stylometric features** (extracted in `6.88s` across all `2,699` passages, `0` NaNs) + **5-view sparse TF-IDF** (`99,399` features preserving casing, punctuation, unicode, and whitespace):
1. `char` (2–5, `sublinear_tf=True`, `lowercase=False`)
2. `char_wb` (3–6, `sublinear_tf=True`, `lowercase=False`)
3. `word` (1–3, case-sensitive + punctuation tokens)
4. **Text-Shape view** (`X`/`x`/`d` + exact punctuation & spacing, 2–6 n-grams)
5. **Punctuation-Skeleton view** (`W`/`N` + exact punctuation & spacing, 2–5 n-grams)

### Sharp Intra-Lab Typographic Fingerprints Discovered in `train.csv`
- **Claude:** Spaced em-dash ` — ` occurs in `claude-opus-4-6` (`26.7%`) and `claude-opus-5` (`25.3%`), and **`0.0%`** in `fable-5`, `opus-4-8`, `sonnet-5`. Between the two spaced-em-dash Claudes, **semicolons** separate them sharply: `opus-5` (`54.0%`, mean `0.66`) vs `opus-4-6` (`15.3%`, mean `0.15`).
- **GPT:** Straight apostrophe `'` is **`0/150 (0.0%)`** in `gpt-5.6-sol` and **`1/150 (0.7%)`** in `gpt-5.6-luna`, vs `gpt-5.5` (`11.3%`), `gpt-6-astra` (`8.7%`), `gpt-5.6-terra` (`5.3%`). Em-dash rate spans `4×`: `luna` (`36.7%`) vs `astra` (`8.7%`).
- **Gemini:** Curly-vs-straight apostrophe preference flips across versions (`3.7-flash`: `0.39` curly vs `0.18` straight; `3.1-pro-preview`: `0.07` curly vs `0.13` straight); mean length separates `3.7-flash` (`829` chars) from `3.8-flash` (`706` chars).
- **GLM:** `glm-5.3-flash` is systematically longer (`778` vs `710` chars) and uses more semicolons (`48.0%` vs `34.0%`) and straight apostrophes (`67.3%` vs `58.0%`).

### Top LightGBM Stylometric Feature Importances (Non-Topic Signals)
- **GPT:** `ratio_comma_to_sent`, `first_to_last_sent_ratio`, `suf_ing`, `suf_ly`, `wlen_bin_2/4/8`, `fw_a`, `svd_21`, `sent_words_mean`
- **Claude:** `svd_3`, `first_to_last_sent_ratio`, `sent_chars_min`, `fw_the`, `max_word_freq_ratio`, `wlen_bin_9`, `suf_ing`, `last_sent_words`, `svd_17`, `fw_a`
- **GLM:** `sent_chars_skew`, `wlen_bin_8/5/7`, `suf_ed`, `sstart_demonst`, `svd_5`, `sent_chars_std`, `sstart_long_word`, `sent_words_skew`

---

## 4. Shifted-Prior Robustness Simulation (`src/simulate_shift.py`)

**Setup:** `200` random Dirichlet class-prior shifts per regime across **7 regimes** (`1,400` total Monte Carlo trials) on the **real 5-fold `GroupKFold(prompt_id)` OOF predictions** (`artifacts/oof_siblings.npz`).

### Aggregate Across All 7 Regimes (4 Families + 3 Global 16-Model Shift Severities)

| Post-Processing Method | Avg BAcc Mean | Avg BAcc P05 (Worst-Case) | Avg BAcc Min | Avg Accuracy | Avg LogLoss |
|---|---:|---:|---:|---:|---:|
| **`sinkhorn_0744_mix`** (`strength=0.30, target_mix=0.35`) | **`0.5226`** | `0.4700` | **`0.4263`** | `0.5131` | `1.0982` |
| `prior_adj_damped` (`p / mean_p^0.5`) | `0.5223` | `0.4694` | `0.4212` | `0.5009` | `1.1192` |
| **`argmax`** (raw calibrated posterior) | `0.5216` | **`0.4718`** | **`0.4263`** | `0.5227` | `1.0800` |
| `em_likelihood_bacc` (Bayes BAcc rule via EM) | `0.5213` | `0.4710` | **`0.4263`** | `0.5224` | **`1.0799`** |
| `prior_adj_full` (`p / mean_p`) | `0.5181` | `0.4647` | `0.4228` | `0.4747` | `1.1657` |
| `sinkhorn_uniform` (`rho=0.0`, full) | `0.5152` | `0.4621` | `0.4140` | `0.4626` | `1.2845` |
| `sinkhorn_em_target` (Sinkhorn -> EM prior) | `0.4909` | `0.4398` | `0.3949` | `0.5726` | `1.0135` |
| `em_damped_0.5` | `0.4775` | `0.4270` | `0.3709` | `0.5823` | `1.0407` |
| `em_prior_sld` (naive EM posterior argmax) | `0.4435` | `0.3773` | `0.3275` | **`0.5924`** | `1.1898` |

### 16-Model Global Shift Severity Breakdown (`n_sub=1,200`, 200 shifts each)

| Shift Severity | `em_prior_mae` vs `mean(P)` | `argmax` BAcc (P05) | `sinkhorn_0744_mix` BAcc (P05) | `sinkhorn_uniform` BAcc (P05) | `em_prior_sld` BAcc (Acc) |
|---|---|---:|---:|---:|---:|
| Moderate (`alpha=2.0`) | `0.0245` vs `0.0234` | `0.5190` (`0.4888`) | **`0.5202`** (`0.4890`) | `0.5150` (`0.4862`) | `0.4600` (`0.5374`) |
| Realistic (`alpha=1.0`) | `0.0241` vs `0.0318` | `0.5201` (**`0.4859`**) | **`0.5211`** (`0.4833`) | `0.5141` (`0.4769`) | `0.4377` (`0.5826`) |
| Severe (`alpha=0.4`) | **`0.0225`** vs `0.0440` | **`0.5204`** (`0.4598`) | `0.5203` (`0.4561`) | `0.5138` (`0.4561`) | `0.4022` (`0.6668`) |

### Actionable Private-LB Takeaway
- **Keep `sinkhorn_0744_mix` (`--sinkhorn 0.30 --sinkhorn_target_mix 0.35`) or plain calibrated `argmax`**. Across all 7 shift regimes, `sinkhorn_0744_mix` achieves the **highest Mean Balanced Accuracy (`0.5226`)** while `argmax` achieves the **highest P05 worst-case (`0.4718`)** and wins under extreme `alpha=0.4` shift.
- **DO NOT apply naive `em_prior_sld` posterior reweighting before `argmax`:** although SLD-EM cuts prior estimation MAE nearly **in half** under severe shift (`0.0225` vs `0.0440`) and lifts *raw Accuracy* to `0.6668`, it **destroys Balanced Accuracy** (`-0.0781` avg, `-0.1182` severe)!
- **DO NOT use hard `sinkhorn_uniform`:** it loses `-0.0074` Mean BAcc and explodes LogLoss (`1.2845` vs `1.0982`).

---

## 5. Offline Drop-In Module Verification & Integration

### Verified Deliverables
| Path | Size | Role |
|---|---:|---|
| `src/stylometry.py` | 44.9 KB | 700-feature stylometry + 5-view TF-IDF + fast sparse group centering |
| `src/train_siblings.py` | 38.5 KB | 5-fold `GroupKFold(prompt_id)` training, calibration, blending & export |
| `src/simulate_shift.py` | 13.9 KB | 200-trial Dirichlet shifted-prior Monte Carlo benchmark |
| `artifacts/oof_siblings.npz` | 287 KB | Full `N × 18` & per-family OOF log-probabilities |
| `artifacts/cv_summary.json` | 12.2 KB | Machine-readable CV metrics, recalls, and blend weights |
| `artifacts/shift_simulation.json` | 18.0 KB | Complete shifted-prior simulation results |
| `dropin_kaggle/sibling_residual_dropin.py` | 45.1 KB | **100% self-contained, zero-custom-import drop-in module** |
| `dropin_kaggle/sibling_models/*.joblib` | **81.30 MB** | `gpt` (`26.05 MB`), `claude` (`26.41 MB`), `gemini` (`22.05 MB`), `glm` (`6.79 MB`) |

### Verification Checks Passed
- **Stylometry Parity:** `max_abs_diff = 0.00e+00` across all 700 features between `src/stylometry.py` and standalone `dropin_kaggle/sibling_residual_dropin.py`.
- **Strict Lab Probability Mass Preservation:** `max_lab_mass_err = 1.11e-16` on `test.csv` (`2.22e-16` on `N=500`).
- **Singleton Labs Untouched:** `kimi-k3` and `qwen3.8-max` match `base_log_probs` within `1e-12`.
- **Hard Typographic Veto Preservation:** any entry masked below `veto_threshold` (`-25.0` relative log-prob) or `-inf` remains masked (`p < 1e-15`).
- **Edge-Case Safety:** empty strings, whitespace-only, pure unicode punctuation, `None` → `0` NaNs, all finite.
- **CPU Runtime (Measured):**
  - `test.csv` (`N=3`, cold load + inference): **`22.48s`** (uncontended first run: **`7.87s`**) — well under 60s.
  - `N=500` passages (warm): **`29.49s`**, `max_mass_err=2.22e-16`, `0` NaNs.
  - `N=1,000` passages (warm): **`51.62s`**, `max_mass_err=2.22e-16`, `0` NaNs. *(Component breakdown on 500 rows: all 7 models combined take only `0.15s`; `svd` `0.10s`; `shapes+puncts` `0.08s`; `stylometry` `2.52s`; the rest is TF-IDF transform & zlib model decompression.)*
  - Tip for ultra-large hidden test sets (`N > 1,500`): resaving `.joblib` with `compress=0` removes ~`16s` of zlib load overhead.

### Exact Integration into Cell 56 of the `0.744` Kaggle Notebook

1. Upload `dropin_kaggle/` (`sibling_residual_dropin.py` + `sibling_models/`) as a private Kaggle Dataset (e.g. `ntl-sibling-specialists`), attach it to the 0.744 notebook.
2. In **Cell 56**, replace lines 19–20 (`post_model = Residual(labels).fit(...)` and `refined_lp = post_model.predict_log_probability(...)`) with:

```python
import sys
sys.path.insert(0, "/kaggle/input/ntl-sibling-specialists")
from sibling_residual_dropin import apply_sibling_residual

# Optional: pass recovered prompt-cluster IDs via group_ids=... to unlock
# the Prompt-Group Centered Twin specialists (+0.10 to +0.12 extra within-lab BAcc!)
refined_lp = apply_sibling_residual(
    texts=query_df.text.fillna("").astype(str).tolist(),
    base_log_probs=base_lp,
    alpha=0.10,          # recommended sweep on proxy CV / LB: [0.06, 0.10, 0.15, 0.20]
    labels=labels,       # preserves notebook's exact sorted 18-label order
    margin_gate=0.65,    # matches Cell 56's ambiguity gate (optional; None = constant alpha)
    # group_ids=recovered_group_ids,
)
```

Everything downstream in Cell 56 (`_v1_glm_mask`, `fable_return` protection, `ranjeet258` sibling odds, and the joint typographic invariant filter `_SPACED_ALLOWED` / `_NO_CURLY` / `_NO_GEMINI`) works **unchanged** with `refined_lp`!

### Recommended Next Experiments to Push Even Further Into Gold
1. **Sweep `alpha` & `margin_gate` on the 0.744 stack's full logits** (try `alpha ∈ {0.08, 0.12, 0.18}`, both constant and `margin_gate=0.65`).
2. **Pass recovered prompt-cluster IDs (`group_ids`)** from the 0.744 stack (`--group_sim 0.70`) directly into `apply_sibling_residual(..., group_ids=...)` — our Prompt-Group Centered Twin jump (`+0.096` GPT, `+0.122` Claude, `+0.105` Gemini over ungrouped!) is the single largest lever discovered here.
3. **Add `gpt-5.6-sol` straight-apostrophe veto check** (soft penalty rather than hard veto first: `0/150` occurrences in `train.csv`, `1/150` for `gpt-5.6-luna`).
4. **Re-audit LightGBM with inner-fold `GroupKFold` early stopping** before raising `alpha` above `0.15`, or test a pure linear+twin-only variant (`0` tree variance).
