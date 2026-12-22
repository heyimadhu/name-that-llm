"""EDA of micro-typography and structural fingerprints across 18 LLMs."""
import pandas as pd
import numpy as np

df = pd.read_csv(r"c:\Users\shesh\Downloads\name-that-llm\train.csv")
t = df["text"].fillna("")

f = pd.DataFrame({
    "model": df["model"],
    "len": t.str.len(),
    "words": t.str.split().str.len(),
    "em_dash": t.str.count("\u2014"),
    "sp_em": t.str.count(" \u2014 "),
    "tight_em": t.str.count(r"\S\u2014\S"),
    "en_dash": t.str.count("\u2013"),
    "curly_ap": t.str.count("\u2019"),
    "str_ap": t.str.count("'"),
    "curly_q": t.str.count("[\u201c\u201d]"),
    "str_q": t.str.count('"'),
    "ell_u": t.str.count("\u2026"),
    "ell_3": t.str.count(r"\.\.\."),
    "semi": t.str.count(";"),
    "colon": t.str.count(":"),
    "paren": t.str.count(r"\("),
    "nl": t.str.count("\n"),
    "excl": t.str.count("!"),
    "quest": t.str.count(r"\?"),
})

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 220)
print("=== MEAN COUNTS PER PASSAGE ===")
print(f.groupby("model").mean().round(2))

print("\n=== FRACTION OF PASSAGES WITH COUNT > 0 ===")
b = f.copy()
for c in b.columns:
    if c not in ("model", "len", "words"):
        b[c] = (b[c] > 0).astype(float)
print(b.drop(columns=["len", "words"]).groupby("model").mean().round(3))

# Check deterministic / near-deterministic intra-lab rules
print("\n=== HARD TYPOGRAPHIC VETO CHECKS (counts of passages with feature > 0) ===")
for col in ["sp_em", "tight_em", "en_dash", "curly_ap", "str_ap", "curly_q", "str_q", "ell_u", "ell_3", "nl"]:
    s = (f[col] > 0).groupby(f["model"]).sum()
    nz = s[s > 0]
    if len(nz) < 18:
        print(f"  {col:10s} ({len(nz)}/18 models): {nz.to_dict()}")
