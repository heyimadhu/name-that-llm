"""100% Offline, Self-Contained Drop-In Sibling Specialist Module for Kaggle NTL 0.744 Stack.

Zero custom package imports required — copy this file + `sibling_models/` folder
into a Kaggle Dataset (or `/kaggle/working/`) and call:

    from sibling_residual_dropin import apply_sibling_residual
    updated_log_probs = apply_sibling_residual(texts, base_log_probs, alpha=0.10)

Guarantees:
  - Strictly preserves each lab's total probability mass:
      logsumexp(updated[:, fam_cols]) == logsumexp(base[:, fam_cols])  (err < 1e-11)
  - Respects any hard vetoes already encoded in base_log_probs (p <= 1e-12 stays zero)
  - Zero NaNs / Infs on arbitrary text (including empty strings or non-ASCII unicode)
  - Optional `group_ids` parameter enables Prompt-Group Centered Twin inference
    whenever recovered prompt clusters of size >= 2 are available.
  - 100% offline, CPU-only, runs in seconds on thousands of passages.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from scipy import sparse
from scipy.special import log_softmax, logsumexp, softmax

# Canonical 18-class sorted label order matching `infer.py` in the 0.744 Kaggle stack
CANONICAL_LABELS: List[str] = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "sibling_models"

# ===========================================================================
# Self-contained Stylometry & View Transforms (exact parity with src/stylometry.py)
# ===========================================================================

_FUNCTION_WORDS: Tuple[str, ...] = tuple(dict.fromkeys((
    "the", "a", "an",
    "of", "in", "to", "for", "with", "on", "at", "from", "by", "about", "as",
    "into", "like", "through", "after", "over", "between", "out", "against",
    "during", "without", "before", "under", "around", "among", "within", "across",
    "toward", "towards", "upon", "throughout", "despite", "beyond", "beneath",
    "and", "or", "but", "nor", "so", "yet", "for",
    "that", "which", "who", "whom", "whose", "where", "when", "while", "if",
    "because", "although", "though", "unless", "until", "since", "whether",
    "than", "both", "either", "neither", "not", "only", "also", "even", "just",
    "still", "already", "often", "always", "never", "sometimes", "rarely",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "this", "these", "those",
    "one", "some", "any", "all", "each", "every", "few", "many", "much", "more",
    "most", "less", "least", "other", "another", "such", "no", "none", "own",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "there", "here", "then", "now", "how", "what", "why", "very", "too", "quite",
    "rather", "almost", "nearly", "perhaps", "maybe", "here", "own", "same",
)))

_DISCOURSE_SINGLE: Tuple[str, ...] = (
    "however", "moreover", "furthermore", "nevertheless", "nonetheless",
    "consequently", "therefore", "thus", "hence", "meanwhile", "ultimately",
    "crucially", "notably", "importantly", "remarkably", "strikingly",
    "profoundly", "fundamentally", "essentially", "arguably", "undoubtedly",
    "certainly", "indeed", "instead", "otherwise", "likewise", "similarly",
    "conversely", "specifically", "particularly", "especially", "namely",
    "overall", "collectively", "paradoxically", "ironically", "curiously",
    "tellingly", "revealingly", "precisely", "merely", "simply", "quietly",
    "steadily", "gradually", "sharply", "deeply", "broadly", "widely",
    "vividly", "subtly", "briefly", "clearly", "plainly", "surely",
    "delve", "delves", "delving", "tapestry", "landscape", "nuanced",
    "multifaceted", "underscore", "underscores", "underscoring", "pivotal",
    "testament", "intricate", "interplay", "resonate", "resonates", "foster",
    "leverage", "seamlessly", "compelling", "stark", "enduring", "profound",
    "myriad", "plethora", "beacon", "cornerstone", "crux", "paradigm",
    "catalyst", "trajectory", "echo", "echoes", "transform", "transforms",
    "transformative", "inevitably", "inherently", "intrinsically", "seldom",
    "whereas", "albeit", "amid", "amidst", "whilst", "amongst",
)

_DISCOURSE_PHRASES: Tuple[str, ...] = (
    "in essence", "in fact", "in short", "in contrast", "in particular",
    "in turn", "in practice", "in addition", "in other words", "in summary",
    "in reality", "in truth", "in effect", "at once", "at its core",
    "at the same time", "at least", "at most", "for instance", "for example",
    "on the other hand", "on the contrary", "as a result", "by contrast",
    "even as", "even when", "even if", "even though", "rather than",
    "instead of", "such as", "not only", "but also", "not merely",
    "not just", "more than", "less than", "far from", "no longer",
    "after all", "above all", "of course", "to be sure", "that is",
    "which is", "it is", "there is", "there are", "one might", "we can",
    "what makes", "the very", "the same", "yet even", "and yet",
    "still more", "put simply", "simply put", "to put it",
)

_SS_ARTICLES = {"the", "a", "an"}
_SS_DEMONST = {"this", "these", "that", "those"}
_SS_PRONOUNS = {"i", "we", "you", "they", "he", "she", "it", "one"}
_SS_PREPS = {
    "in", "on", "at", "by", "for", "from", "with", "under", "over", "across",
    "through", "between", "within", "without", "beyond", "during", "after",
    "before", "amid", "amidst", "despite", "against", "around", "toward",
    "towards", "upon", "into", "throughout", "beneath", "behind", "beside",
}
_SS_SUBORD = {
    "when", "while", "as", "although", "though", "because", "if", "since",
    "once", "until", "unless", "whereas", "where", "even", "whether",
}
_SS_CONTRAST = {
    "yet", "but", "and", "or", "so", "still", "however", "moreover",
    "furthermore", "nevertheless", "nonetheless", "thus", "therefore",
    "hence", "consequently", "meanwhile", "instead", "rather", "indeed",
    "likewise", "similarly", "conversely", "crucially", "notably",
    "ultimately", "overall", "finally", "first", "second", "third",
}
_SUFFIXES: Tuple[str, ...] = (
    "tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism", "ist",
    "ous", "ive", "able", "ible", "ful", "less", "ish", "ary", "ory",
    "ize", "ise", "ate", "ify", "ly", "ing", "ed", "er", "est", "al", "ic",
)
_CONTRACTIONS: Tuple[str, ...] = (
    "n't", "'s", "'re", "'ve", "'ll", "'d", "'m",
    "it's", "don't", "doesn't", "didn't", "can't", "won't", "wouldn't",
    "couldn't", "shouldn't", "isn't", "aren't", "wasn't", "weren't",
    "that's", "there's", "what's", "who's", "here's", "they're", "we're",
    "you're", "i'm", "we've", "they've", "it'll", "we'll",
)

_RE_WORD = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)*")
_RE_WORD_RAW = re.compile(r"\S+")
_RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\u201c'\u2018(\[])")
_RE_PARAGRAPH = re.compile(r"\n\s*\n+")
_RE_BULLET = re.compile(r"(?m)^\s*[-*\u2022\u2013]\s+")
_RE_NUMBERED = re.compile(r"(?m)^\s*\d+[.)]\s+")
_RE_HEADING = re.compile(r"(?m)^\s*#{1,6}\s+")
_RE_MD_BOLD = re.compile(r"\*\*[^*\n]+\*\*")
_RE_MD_ITAL = re.compile(r"(?<!\*)\*[^*\n]+\*(?!\*)")
_RE_MD_UNDER = re.compile(r"__[^_\n]+__")
_RE_BACKTICK_BLOCK = re.compile(r"```")
_RE_BACKTICK_INLINE = re.compile(r"(?<!`)`[^`\n]+`(?!`)")
_RE_COLON_LIST = re.compile(r":\s*\n\s*(?:[-*\u2022\u2013]|\d+[.)])\s+")
_RE_COLON_QUOTE = re.compile(r':\s*["\u201c]')
_RE_COLON_UPPER = re.compile(r":\s+[A-Z]")
_RE_COLON_LOWER = re.compile(r":\s+[a-z]")
_RE_EM_SPACE_BOTH = re.compile(r" \u2014 ")
_RE_EM_TIGHT = re.compile(r"\S\u2014\S")
_RE_EM_LEFT_SPACE = re.compile(r" \u2014\S")
_RE_EM_RIGHT_SPACE = re.compile(r"\S\u2014 ")
_RE_EM_LOWER = re.compile(r"\u2014\s?[a-z]")
_RE_EM_UPPER = re.compile(r"\u2014\s?[A-Z]")
_RE_EN_SPACED = re.compile(r" \u2013 ")
_RE_HYPHEN_COMPOUND = re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b")
_RE_HYPHEN_TRIPLE = re.compile(r"\b[A-Za-z]+-[A-Za-z]+-[A-Za-z]+\b")
_RE_DOUBLE_HYPHEN = re.compile(r"(?<!-)--(?!-)")
_RE_TRIPLE_HYPHEN = re.compile(r"---")
_RE_SPACED_HYPHEN = re.compile(r" - ")
_RE_ELLIPSIS_ASCII = re.compile(r"\.\.\.")
_RE_OXFORD_COMMA = re.compile(r",\s+(?:and|or)\s+", re.IGNORECASE)
_RE_NUMBER_TOK = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_RE_VOWEL_GROUP = re.compile(r"[aeiouyAEIOUY]+")
_RE_ALLCAPS_WORD = re.compile(r"\b[A-Z]{2,}\b")
_RE_TITLE_WORD = re.compile(r"\b[A-Z][a-z]+\b")
_RE_CONTRACTION_STR = re.compile(r"\b[A-Za-z]+'[A-Za-z]+\b")
_RE_CONTRACTION_CURLY = re.compile(r"\b[A-Za-z]+\u2019[A-Za-z]+\b")
_RE_QUOTE_PAIR_CURLY = re.compile(r"\u201c[^\u201d\n]*\u201d")
_RE_QUOTE_PAIR_STR = re.compile(r'"[^"\n]*"')
_RE_PAREN_PAIR = re.compile(r"\([^)\n]*\)")
_RE_NON_ASCII = re.compile(r"[^\x00-\x7F]")
_RE_DOUBLE_SPACE = re.compile(r"  +")
_RE_WS_BEFORE_NL = re.compile(r"[ \t]+\n")
_RE_ALPHA_RUN = re.compile(r"[A-Za-z\u00C0-\u024F]+")
_RE_DIGIT_RUN = re.compile(r"\d+")


_SHAPE_TRANS = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
    "XXXXXXXXXXXXXXXXXXXXXXXXXXxxxxxxxxxxxxxxxxxxxxxxxxxxdddddddddd",
)


def _to_text_shape(text: str) -> str:
    s = text.translate(_SHAPE_TRANS)
    if s.isascii():
        return s
    return "".join(
        "X" if ch.isupper() else ("x" if ch.islower() else ("d" if ch.isdigit() else ch))
        for ch in s
    )


def _to_punct_skeleton(text: str) -> str:
    return _RE_DIGIT_RUN.sub("N", _RE_ALPHA_RUN.sub("W", text))


def _safe_stats(vals: List[float]) -> Tuple[float, float, float, float, float, float]:
    if not vals:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    a = np.asarray(vals, dtype=np.float64)
    m = float(a.mean())
    s = float(a.std())
    skew = float(np.mean(((a - m) / s) ** 3)) if (a.size >= 3 and s >= 1e-12) else 0.0
    return (m, s, float(a.min()), float(a.max()), float(np.median(a)), skew)


def _moving_avg_ttr(tokens: List[str], window: int = 40) -> float:
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    step = max(1, (n - window) // 10)
    return float(np.mean([len(set(tokens[i:i + window])) / window for i in range(0, n - window + 1, step)]))


def _syllable_proxy(word: str) -> int:
    n = len(_RE_VOWEL_GROUP.findall(word))
    if n > 1 and word.lower().endswith("e"):
        n -= 1
    return max(1, n)


def _pos_proxy_bucket(word: str) -> List[float]:
    w = word.lower().replace("\u2019", "'")
    return [
        float(w in _SS_ARTICLES), float(w in _SS_DEMONST), float(w in _SS_PRONOUNS),
        float(w in _SS_PREPS), float(w in _SS_SUBORD), float(w in _SS_CONTRAST),
        float(w.endswith("ly")), float(w.endswith("ing")), float(w.endswith("ed")),
        float(w.endswith(("tion", "sion", "ment", "ness", "ity"))),
        float(w.endswith(("ous", "ive", "able", "ible", "al", "ic"))),
        float(w.endswith("s") and len(w) > 3),
        float(len(w) <= 3), float(len(w) >= 8), float(word[:1].isupper()),
    ]


def _extract_stylometry_row(text: str) -> np.ndarray:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    n_chars = len(text)
    denom_c = max(n_chars, 1) / 100.0
    feats: List[float] = []

    cnt_em_dash = text.count("\u2014")
    cnt_em_space_both = len(_RE_EM_SPACE_BOTH.findall(text))
    cnt_em_tight = len(_RE_EM_TIGHT.findall(text))
    cnt_em_left_space = len(_RE_EM_LEFT_SPACE.findall(text))
    cnt_em_right_space = len(_RE_EM_RIGHT_SPACE.findall(text))
    cnt_em_lower = len(_RE_EM_LOWER.findall(text))
    cnt_em_upper = len(_RE_EM_UPPER.findall(text))
    cnt_en_dash = text.count("\u2013")
    cnt_en_spaced = len(_RE_EN_SPACED.findall(text))
    cnt_double_hyphen = len(_RE_DOUBLE_HYPHEN.findall(text))
    cnt_triple_hyphen = len(_RE_TRIPLE_HYPHEN.findall(text))
    cnt_spaced_hyphen = len(_RE_SPACED_HYPHEN.findall(text))
    cnt_curly_apos = text.count("\u2019")
    cnt_curly_lquote_s = text.count("\u2018")
    cnt_str_apos = text.count("'")
    cnt_curly_lquote_d = text.count("\u201c")
    cnt_curly_rquote_d = text.count("\u201d")
    cnt_curly_dquote_total = cnt_curly_lquote_d + cnt_curly_rquote_d
    cnt_str_dquote = text.count('"')
    cnt_ellipsis_uni = text.count("\u2026")
    cnt_ellipsis_ascii = len(_RE_ELLIPSIS_ASCII.findall(text))
    cnt_semi = text.count(";")
    cnt_colon = text.count(":")
    cnt_comma = text.count(",")
    cnt_period = text.count(".")
    cnt_excl = text.count("!")
    cnt_quest = text.count("?")
    cnt_lparen = text.count("(")
    cnt_rparen = text.count(")")
    cnt_lbrack = text.count("[")
    cnt_rbrack = text.count("]")
    cnt_lbrace = text.count("{")
    cnt_rbrace = text.count("}")
    cnt_slash = text.count("/")
    cnt_backslash = text.count("\\")
    cnt_percent = text.count("%")
    cnt_amp = text.count("&")
    cnt_dollar = text.count("$")
    cnt_hash = text.count("#")
    cnt_at = text.count("@")
    cnt_plus = text.count("+")
    cnt_equals = text.count("=")
    cnt_tilde = text.count("~")
    cnt_pipe = text.count("|")
    cnt_non_ascii = len(_RE_NON_ASCII.findall(text))
    cnt_double_space = len(_RE_DOUBLE_SPACE.findall(text))
    cnt_oxford = len(_RE_OXFORD_COMMA.findall(text))
    cnt_colon_space = text.count(": ")
    cnt_semi_space = text.count("; ")
    cnt_colon_upper = len(_RE_COLON_UPPER.findall(text))
    cnt_colon_lower = len(_RE_COLON_LOWER.findall(text))
    cnt_colon_quote = len(_RE_COLON_QUOTE.findall(text))
    cnt_quote_pair_curly = len(_RE_QUOTE_PAIR_CURLY.findall(text))
    cnt_quote_pair_str = len(_RE_QUOTE_PAIR_STR.findall(text))
    cnt_paren_pair = len(_RE_PAREN_PAIR.findall(text))

    for v in (
        cnt_em_dash, cnt_em_space_both, cnt_em_tight, cnt_em_left_space, cnt_em_right_space,
        cnt_em_lower, cnt_em_upper,
        cnt_en_dash, cnt_en_spaced, cnt_double_hyphen, cnt_triple_hyphen, cnt_spaced_hyphen,
        cnt_curly_apos, cnt_curly_lquote_s, cnt_str_apos,
        cnt_curly_lquote_d, cnt_curly_rquote_d, cnt_curly_dquote_total, cnt_str_dquote,
        cnt_ellipsis_uni, cnt_ellipsis_ascii,
        cnt_semi, cnt_colon, cnt_comma, cnt_period, cnt_excl, cnt_quest,
        cnt_lparen, cnt_rparen, cnt_lbrack, cnt_rbrack, cnt_lbrace, cnt_rbrace,
        cnt_slash, cnt_backslash, cnt_percent, cnt_amp, cnt_dollar, cnt_hash, cnt_at,
        cnt_plus, cnt_equals, cnt_tilde, cnt_pipe, cnt_non_ascii, cnt_double_space,
        cnt_oxford, cnt_colon_space, cnt_semi_space, cnt_colon_upper, cnt_colon_lower,
        cnt_colon_quote, cnt_quote_pair_curly, cnt_quote_pair_str, cnt_paren_pair,
    ):
        feats.append(float(v))
        feats.append(v / denom_c)

    tot_apos = cnt_curly_apos + cnt_str_apos
    tot_dquote = cnt_curly_dquote_total + cnt_str_dquote
    tot_ell = cnt_ellipsis_uni + cnt_ellipsis_ascii
    tot_punct = (
        cnt_em_dash + cnt_en_dash + cnt_semi + cnt_colon + cnt_comma +
        cnt_period + cnt_excl + cnt_quest + cnt_lparen + cnt_rparen +
        cnt_str_apos + cnt_curly_apos + cnt_str_dquote + cnt_curly_dquote_total
    )
    distinct_punct = sum(1 for c in (
        cnt_em_dash, cnt_en_dash, cnt_semi, cnt_colon, cnt_comma, cnt_period,
        cnt_excl, cnt_quest, cnt_lparen, cnt_str_apos, cnt_curly_apos,
        cnt_str_dquote, cnt_curly_dquote_total, cnt_ellipsis_uni, cnt_ellipsis_ascii,
        cnt_lbrack, cnt_slash,
    ) if c > 0)

    raw_tokens = _RE_WORD_RAW.findall(text)
    words = _RE_WORD.findall(text)
    words_low = [w.lower().replace("\u2019", "'") for w in words]
    n_words = len(words)
    denom_w = max(n_words, 1) / 100.0
    sents = [s.strip() for s in _RE_SENT_SPLIT.split(text.strip()) if s.strip()] if text.strip() else []
    n_sents = max(len(sents), 1)

    feats.extend([
        float(cnt_em_dash > 0), float(cnt_em_space_both > 0), float(cnt_em_tight > 0),
        float(cnt_en_dash > 0), float(cnt_curly_apos > 0), float(cnt_str_apos > 0),
        float(cnt_curly_dquote_total > 0), float(cnt_str_dquote > 0),
        float(cnt_ellipsis_uni > 0), float(cnt_ellipsis_ascii > 0),
        float(cnt_semi > 0), float(cnt_colon > 0), float(cnt_lparen > 0),
        float(cnt_excl > 0), float(cnt_quest > 0), float(cnt_non_ascii > 0),
        float(cnt_double_hyphen > 0),
        float(cnt_curly_apos > 0 and cnt_str_apos > 0),
        float(cnt_curly_dquote_total > 0 and cnt_str_dquote > 0),
        float(cnt_em_space_both > 0 and cnt_em_tight == 0),
        float(cnt_em_tight > 0 and cnt_em_space_both == 0),
        cnt_curly_apos / max(tot_apos, 1) if tot_apos > 0 else -0.5,
        cnt_curly_dquote_total / max(tot_dquote, 1) if tot_dquote > 0 else -0.5,
        cnt_em_space_both / max(cnt_em_dash, 1) if cnt_em_dash > 0 else -0.5,
        cnt_em_tight / max(cnt_em_dash, 1) if cnt_em_dash > 0 else -0.5,
        cnt_semi / max(cnt_semi + cnt_colon, 1),
        cnt_em_dash / max(cnt_em_dash + cnt_comma, 1),
        cnt_lparen / max(cnt_lparen + cnt_em_dash, 1),
        cnt_colon / n_sents, cnt_semi / n_sents, cnt_comma / n_sents, cnt_em_dash / n_sents,
        tot_punct / max(n_chars, 1), float(distinct_punct),
        cnt_colon_upper / max(cnt_colon_upper + cnt_colon_lower, 1),
        cnt_em_lower / max(cnt_em_lower + cnt_em_upper, 1),
        cnt_ellipsis_uni / max(tot_ell, 1) if tot_ell > 0 else -0.5,
        (cnt_em_dash + cnt_en_dash + cnt_curly_apos + cnt_curly_lquote_s + cnt_curly_dquote_total + cnt_ellipsis_uni) / denom_c,
    ])

    n_alpha = sum(1 for c in text if c.isalpha())
    n_upper = sum(1 for c in text if c.isupper())
    n_lower = sum(1 for c in text if c.islower())
    n_digit = sum(1 for c in text if c.isdigit())
    n_space = text.count(" ")
    n_ws = sum(1 for c in text if c.isspace())
    n_nl = text.count("\n")
    n_double_nl = text.count("\n\n")
    paras = [p.strip() for p in _RE_PARAGRAPH.split(text.strip()) if p.strip()] if text.strip() else []
    n_paras = len(paras)
    lines = text.splitlines() if text else []
    n_bullets = len(_RE_BULLET.findall(text))
    n_numbered = len(_RE_NUMBERED.findall(text))
    n_headings = len(_RE_HEADING.findall(text))
    n_md_bold = len(_RE_MD_BOLD.findall(text))
    n_md_ital = len(_RE_MD_ITAL.findall(text))
    n_md_under = len(_RE_MD_UNDER.findall(text))
    n_bt_block = len(_RE_BACKTICK_BLOCK.findall(text))
    n_bt_inline = len(_RE_BACKTICK_INLINE.findall(text))
    n_colon_list = len(_RE_COLON_LIST.findall(text))
    n_ws_before_nl = len(_RE_WS_BEFORE_NL.findall(text))
    n_numbers = len(_RE_NUMBER_TOK.findall(text))
    n_allcaps = len(_RE_ALLCAPS_WORD.findall(text))
    n_title = len(_RE_TITLE_WORD.findall(text))

    mid_cap = 0
    mid_tot = 0
    for s in sents:
        sw = _RE_WORD.findall(s)
        for w in sw[1:]:
            mid_tot += 1
            if w[0].isupper():
                mid_cap += 1

    p_mean, p_std, _, _, _, _ = _safe_stats([float(len(p)) for p in paras])
    feats.extend([
        float(n_chars), math.log1p(n_chars), float(n_alpha),
        n_space / max(n_chars, 1), n_digit / max(n_chars, 1),
        n_upper / max(n_alpha, 1), n_lower / max(n_alpha, 1),
        n_ws / max(n_chars, 1), float(n_words), math.log1p(n_words),
        float(len(raw_tokens)), float(len(sents)), math.log1p(len(sents)),
        float(n_paras), float(len(lines)), float(n_nl), n_nl / denom_c,
        float(n_double_nl), float(text.startswith("\n")), float(text.endswith("\n")),
        float(n_ws_before_nl), float(n_bullets), float(n_numbered), float(n_headings),
        float(n_md_bold), float(n_md_ital), float(n_md_under),
        float(n_bt_block), float(n_bt_inline), float(n_colon_list),
        float(n_nl > 0), float(n_bullets + n_numbered > 0),
        float(n_md_bold + n_md_ital + n_md_under + n_bt_block + n_bt_inline + n_headings > 0),
        float(n_numbers), n_numbers / denom_w, float(n_allcaps), n_allcaps / denom_w,
        float(n_title), n_title / denom_w, mid_cap / max(mid_tot, 1),
        p_mean, p_std, n_words / max(n_paras, 1),
    ])

    sent_w_lens = [float(len(_RE_WORD.findall(s))) for s in sents]
    sent_c_lens = [float(len(s)) for s in sents]
    sw_stats = _safe_stats(sent_w_lens)
    sc_stats = _safe_stats(sent_c_lens)
    feats.extend(sw_stats)
    feats.extend(sc_stats)
    sw_arr = np.asarray(sent_w_lens, dtype=np.float64) if sent_w_lens else np.zeros(1)
    sw_iqr = float(np.percentile(sw_arr, 75) - np.percentile(sw_arr, 25)) if sw_arr.size >= 2 else 0.0
    sw_cv = sw_stats[1] / max(sw_stats[0], 1e-6)
    sw_burst = (sw_stats[1] - sw_stats[0]) / max(sw_stats[1] + sw_stats[0], 1e-6)
    first_sw = sent_w_lens[0] if sent_w_lens else 0.0
    last_sw = sent_w_lens[-1] if sent_w_lens else 0.0
    feats.extend([
        sw_cv, sw_burst, sw_iqr, first_sw, last_sw, first_sw / max(last_sw, 1.0),
        float(np.mean(sw_arr <= 12)), float(np.mean(sw_arr >= 28)),
        n_words / max(cnt_comma + n_sents, 1),
    ])

    word_lens = [float(len(w)) for w in words]
    feats.extend(_safe_stats(word_lens))
    wl_arr = np.asarray(word_lens, dtype=np.float64) if word_lens else np.zeros(1)
    sylls = [float(_syllable_proxy(w)) for w in words]
    feats.extend([
        float(np.mean(wl_arr <= 3)),
        float(np.mean((wl_arr >= 4) & (wl_arr <= 6))),
        float(np.mean(wl_arr >= 7)),
        float(np.mean(wl_arr >= 10)),
        float(np.mean(sylls)) if sylls else 0.0,
        float(np.std(sylls)) if sylls else 0.0,
        sum(1 for s in sents if s.endswith(".")) / n_sents,
        sum(1 for s in sents if s.endswith("?")) / n_sents,
        sum(1 for s in sents if s.endswith("!")) / n_sents,
        sum(1 for s in sents if s[-1:] in ('"', "\u201d", "'", "\u2019")) / n_sents,
    ])

    wc = Counter(words_low)
    n_uniq = len(wc)
    n_hapax = sum(1 for _, v in wc.items() if v == 1)
    n_dis = sum(1 for _, v in wc.items() if v == 2)
    ttr = n_uniq / max(n_words, 1)
    root_ttr = n_uniq / math.sqrt(max(n_words, 1))
    log_ttr = math.log(max(n_uniq, 1)) / max(math.log(max(n_words, 2)), 1e-6)
    ma_ttr = _moving_avg_ttr(words_low, 40)
    if n_words > 1:
        fof = Counter(wc.values())
        m2 = sum(i * i * vi for i, vi in fof.items())
        yules_k = 10000.0 * (m2 - n_words) / (n_words * n_words)
    else:
        yules_k = 0.0
    max_wf = max(wc.values()) if wc else 0

    n_contr_str = len(_RE_CONTRACTION_STR.findall(text))
    n_contr_curly = len(_RE_CONTRACTION_CURLY.findall(text))
    n_contr_tot = n_contr_str + n_contr_curly
    n_hyph_2 = len(_RE_HYPHEN_COMPOUND.findall(text))
    n_hyph_3 = len(_RE_HYPHEN_TRIPLE.findall(text))
    n_hyph_tot = text.count("-")

    feats.extend([
        ttr, root_ttr, log_ttr, ma_ttr, n_hapax / max(n_words, 1), n_dis / max(n_words, 1),
        yules_k, n_words / max(n_uniq, 1), max_wf / max(n_words, 1), math.log1p(n_uniq),
        float(n_contr_str), float(n_contr_curly), float(n_contr_tot), n_contr_tot / denom_w,
        n_contr_curly / max(n_contr_tot, 1) if n_contr_tot > 0 else -0.5,
        float(n_hyph_2), n_hyph_2 / denom_w, float(n_hyph_3), float(n_hyph_tot), n_hyph_tot / denom_c,
    ])

    low_norm = text.lower().replace("\u2019", "'")
    for c in _CONTRACTIONS:
        feats.append(low_norm.count(c) / denom_w)

    fw_sum = 0.0
    for fw in _FUNCTION_WORDS:
        r = wc.get(fw, 0) / denom_w
        feats.append(r)
        fw_sum += r
    feats.append(fw_sum)

    ds_sum = 0.0
    for dw in _DISCOURSE_SINGLE:
        r = wc.get(dw, 0) / denom_w
        feats.append(r)
        ds_sum += r
    feats.append(ds_sum)

    padded = re.sub(r"\s+", " ", " " + re.sub(r"[^a-z0-9'\s]", " ", low_norm) + " ")
    dp_sum = 0.0
    for ph in _DISCOURSE_PHRASES:
        r = padded.count(f" {ph} ") / denom_w
        feats.append(r)
        dp_sum += r
    feats.append(dp_sum)

    suf_counts = {sf: 0 for sf in _SUFFIXES}
    for w in words_low:
        lw = len(w)
        if lw < 4:
            continue
        for sf in _SUFFIXES:
            if lw > len(sf) + 1 and w.endswith(sf):
                suf_counts[sf] += 1
    lat_sum = 0.0
    for sf in _SUFFIXES:
        r = suf_counts[sf] / denom_w
        feats.append(r)
        if sf in ("tion", "sion", "ment", "ity", "ance", "ence", "ous", "ive", "able", "ible", "ate", "ify"):
            lat_sum += r
    feats.append(lat_sum)

    ss = dict(
        article=0, demonst=0, pronoun=0, prep=0, subord=0, contrast=0,
        ly_adv=0, gerund_ing=0, participle_ed=0, short_word=0, long_word=0,
        quote_start=0, number_start=0,
    )
    for s in sents:
        if s[:1] in ('"', "\u201c", "'", "\u2018"):
            ss["quote_start"] += 1
        if s[:1].isdigit():
            ss["number_start"] += 1
        sw = _RE_WORD.findall(s)
        if not sw:
            continue
        w0 = sw[0].lower().replace("\u2019", "'")
        if w0 in _SS_ARTICLES:
            ss["article"] += 1
        if w0 in _SS_DEMONST:
            ss["demonst"] += 1
        if w0 in _SS_PRONOUNS:
            ss["pronoun"] += 1
        if w0 in _SS_PREPS:
            ss["prep"] += 1
        if w0 in _SS_SUBORD:
            ss["subord"] += 1
        if w0 in _SS_CONTRAST:
            ss["contrast"] += 1
        if w0.endswith("ly") and len(w0) > 4:
            ss["ly_adv"] += 1
        if w0.endswith("ing") and len(w0) > 4:
            ss["gerund_ing"] += 1
        if w0.endswith("ed") and len(w0) > 4:
            ss["participle_ed"] += 1
        if len(w0) <= 3:
            ss["short_word"] += 1
        if len(w0) >= 8:
            ss["long_word"] += 1
    for k in (
        "article", "demonst", "pronoun", "prep", "subord", "contrast",
        "ly_adv", "gerund_ing", "participle_ed", "short_word", "long_word",
        "quote_start", "number_start",
    ):
        feats.append(ss[k] / n_sents)

    if words:
        feats.extend(_pos_proxy_bucket(words[0]))
        feats.extend(_pos_proxy_bucket(words[-1]))
        fw_len, lw_len = float(len(words[0])), float(len(words[-1]))
    else:
        feats.extend([0.0] * 30)
        fw_len, lw_len = 0.0, 0.0

    stripped = text.strip()
    feats.extend([
        fw_len, lw_len,
        float(stripped.endswith(".")), float(stripped.endswith("?")),
        float(stripped.endswith("!")),
        float(stripped[-1:] in ('"', "\u201d", "'", "\u2019")),
        float(stripped[:1] in ('"', "\u201c", "'", "\u2018")),
        float(words_low[0] == "the") if words_low else 0.0,
        float(text != text.lstrip()), float(text != text.rstrip()),
    ])

    bins = np.zeros(12, dtype=np.float64)
    for w in words:
        idx = min(len(w), 12) - 1
        if idx >= 0:
            bins[idx] += 1.0
    if n_words > 0:
        bins /= n_words
    feats.extend(bins.tolist())

    if n_chars > 0:
        cc = Counter(text)
        p_c = np.fromiter(cc.values(), dtype=np.float64) / n_chars
        char_ent = float(-np.sum(p_c * np.log2(np.clip(p_c, 1e-12, 1.0))))
    else:
        char_ent = 0.0
    if n_words > 0:
        p_w = np.fromiter(wc.values(), dtype=np.float64) / n_words
        word_ent = float(-np.sum(p_w * np.log2(np.clip(p_w, 1e-12, 1.0))))
    else:
        word_ent = 0.0
    n_clauses = max(cnt_comma + cnt_semi + cnt_colon + cnt_em_dash + n_sents, 1)
    feats.extend([
        char_ent, word_ent, n_chars / n_clauses,
        cnt_colon / max(cnt_colon + cnt_lparen, 1),
        cnt_comma / max(n_words, 1),
        tot_punct / max(n_words, 1),
        tot_punct / max(n_chars - n_ws, 1),
    ])
    return np.asarray(feats, dtype=np.float32)


def extract_stylometry_matrix(texts: Sequence[str]) -> np.ndarray:
    rows = [_extract_stylometry_row(t) for t in texts]
    mat = np.vstack(rows)
    np.nan_to_num(mat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return mat


def _center_by_group_sparse_fast(X: sparse.csr_matrix, groups: Sequence) -> sparse.csr_matrix:
    g_arr = np.asarray(groups)
    uniq, inv = np.unique(g_arr, return_inverse=True)
    counts = np.bincount(inv)
    n = X.shape[0]
    m = uniq.size
    valid = counts[inv] >= 2
    if not np.any(valid):
        return X
    rows = inv[valid]
    cols = np.where(valid)[0]
    data = 1.0 / counts[inv[valid]].astype(np.float32)
    A = sparse.csr_matrix((data, (rows, cols)), shape=(m, n), dtype=np.float32)
    S = sparse.csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), inv)), shape=(n, m), dtype=np.float32)
    return (X - S @ (A @ X)).tocsr()


def _decision_to_logp(model, X, temp: float) -> np.ndarray:
    ds = model.decision_function(X)
    if ds.ndim == 1:
        ds = np.column_stack([-ds, ds])
    return log_softmax(np.asarray(ds, dtype=np.float64) / max(temp, 1e-6), axis=1)


def _predict_logp_calibrated(model, X, temp: float) -> np.ndarray:
    p = np.clip(np.asarray(model.predict_proba(X), dtype=np.float64), 1e-15, 1.0)
    return log_softmax(np.log(p) / max(temp, 1e-6), axis=1)


# ===========================================================================
# Main Drop-In Class & Functional API
# ===========================================================================

class SiblingResidualDropIn:
    """Offline intra-lab sibling specialist ensemble with exact lab mass preservation."""

    def __init__(
        self,
        models_dir: Optional[os.PathLike | str] = None,
        labels: Optional[Sequence[str]] = None,
        families: Tuple[str, ...] = ("gpt", "claude", "gemini", "glm"),
    ):
        self.models_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        self.labels = list(labels) if labels is not None else list(CANONICAL_LABELS)
        self.l2i = {l: i for i, l in enumerate(self.labels)}
        self.families = tuple(families)
        self.bundles: Dict[str, dict] = {}
        self.family_cols: Dict[str, np.ndarray] = {}
        for fam in self.families:
            path = self.models_dir / f"{fam}.joblib"
            if not path.is_file():
                raise FileNotFoundError(f"Missing sibling model bundle: {path}")
            bundle = joblib.load(path)
            self.bundles[fam] = bundle
            self.family_cols[fam] = np.array([self.l2i[l] for l in bundle["labels"]], dtype=np.int64)

    def _predict_family_log_probs(
        self,
        fam: str,
        texts: List[str],
        shapes: List[str],
        puncts: List[str],
        S_raw: np.ndarray,
        group_ids: Optional[Sequence] = None,
    ) -> np.ndarray:
        b = self.bundles[fam]
        vs = b["vectorizers"]
        ws = b["tfidf_weights"]
        sc = b["stylo_scaler"]
        stylo_scale = b["stylo_scale"]
        models = b["models"]
        temps = b["temps"]
        raw_t = b["raw_dec_temps"]

        v_char = vs["char"].transform(texts)
        v_cwb = vs["char_wb"].transform(texts)
        v_word = vs["word"].transform(texts)
        v_shape = vs["shape"].transform(shapes)
        v_punct = vs["punct"].transform(puncts)

        Sd = np.clip(sc.transform(S_raw), -6.0, 6.0).astype(np.float32)
        Ss = sparse.csr_matrix(Sd * stylo_scale, dtype=np.float32)

        X_tf = sparse.hstack(
            [v_char * ws[0], v_cwb * ws[1], v_word * ws[2], v_shape * ws[3], v_punct * ws[4]],
            format="csr", dtype=np.float32,
        )
        X_full = sparse.hstack([X_tf, Ss], format="csr", dtype=np.float32)

        use_grouped = False
        if group_ids is not None:
            _, cnts = np.unique(np.asarray(group_ids), return_counts=True)
            use_grouped = bool(np.any(cnts >= 2))

        Xc = _center_by_group_sparse_fast(X_full, group_ids) if use_grouped else None

        # Lazily compute predictions for needed component models
        preds: Dict[str, np.ndarray] = {}
        names = b["blend_grp_names"] if use_grouped else b["blend_ungrp_names"]
        weights = np.asarray(b["blend_grp_weights"] if use_grouped else b["blend_ungrp_weights"], dtype=np.float64)
        blend_temp = float(b["blend_grp_temp"] if use_grouped else b["blend_ungrp_temp"])

        active = {m for m, w in zip(names, weights) if w > 0.0}
        if "lgbm_stylo_svd_meta" in active:
            active.update({"lr_multiview", "ridge_multiview"})

        lr_proba_raw = None
        rc_proba_raw = None

        if "lr_stylo" in active and "lr_stylo" in models:
            preds["lr_stylo"] = _predict_logp_calibrated(models["lr_stylo"], Sd, temps["lr_stylo"])
        if "lr_shape_punct_stylo" in active and "lr_shape_punct_stylo" in models:
            Xsp = sparse.hstack([v_shape * ws[3], v_punct * ws[4], Ss], format="csr", dtype=np.float32)
            preds["lr_shape_punct_stylo"] = _predict_logp_calibrated(
                models["lr_shape_punct_stylo"], Xsp, temps["lr_shape_punct_stylo"]
            )
        if "lr_multiview" in active and "lr_multiview" in models:
            lr_proba_raw = np.asarray(models["lr_multiview"].predict_proba(X_full), dtype=np.float32)
            preds["lr_multiview"] = log_softmax(
                np.log(np.clip(lr_proba_raw, 1e-15, 1.0)) / max(temps["lr_multiview"], 1e-6), axis=1
            )
        if "ridge_multiview" in active and "ridge_multiview" in models:
            ds_rc = models["ridge_multiview"].decision_function(X_full)
            if ds_rc.ndim == 1:
                ds_rc = np.column_stack([-ds_rc, ds_rc])
            rc_proba_raw = softmax(ds_rc, axis=1).astype(np.float32)
            lp_rc = log_softmax(np.asarray(ds_rc, dtype=np.float64) / max(raw_t["ridge_multiview"], 1e-6), axis=1)
            preds["ridge_multiview"] = log_softmax(lp_rc / max(temps["ridge_multiview"], 1e-6), axis=1)
        if "lsvc_multiview" in active and "lsvc_multiview" in models:
            lp_svc = _decision_to_logp(models["lsvc_multiview"], X_full, raw_t["lsvc_multiview"])
            preds["lsvc_multiview"] = log_softmax(lp_svc / max(temps["lsvc_multiview"], 1e-6), axis=1)
        if "centered_twin_lr_ungrp" in active and "centered_twin_lr" in models:
            preds["centered_twin_lr_ungrp"] = _predict_logp_calibrated(
                models["centered_twin_lr"], X_full, temps["centered_twin_lr_ungrp"]
            )
        if "centered_twin_lr_grp" in active and "centered_twin_lr" in models and Xc is not None:
            preds["centered_twin_lr_grp"] = _predict_logp_calibrated(
                models["centered_twin_lr"], Xc, temps["centered_twin_lr_grp"]
            )
        if "centered_twin_ridge_grp" in active and "centered_twin_ridge" in models and Xc is not None:
            lp_tr = _decision_to_logp(models["centered_twin_ridge"], Xc, raw_t["centered_twin_ridge_grp"])
            preds["centered_twin_ridge_grp"] = log_softmax(lp_tr / max(temps["centered_twin_ridge_grp"], 1e-6), axis=1)

        if b.get("svd") is not None and (("lgbm_stylo_svd" in active) or ("lgbm_stylo_svd_meta" in active)):
            Z = b["svd"].transform(X_tf).astype(np.float32)
            Xl = np.hstack([S_raw, Z])
            if "lgbm_stylo_svd" in active and "lgbm_stylo_svd" in models:
                preds["lgbm_stylo_svd"] = _predict_logp_calibrated(
                    models["lgbm_stylo_svd"], Xl, temps["lgbm_stylo_svd"]
                )
            if "lgbm_stylo_svd_meta" in active and "lgbm_stylo_svd_meta" in models:
                Xm = np.hstack([Xl, lr_proba_raw, rc_proba_raw])
                preds["lgbm_stylo_svd_meta"] = _predict_logp_calibrated(
                    models["lgbm_stylo_svd_meta"], Xm, temps["lgbm_stylo_svd_meta"]
                )

        # Weighted log-prob blend (renormalize over available active models for safety)
        z = np.zeros((len(texts), len(b["labels"])), dtype=np.float64)
        w_sum = 0.0
        for m, w in zip(names, weights):
            if w > 0.0 and m in preds:
                z += w * preds[m]
                w_sum += w
        if w_sum <= 0.0:
            return np.full((len(texts), len(b["labels"])), -math.log(len(b["labels"])), dtype=np.float64)
        z /= w_sum
        out = log_softmax(z / max(blend_temp, 1e-6), axis=1)
        return np.nan_to_num(out, nan=-math.log(len(b["labels"])), neginf=-30.0, posinf=0.0)

    def predict_sibling_log_probs(
        self, texts: Sequence[str], group_ids: Optional[Sequence] = None
    ) -> Dict[str, np.ndarray]:
        clean_texts = [t if isinstance(t, str) else ("" if t is None else str(t)) for t in texts]
        shapes = [_to_text_shape(t) for t in clean_texts]
        puncts = [_to_punct_skeleton(t) for t in clean_texts]
        S_raw = extract_stylometry_matrix(clean_texts)
        return {
            fam: self._predict_family_log_probs(fam, clean_texts, shapes, puncts, S_raw, group_ids=group_ids)
            for fam in self.families
        }

    def refine(
        self,
        texts: Sequence[str],
        base_log_probs: np.ndarray,
        alpha: float = 0.10,
        group_ids: Optional[Sequence] = None,
        margin_gate: Optional[float] = None,
        veto_threshold: float = -25.0,
    ) -> np.ndarray:
        """Apply mass-preserving intra-lab sibling residual to `base_log_probs` (N x 18).

        Args:
            texts: Sequence of N passages.
            base_log_probs: (N, 18) array of log-probabilities from the base Kaggle stack.
            alpha: Residual blend weight in [0, 1] (default 0.10).
            group_ids: Optional (N,) array of prompt-cluster IDs for Centered Twin inference.
            margin_gate: If set (e.g. 0.65), scales alpha down linearly to 0 when the
                base stack's top-2 intra-lab probability margin exceeds `margin_gate`.
            veto_threshold: Entries below this relative log-prob inside a lab (hard typographic
                vetoes) are kept masked so sibling specialists never un-veto them.

        Returns:
            Updated (N, 18) float64 log-probability matrix with exact per-lab mass preservation.
        """
        alpha = float(np.clip(alpha, 0.0, 1.0))
        base = np.asarray(base_log_probs, dtype=np.float64)
        if base.ndim != 2 or base.shape[1] != len(self.labels):
            raise ValueError(f"Expected base_log_probs shape (N, {len(self.labels)}), got {base.shape}")
        n = base.shape[0]
        if len(texts) != n:
            raise ValueError(f"Length mismatch: len(texts)={len(texts)} vs base_log_probs.shape[0]={n}")
        if n == 0 or alpha == 0.0:
            return base.copy()

        # Sanitize input log-probs (preserve -inf hard vetoes cleanly via sentinel)
        base_clean = np.where(np.isnan(base), -30.0, base)
        out = base_clean.copy()

        # Compute sibling specialist log-probs for all families
        sib_lp_map = self.predict_sibling_log_probs(texts, group_ids=group_ids)

        for fam in self.families:
            cols = self.family_cols[fam]
            if len(cols) < 2:
                continue
            z_fam = base_clean[:, cols]  # (N, C_fam)
            sib_lp = sib_lp_map[fam]     # (N, C_fam)

            # Lab's total log-probability mass (strictly preserved!)
            lab_mass = logsumexp(z_fam, axis=1, keepdims=True)
            base_within = z_fam - lab_mass  # normalized within-lab log-probs

            # Identify hard vetoes inside this lab (either -inf or far below best sibling)
            row_max = np.max(base_within, axis=1, keepdims=True)
            veto_mask = (~np.isfinite(z_fam)) | ((base_within - row_max) <= veto_threshold)
            # Never veto every single sibling in a row
            all_vetoed = np.all(veto_mask, axis=1, keepdims=True)
            veto_mask = veto_mask & (~all_vetoed)

            # Optional margin-aware gating (stronger nudge on ambiguous sibling calls)
            if margin_gate is not None and margin_gate > 0.0:
                p_fam = np.exp(np.clip(base_within, -50.0, 0.0))
                top2 = np.partition(p_fam, -2, axis=1)[:, -2:]
                margin = top2[:, 1] - top2[:, 0]
                eff_alpha = np.clip((margin_gate - margin) / margin_gate, 0.0, 1.0) * alpha
                eff_alpha = eff_alpha[:, None]
            else:
                eff_alpha = np.full((n, 1), alpha, dtype=np.float64)

            # Log-linear residual combination inside the lab
            safe_base = np.where(veto_mask, 0.0, base_within)
            z_mix = (1.0 - eff_alpha) * safe_base + eff_alpha * sib_lp
            z_mix = np.where(veto_mask, -1e9, z_mix)
            # Re-normalize inside lab and restore exact total lab probability mass
            z_norm = log_softmax(z_mix, axis=1)
            out[:, cols] = lab_mass + z_norm

        # Final safety: replace any accidental NaN in finite rows while keeping hard vetoes (-1e9) intact
        out = np.where(np.isnan(out), base_clean, out)
        return out


# Module-level cache so repeated calls avoid reloading joblib files
_CACHED_DROPIN: Dict[Tuple[str, Tuple[str, ...]], SiblingResidualDropIn] = {}


def apply_sibling_residual(
    texts: Sequence[str],
    base_log_probs: np.ndarray,
    alpha: float = 0.10,
    models_dir: Optional[os.PathLike | str] = None,
    labels: Optional[Sequence[str]] = None,
    group_ids: Optional[Sequence] = None,
    margin_gate: Optional[float] = None,
    veto_threshold: float = -25.0,
) -> np.ndarray:
    """Single-function drop-in API for the 0.744 Kaggle notebook.

    Args:
        texts: list of test passages (length N)
        base_log_probs: (N, 18) log-probability matrix from the 0.744 Kaggle stack
        alpha: residual blend weight (default 0.10)
        models_dir: folder containing {gpt,claude,gemini,glm}.joblib
        labels: column order of base_log_probs (defaults to sorted canonical 18 labels)
        group_ids: optional recovered prompt-cluster IDs (enables Centered Twin models)
        margin_gate: optional margin threshold to gate alpha on confident rows
        veto_threshold: relative log-prob cutoff preserving existing hard vetoes

    Returns:
        Updated (N, 18) float64 log-probability matrix with strictly preserved per-lab mass.
    """
    mdir = str(Path(models_dir).resolve()) if models_dir is not None else str(DEFAULT_MODELS_DIR.resolve())
    lbl_key = tuple(labels) if labels is not None else tuple(CANONICAL_LABELS)
    cache_key = (mdir, lbl_key)
    if cache_key not in _CACHED_DROPIN:
        _CACHED_DROPIN[cache_key] = SiblingResidualDropIn(models_dir=mdir, labels=lbl_key)
    return _CACHED_DROPIN[cache_key].refine(
        texts=texts,
        base_log_probs=base_log_probs,
        alpha=alpha,
        group_ids=group_ids,
        margin_gate=margin_gate,
        veto_threshold=veto_threshold,
    )


def _verify_on_test_csv():
    import pandas as pd
    root = Path(__file__).resolve().parent.parent
    test_path = root / "test.csv"
    df_test = pd.read_csv(test_path)
    texts = df_test["text"].fillna("").astype(str).tolist()

    # Synthetic uniform base log-probs (and also test with a hard veto + non-uniform mass!)
    rng = np.random.default_rng(42)
    base_lp = log_softmax(rng.normal(0.0, 1.0, size=(len(texts), len(CANONICAL_LABELS))), axis=1)

    t0 = time.time()
    updated = apply_sibling_residual(texts, base_lp, alpha=0.10)
    dt = time.time() - t0

    assert updated.shape == base_lp.shape
    assert np.isfinite(updated).all(), "Found non-finite values!"
    assert not np.isnan(updated).any(), "Found NaNs!"

    # Check exact lab probability mass preservation
    dropin = SiblingResidualDropIn()
    max_mass_err = 0.0
    for fam, cols in dropin.family_cols.items():
        m_before = np.exp(logsumexp(base_lp[:, cols], axis=1))
        m_after = np.exp(logsumexp(updated[:, cols], axis=1))
        err = float(np.max(np.abs(m_before - m_after)))
        max_mass_err = max(max_mass_err, err)
        assert err < 1e-11, f"Mass error for {fam}: {err}"

    # Check singleton labs (kimi-k3, qwen3.8-max) untouched
    for single in ("kimi-k3", "qwen3.8-max"):
        ci = CANONICAL_LABELS.index(single)
        assert np.allclose(updated[:, ci], base_lp[:, ci], atol=1e-12), f"Singleton {single} modified!"

    # Check hard veto preservation
    veto_lp = base_lp.copy()
    veto_lp[0, CANONICAL_LABELS.index("gpt-5.6-sol")] = -40.0
    veto_out = apply_sibling_residual(texts, veto_lp, alpha=0.15)
    assert np.exp(veto_out[0, CANONICAL_LABELS.index("gpt-5.6-sol")]) < 1e-15, "Hard veto broken!"

    print(f"PASS: test.csv ({len(texts)} rows) refined in {dt:.3f}s | max_lab_mass_err={max_mass_err:.2e} | NaNs=0")
    for i in range(len(texts)):
        p_idx = int(updated[i].argmax())
        print(f"  row {i} id={df_test['id'].iloc[i]} top={CANONICAL_LABELS[p_idx]} (p={np.exp(updated[i, p_idx]):.3f})")


if __name__ == "__main__":
    _verify_on_test_csv()
