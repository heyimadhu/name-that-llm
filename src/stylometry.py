"""Deep authorship & stylometric feature engineering (zero-leakage).

Preserves all casing, punctuation, unicode, and whitespace.
Provides:
  - StylometricExtractor: dense numerical authorship features (micro-typography,
    formatting/structure, lexical & syntactic fingerprints, discourse markers,
    sentence-boundary & suffix rhythms).
  - MultiViewVectorizer: sklearn-compatible multi-view sparse TF-IDF transformer
    (char 2-5, char_wb 3-6, case+punct word 1-3, text-shape 2-6, plus optional
    punctuation-skeleton 1-5 view).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler, RobustScaler, StandardScaler

# ---------------------------------------------------------------------------
# Curated lexicons
# ---------------------------------------------------------------------------

FUNCTION_WORDS: Tuple[str, ...] = (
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
)
# Deduplicate preserving order
FUNCTION_WORDS = tuple(dict.fromkeys(FUNCTION_WORDS))

DISCOURSE_SINGLE: Tuple[str, ...] = (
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

DISCOURSE_PHRASES: Tuple[str, ...] = (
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

SENT_START_ARTICLES = {"the", "a", "an"}
SENT_START_DEMONST = {"this", "these", "that", "those"}
SENT_START_PRONOUNS = {"i", "we", "you", "they", "he", "she", "it", "one"}
SENT_START_PREPS = {
    "in", "on", "at", "by", "for", "from", "with", "under", "over", "across",
    "through", "between", "within", "without", "beyond", "during", "after",
    "before", "amid", "amidst", "despite", "against", "around", "toward",
    "towards", "upon", "into", "throughout", "beneath", "behind", "beside",
}
SENT_START_SUBORD = {
    "when", "while", "as", "although", "though", "because", "if", "since",
    "once", "until", "unless", "whereas", "where", "even", "whether",
}
SENT_START_CONTRAST = {
    "yet", "but", "and", "or", "so", "still", "however", "moreover",
    "furthermore", "nevertheless", "nonetheless", "thus", "therefore",
    "hence", "consequently", "meanwhile", "instead", "rather", "indeed",
    "likewise", "similarly", "conversely", "crucially", "notably",
    "ultimately", "overall", "finally", "first", "second", "third",
}

SUFFIXES: Tuple[str, ...] = (
    "tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism", "ist",
    "ous", "ive", "able", "ible", "ful", "less", "ish", "ary", "ory",
    "ize", "ise", "ate", "ify", "ly", "ing", "ed", "er", "est", "al", "ic",
)

CONTRACTIONS_LIST: Tuple[str, ...] = (
    "n't", "'s", "'re", "'ve", "'ll", "'d", "'m",
    "it's", "don't", "doesn't", "didn't", "can't", "won't", "wouldn't",
    "couldn't", "shouldn't", "isn't", "aren't", "wasn't", "weren't",
    "that's", "there's", "what's", "who's", "here's", "they're", "we're",
    "you're", "i'm", "we've", "they've", "it'll", "we'll",
)

# Precompiled regexes
RE_WORD = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)*")
RE_WORD_RAW = re.compile(r"\S+")
RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\u201c'\u2018(\[])")
RE_PARAGRAPH = re.compile(r"\n\s*\n+")
RE_BULLET = re.compile(r"(?m)^\s*[-*\u2022\u2013]\s+")
RE_NUMBERED = re.compile(r"(?m)^\s*\d+[.)]\s+")
RE_HEADING = re.compile(r"(?m)^\s*#{1,6}\s+")
RE_MD_BOLD = re.compile(r"\*\*[^*\n]+\*\*")
RE_MD_ITAL = re.compile(r"(?<!\*)\*[^*\n]+\*(?!\*)")
RE_MD_UNDER = re.compile(r"__[^_\n]+__")
RE_BACKTICK_BLOCK = re.compile(r"```")
RE_BACKTICK_INLINE = re.compile(r"(?<!`)`[^`\n]+`(?!`)")
RE_COLON_LIST = re.compile(r":\s*\n\s*(?:[-*\u2022\u2013]|\d+[.)])\s+")
RE_COLON_QUOTE = re.compile(r':\s*["\u201c]')
RE_COLON_UPPER = re.compile(r":\s+[A-Z]")
RE_COLON_LOWER = re.compile(r":\s+[a-z]")
RE_EM_SPACE_BOTH = re.compile(r" \u2014 ")
RE_EM_TIGHT = re.compile(r"\S\u2014\S")
RE_EM_LEFT_SPACE = re.compile(r" \u2014\S")
RE_EM_RIGHT_SPACE = re.compile(r"\S\u2014 ")
RE_EM_LOWER = re.compile(r"\u2014\s?[a-z]")
RE_EM_UPPER = re.compile(r"\u2014\s?[A-Z]")
RE_EN_SPACED = re.compile(r" \u2013 ")
RE_HYPHEN_COMPOUND = re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b")
RE_HYPHEN_TRIPLE = re.compile(r"\b[A-Za-z]+-[A-Za-z]+-[A-Za-z]+\b")
RE_DOUBLE_HYPHEN = re.compile(r"(?<!-)--(?!-)")
RE_TRIPLE_HYPHEN = re.compile(r"---")
RE_SPACED_HYPHEN = re.compile(r" - ")
RE_ELLIPSIS_ASCII = re.compile(r"\.\.\.")
RE_OXFORD_COMMA = re.compile(r",\s+(?:and|or)\s+", re.IGNORECASE)
RE_NUMBER_TOK = re.compile(r"\b\d+(?:[.,]\d+)*\b")
RE_VOWEL_GROUP = re.compile(r"[aeiouyAEIOUY]+")
RE_ALLCAPS_WORD = re.compile(r"\b[A-Z]{2,}\b")
RE_TITLE_WORD = re.compile(r"\b[A-Z][a-z]+\b")
RE_CONTRACTION_STR = re.compile(r"\b[A-Za-z]+'[A-Za-z]+\b")
RE_CONTRACTION_CURLY = re.compile(r"\b[A-Za-z]+\u2019[A-Za-z]+\b")
RE_QUOTE_PAIR_CURLY = re.compile(r"\u201c[^\u201d\n]*\u201d")
RE_QUOTE_PAIR_STR = re.compile(r'"[^"\n]*"')
RE_PAREN_PAIR = re.compile(r"\([^)\n]*\)")
RE_DIGIT = re.compile(r"\d")
RE_UPPER = re.compile(r"[A-Z]")
RE_LOWER = re.compile(r"[a-z]")
RE_UPPER_UNI = re.compile(r"[A-Z\u00C0-\u00D6\u00D8-\u00DE]")
RE_LOWER_UNI = re.compile(r"[a-z\u00DF-\u00F6\u00F8-\u00FF]")
RE_NON_ASCII = re.compile(r"[^\x00-\x7F]")
RE_DOUBLE_SPACE = re.compile(r"  +")
RE_WS_BEFORE_NL = re.compile(r"[ \t]+\n")

# Punctuation skeleton mapping: keep punctuation & structure, collapse letters/digits
RE_ALPHA_RUN = re.compile(r"[A-Za-z\u00C0-\u024F]+")
RE_DIGIT_RUN = re.compile(r"\d+")


# ---------------------------------------------------------------------------
# View transforms (stateless, casing/punct/unicode/whitespace preserving)
# ---------------------------------------------------------------------------

def to_text_shape(text: str) -> str:
    """Replace uppercase letters with X, lowercase with x, digits with d.
    Preserves ALL punctuation, unicode symbols, apostrophes, dashes, quotes, and whitespace.
    """
    out = []
    for ch in text:
        if "A" <= ch <= "Z":
            out.append("X")
        elif "a" <= ch <= "z":
            out.append("x")
        elif "0" <= ch <= "9":
            out.append("d")
        elif ch.isupper():
            out.append("X")
        elif ch.islower():
            out.append("x")
        elif ch.isdigit():
            out.append("d")
        else:
            out.append(ch)
    return "".join(out)


def to_punct_skeleton(text: str) -> str:
    """Collapse alphabetic words to 'W', numbers to 'N', keeping exact punctuation & spacing."""
    s = RE_ALPHA_RUN.sub("W", text)
    s = RE_DIGIT_RUN.sub("N", s)
    return s


# ---------------------------------------------------------------------------
# Helper stats
# ---------------------------------------------------------------------------

def _safe_skew(arr: np.ndarray) -> float:
    if arr.size < 3:
        return 0.0
    m = float(arr.mean())
    s = float(arr.std())
    if s < 1e-12:
        return 0.0
    return float(np.mean(((arr - m) / s) ** 3))


def _safe_stats(vals: List[float]) -> Tuple[float, float, float, float, float, float]:
    """Return mean, std, min, max, median, skew."""
    if not vals:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    a = np.asarray(vals, dtype=np.float64)
    return (
        float(a.mean()),
        float(a.std()),
        float(a.min()),
        float(a.max()),
        float(np.median(a)),
        _safe_skew(a),
    )


def _moving_avg_ttr(tokens: List[str], window: int = 40) -> float:
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    step = max(1, (n - window) // 10)
    ttrs = [len(set(tokens[i:i + window])) / window for i in range(0, n - window + 1, step)]
    return float(np.mean(ttrs))


def _syllable_proxy(word: str) -> int:
    groups = RE_VOWEL_GROUP.findall(word)
    n = len(groups)
    if n > 1 and word.lower().endswith("e"):
        n -= 1
    return max(1, n)


def _pos_proxy_bucket(word: str) -> List[float]:
    """Lightweight suffix/function indicator vector for a boundary word."""
    w = word.lower().replace("\u2019", "'")
    return [
        float(w in SENT_START_ARTICLES),
        float(w in SENT_START_DEMONST),
        float(w in SENT_START_PRONOUNS),
        float(w in SENT_START_PREPS),
        float(w in SENT_START_SUBORD),
        float(w in SENT_START_CONTRAST),
        float(w.endswith("ly")),
        float(w.endswith("ing")),
        float(w.endswith("ed")),
        float(w.endswith(("tion", "sion", "ment", "ness", "ity"))),
        float(w.endswith(("ous", "ive", "able", "ible", "al", "ic"))),
        float(w.endswith("s") and len(w) > 3),
        float(len(w) <= 3),
        float(len(w) >= 8),
        float(word[:1].isupper()),
    ]


# ---------------------------------------------------------------------------
# Feature names + single-text extraction
# ---------------------------------------------------------------------------

def _build_feature_names() -> List[str]:
    names: List[str] = []

    # 1. Micro-typography (raw counts + per-100-char ratios + special ratios/flags)
    micro_keys = [
        "em_dash", "em_space_both", "em_tight", "em_left_space", "em_right_space",
        "em_lower", "em_upper",
        "en_dash", "en_spaced", "double_hyphen", "triple_hyphen", "spaced_hyphen",
        "curly_apos", "curly_lquote_s", "str_apos",
        "curly_lquote_d", "curly_rquote_d", "curly_dquote_total", "str_dquote",
        "ellipsis_uni", "ellipsis_ascii",
        "semicolon", "colon", "comma", "period", "excl", "quest",
        "lparen", "rparen", "lbrack", "rbrack", "lbrace", "rbrace",
        "slash", "backslash", "percent", "ampersand", "dollar", "hash", "at",
        "plus", "equals", "tilde", "pipe", "non_ascii", "double_space",
        "oxford_comma", "colon_space", "semicolon_space", "colon_upper", "colon_lower",
        "colon_quote", "quote_pair_curly", "quote_pair_str", "paren_pair",
    ]
    for k in micro_keys:
        names.append(f"cnt_{k}")
        names.append(f"pct_{k}")

    names.extend([
        "has_em_dash", "has_em_space_both", "has_em_tight", "has_en_dash",
        "has_curly_apos", "has_str_apos", "has_curly_dquote", "has_str_dquote",
        "has_ellipsis_uni", "has_ellipsis_ascii", "has_semicolon", "has_colon",
        "has_paren", "has_excl", "has_quest", "has_non_ascii", "has_double_hyphen",
        "has_both_apos_styles", "has_both_dquote_styles",
        "has_em_space_only", "has_em_tight_only",
        "ratio_curly_apos", "ratio_curly_dquote", "ratio_em_spaced",
        "ratio_em_tight", "ratio_semi_to_colon", "ratio_em_to_comma",
        "ratio_paren_to_em", "ratio_colon_to_sent", "ratio_semi_to_sent",
        "ratio_comma_to_sent", "ratio_em_to_sent", "ratio_punct_to_char",
        "punct_diversity", "ratio_colon_upper", "ratio_em_lower",
        "ratio_ellipsis_uni", "smart_punct_total_pct",
    ])

    # 2. Formatting & structure
    names.extend([
        "char_len", "log_char_len", "alpha_len", "space_ratio", "digit_ratio",
        "upper_ratio", "lower_ratio", "ws_ratio", "n_words", "log_n_words",
        "n_raw_tokens", "n_sents", "log_n_sents", "n_paras", "n_lines",
        "n_newlines", "pct_newlines", "n_double_nl", "starts_nl", "ends_nl",
        "ws_before_nl", "n_bullets", "n_numbered", "n_headings",
        "n_md_bold", "n_md_ital", "n_md_under", "n_backtick_block", "n_backtick_inline",
        "n_colon_list", "has_newline", "has_list", "has_markdown",
        "n_numbers", "pct_numbers", "n_allcaps", "pct_allcaps",
        "n_title_words", "pct_title_words", "mid_sent_cap_ratio",
        "para_len_mean", "para_len_std", "words_per_para",
    ])
    for stat in ("mean", "std", "min", "max", "median", "skew"):
        names.append(f"sent_words_{stat}")
    for stat in ("mean", "std", "min", "max", "median", "skew"):
        names.append(f"sent_chars_{stat}")
    names.extend([
        "sent_words_cv", "sent_words_burst", "sent_words_iqr",
        "first_sent_words", "last_sent_words", "first_to_last_sent_ratio",
        "short_sent_frac", "long_sent_frac", "words_per_comma",
    ])
    for stat in ("mean", "std", "min", "max", "median", "skew"):
        names.append(f"word_len_{stat}")
    names.extend([
        "word_frac_le3", "word_frac_4_6", "word_frac_ge7", "word_frac_ge10",
        "syll_mean", "syll_std",
        "sent_end_period_frac", "sent_end_quest_frac", "sent_end_excl_frac",
        "sent_end_quote_frac",
    ])

    # 3. Lexical & syntactic fingerprints
    names.extend([
        "ttr", "root_ttr", "log_ttr", "ma_ttr_40", "hapax_ratio", "dis_ratio",
        "yules_k", "mean_word_freq", "max_word_freq_ratio", "unique_words_log",
        "contr_str_cnt", "contr_curly_cnt", "contr_total_cnt", "contr_rate_per_100w",
        "contr_curly_share", "hyphen_compound_cnt", "hyphen_compound_rate",
        "hyphen_triple_cnt", "hyphen_total_cnt", "hyphen_rate_per_100c",
    ])
    for c in CONTRACTIONS_LIST:
        names.append(f"contr_{c}")

    for fw in FUNCTION_WORDS:
        names.append(f"fw_{fw}")
    names.append("func_word_total_rate")

    for dw in DISCOURSE_SINGLE:
        names.append(f"disc_{dw}")
    names.append("disc_single_total_rate")

    for ph in DISCOURSE_PHRASES:
        names.append(f"phr_{ph.replace(' ', '_')}")
    names.append("disc_phrase_total_rate")

    for sf in SUFFIXES:
        names.append(f"suf_{sf}")
    names.append("latinate_suffix_rate")

    # Sentence start pattern rates
    for k in (
        "article", "demonst", "pronoun", "prep", "subord", "contrast",
        "ly_adv", "gerund_ing", "participle_ed", "short_word", "long_word",
        "quote_start", "number_start",
    ):
        names.append(f"sstart_{k}")

    # First-word and last-word POS/function pattern buckets
    bnames = (
        "art", "dem", "pron", "prep", "sub", "contr",
        "ly", "ing", "ed", "noun_suf", "adj_suf", "pl_s", "short", "long", "cap",
    )
    for prefix in ("firstw", "lastw"):
        for b in bnames:
            names.append(f"{prefix}_{b}")

    # Passage opening/closing micro-features
    names.extend([
        "first_word_len", "last_word_len", "ends_with_period",
        "ends_with_quest", "ends_with_excl", "ends_with_quote",
        "starts_with_quote", "starts_with_the", "has_leading_ws", "has_trailing_ws",
    ])
    # Word length histogram (len 1..12+)
    for wl in range(1, 13):
        names.append(f"wlen_bin_{wl}")
    # Sentence-internal char entropy & uppercase-after-punct stats
    names.extend([
        "char_entropy", "word_entropy", "avg_clause_chars", "colon_paren_ratio",
        "comma_per_word", "punct_per_word", "non_space_punct_ratio",
    ])
    return names


FEATURE_NAMES: List[str] = _build_feature_names()


def extract_stylometry_row(text: str) -> np.ndarray:
    """Extract all dense stylometric features from a single passage."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    n_chars = len(text)
    denom_c = max(n_chars, 1) / 100.0  # per-100-char scaling
    feats: List[float] = []

    # --- 1. Micro-typography ---
    cnt_em_dash = text.count("\u2014")
    cnt_em_space_both = len(RE_EM_SPACE_BOTH.findall(text))
    cnt_em_tight = len(RE_EM_TIGHT.findall(text))
    cnt_em_left_space = len(RE_EM_LEFT_SPACE.findall(text))
    cnt_em_right_space = len(RE_EM_RIGHT_SPACE.findall(text))
    cnt_em_lower = len(RE_EM_LOWER.findall(text))
    cnt_em_upper = len(RE_EM_UPPER.findall(text))
    cnt_en_dash = text.count("\u2013")
    cnt_en_spaced = len(RE_EN_SPACED.findall(text))
    cnt_double_hyphen = len(RE_DOUBLE_HYPHEN.findall(text))
    cnt_triple_hyphen = len(RE_TRIPLE_HYPHEN.findall(text))
    cnt_spaced_hyphen = len(RE_SPACED_HYPHEN.findall(text))

    cnt_curly_apos = text.count("\u2019")
    cnt_curly_lquote_s = text.count("\u2018")
    cnt_str_apos = text.count("'")
    cnt_curly_lquote_d = text.count("\u201c")
    cnt_curly_rquote_d = text.count("\u201d")
    cnt_curly_dquote_total = cnt_curly_lquote_d + cnt_curly_rquote_d
    cnt_str_dquote = text.count('"')

    cnt_ellipsis_uni = text.count("\u2026")
    cnt_ellipsis_ascii = len(RE_ELLIPSIS_ASCII.findall(text))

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
    cnt_non_ascii = len(RE_NON_ASCII.findall(text))
    cnt_double_space = len(RE_DOUBLE_SPACE.findall(text))
    cnt_oxford = len(RE_OXFORD_COMMA.findall(text))
    cnt_colon_space = text.count(": ")
    cnt_semi_space = text.count("; ")
    cnt_colon_upper = len(RE_COLON_UPPER.findall(text))
    cnt_colon_lower = len(RE_COLON_LOWER.findall(text))
    cnt_colon_quote = len(RE_COLON_QUOTE.findall(text))
    cnt_quote_pair_curly = len(RE_QUOTE_PAIR_CURLY.findall(text))
    cnt_quote_pair_str = len(RE_QUOTE_PAIR_STR.findall(text))
    cnt_paren_pair = len(RE_PAREN_PAIR.findall(text))

    micro_counts = (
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
    )
    for v in micro_counts:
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

    # Sentences & words (needed for ratios)
    raw_tokens = RE_WORD_RAW.findall(text)
    words = RE_WORD.findall(text)
    words_low = [w.lower().replace("\u2019", "'") for w in words]
    n_words = len(words)
    denom_w = max(n_words, 1) / 100.0
    sents = [s.strip() for s in RE_SENT_SPLIT.split(text.strip()) if s.strip()] if text.strip() else []
    n_sents = max(len(sents), 1)

    feats.extend([
        float(cnt_em_dash > 0),
        float(cnt_em_space_both > 0),
        float(cnt_em_tight > 0),
        float(cnt_en_dash > 0),
        float(cnt_curly_apos > 0),
        float(cnt_str_apos > 0),
        float(cnt_curly_dquote_total > 0),
        float(cnt_str_dquote > 0),
        float(cnt_ellipsis_uni > 0),
        float(cnt_ellipsis_ascii > 0),
        float(cnt_semi > 0),
        float(cnt_colon > 0),
        float(cnt_lparen > 0),
        float(cnt_excl > 0),
        float(cnt_quest > 0),
        float(cnt_non_ascii > 0),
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
        cnt_colon / n_sents,
        cnt_semi / n_sents,
        cnt_comma / n_sents,
        cnt_em_dash / n_sents,
        tot_punct / max(n_chars, 1),
        float(distinct_punct),
        cnt_colon_upper / max(cnt_colon_upper + cnt_colon_lower, 1),
        cnt_em_lower / max(cnt_em_lower + cnt_em_upper, 1),
        cnt_ellipsis_uni / max(tot_ell, 1) if tot_ell > 0 else -0.5,
        (cnt_em_dash + cnt_en_dash + cnt_curly_apos + cnt_curly_lquote_s + cnt_curly_dquote_total + cnt_ellipsis_uni) / denom_c,
    ])

    # --- 2. Formatting & structure ---
    n_alpha = sum(1 for c in text if c.isalpha())
    n_upper = sum(1 for c in text if c.isupper())
    n_lower = sum(1 for c in text if c.islower())
    n_digit = sum(1 for c in text if c.isdigit())
    n_space = text.count(" ")
    n_ws = sum(1 for c in text if c.isspace())

    n_nl = text.count("\n")
    n_double_nl = text.count("\n\n")
    paras = [p.strip() for p in RE_PARAGRAPH.split(text.strip()) if p.strip()] if text.strip() else []
    n_paras = len(paras)
    lines = text.splitlines() if text else []
    n_lines = len(lines)
    n_bullets = len(RE_BULLET.findall(text))
    n_numbered = len(RE_NUMBERED.findall(text))
    n_headings = len(RE_HEADING.findall(text))
    n_md_bold = len(RE_MD_BOLD.findall(text))
    n_md_ital = len(RE_MD_ITAL.findall(text))
    n_md_under = len(RE_MD_UNDER.findall(text))
    n_bt_block = len(RE_BACKTICK_BLOCK.findall(text))
    n_bt_inline = len(RE_BACKTICK_INLINE.findall(text))
    n_colon_list = len(RE_COLON_LIST.findall(text))
    n_ws_before_nl = len(RE_WS_BEFORE_NL.findall(text))
    n_numbers = len(RE_NUMBER_TOK.findall(text))
    n_allcaps = len(RE_ALLCAPS_WORD.findall(text))
    n_title = len(RE_TITLE_WORD.findall(text))

    # Mid-sentence capitalization (exclude sentence-initial word)
    mid_cap = 0
    mid_tot = 0
    for s in sents:
        sw = RE_WORD.findall(s)
        if len(sw) > 1:
            for w in sw[1:]:
                mid_tot += 1
                if w[0].isupper():
                    mid_cap += 1

    para_lens = [float(len(p)) for p in paras]
    p_mean, p_std, _, _, _, _ = _safe_stats(para_lens)

    feats.extend([
        float(n_chars), math.log1p(n_chars), float(n_alpha),
        n_space / max(n_chars, 1), n_digit / max(n_chars, 1),
        n_upper / max(n_alpha, 1), n_lower / max(n_alpha, 1),
        n_ws / max(n_chars, 1), float(n_words), math.log1p(n_words),
        float(len(raw_tokens)), float(len(sents)), math.log1p(len(sents)),
        float(n_paras), float(n_lines), float(n_nl), n_nl / denom_c,
        float(n_double_nl),
        float(text.startswith("\n")), float(text.endswith("\n")),
        float(n_ws_before_nl), float(n_bullets), float(n_numbered), float(n_headings),
        float(n_md_bold), float(n_md_ital), float(n_md_under),
        float(n_bt_block), float(n_bt_inline), float(n_colon_list),
        float(n_nl > 0), float(n_bullets + n_numbered > 0),
        float(n_md_bold + n_md_ital + n_md_under + n_bt_block + n_bt_inline + n_headings > 0),
        float(n_numbers), n_numbers / denom_w,
        float(n_allcaps), n_allcaps / denom_w,
        float(n_title), n_title / denom_w,
        mid_cap / max(mid_tot, 1),
        p_mean, p_std, n_words / max(n_paras, 1),
    ])

    sent_w_lens = [float(len(RE_WORD.findall(s))) for s in sents]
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
        sw_cv, sw_burst, sw_iqr,
        first_sw, last_sw, first_sw / max(last_sw, 1.0),
        float(np.mean(sw_arr <= 12)), float(np.mean(sw_arr >= 28)),
        n_words / max(cnt_comma + n_sents, 1),
    ])

    word_lens = [float(len(w)) for w in words]
    wl_stats = _safe_stats(word_lens)
    feats.extend(wl_stats)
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

    # --- 3. Lexical & syntactic fingerprints ---
    wc = Counter(words_low)
    n_uniq = len(wc)
    n_hapax = sum(1 for _, v in wc.items() if v == 1)
    n_dis = sum(1 for _, v in wc.items() if v == 2)
    ttr = n_uniq / max(n_words, 1)
    root_ttr = n_uniq / math.sqrt(max(n_words, 1))
    log_ttr = math.log(max(n_uniq, 1)) / max(math.log(max(n_words, 2)), 1e-6)
    ma_ttr = _moving_avg_ttr(words_low, 40)
    hapax_ratio = n_hapax / max(n_words, 1)
    dis_ratio = n_dis / max(n_words, 1)
    # Yule's K
    if n_words > 1:
        freq_of_freq = Counter(wc.values())
        m2 = sum(i * i * vi for i, vi in freq_of_freq.items())
        yules_k = 10000.0 * (m2 - n_words) / (n_words * n_words)
    else:
        yules_k = 0.0
    max_wf = max(wc.values()) if wc else 0

    contr_str = RE_CONTRACTION_STR.findall(text)
    contr_curly = RE_CONTRACTION_CURLY.findall(text)
    n_contr_str = len(contr_str)
    n_contr_curly = len(contr_curly)
    n_contr_tot = n_contr_str + n_contr_curly
    n_hyph_2 = len(RE_HYPHEN_COMPOUND.findall(text))
    n_hyph_3 = len(RE_HYPHEN_TRIPLE.findall(text))
    n_hyph_tot = text.count("-")

    feats.extend([
        ttr, root_ttr, log_ttr, ma_ttr, hapax_ratio, dis_ratio,
        yules_k, n_words / max(n_uniq, 1), max_wf / max(n_words, 1), math.log1p(n_uniq),
        float(n_contr_str), float(n_contr_curly), float(n_contr_tot), n_contr_tot / denom_w,
        n_contr_curly / max(n_contr_tot, 1) if n_contr_tot > 0 else -0.5,
        float(n_hyph_2), n_hyph_2 / denom_w, float(n_hyph_3), float(n_hyph_tot), n_hyph_tot / denom_c,
    ])

    low_norm = text.lower().replace("\u2019", "'")
    for c in CONTRACTIONS_LIST:
        feats.append(low_norm.count(c) / denom_w)

    # Function words
    fw_sum = 0.0
    for fw in FUNCTION_WORDS:
        r = wc.get(fw, 0) / denom_w
        feats.append(r)
        fw_sum += r
    feats.append(fw_sum)

    # Discourse single words
    ds_sum = 0.0
    for dw in DISCOURSE_SINGLE:
        r = wc.get(dw, 0) / denom_w
        feats.append(r)
        ds_sum += r
    feats.append(ds_sum)

    # Discourse phrases (word-boundary padded check via space/punct-safe regex or simple padded string)
    padded = " " + re.sub(r"[^a-z0-9'\s]", " ", low_norm) + " "
    padded = re.sub(r"\s+", " ", padded)
    dp_sum = 0.0
    for ph in DISCOURSE_PHRASES:
        r = padded.count(f" {ph} ") / denom_w
        feats.append(r)
        dp_sum += r
    feats.append(dp_sum)

    # Suffix distribution
    suf_counts = {sf: 0 for sf in SUFFIXES}
    for w in words_low:
        lw = len(w)
        if lw < 4:
            continue
        for sf in SUFFIXES:
            if lw > len(sf) + 1 and w.endswith(sf):
                suf_counts[sf] += 1
    lat_sum = 0.0
    for sf in SUFFIXES:
        r = suf_counts[sf] / denom_w
        feats.append(r)
        if sf in ("tion", "sion", "ment", "ity", "ance", "ence", "ous", "ive", "able", "ible", "ate", "ify"):
            lat_sum += r
    feats.append(lat_sum)

    # Sentence-start patterns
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
        sw = RE_WORD.findall(s)
        if not sw:
            continue
        w0 = sw[0].lower().replace("\u2019", "'")
        if w0 in SENT_START_ARTICLES:
            ss["article"] += 1
        if w0 in SENT_START_DEMONST:
            ss["demonst"] += 1
        if w0 in SENT_START_PRONOUNS:
            ss["pronoun"] += 1
        if w0 in SENT_START_PREPS:
            ss["prep"] += 1
        if w0 in SENT_START_SUBORD:
            ss["subord"] += 1
        if w0 in SENT_START_CONTRAST:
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

    # First & last word buckets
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
        float(stripped.endswith(".")),
        float(stripped.endswith("?")),
        float(stripped.endswith("!")),
        float(stripped[-1:] in ('"', "\u201d", "'", "\u2019")),
        float(stripped[:1] in ('"', "\u201c", "'", "\u2018")),
        float(words_low[0] == "the") if words_low else 0.0,
        float(text != text.lstrip()),
        float(text != text.rstrip()),
    ])

    # Word length histogram 1..12+
    bins = np.zeros(12, dtype=np.float64)
    for w in words:
        idx = min(len(w), 12) - 1
        if idx >= 0:
            bins[idx] += 1.0
    if n_words > 0:
        bins /= n_words
    feats.extend(bins.tolist())

    # Character & word entropy + clause proxy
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

    arr = np.asarray(feats, dtype=np.float32)
    return arr


def extract_stylometry_matrix(texts: Sequence[str]) -> np.ndarray:
    rows = [extract_stylometry_row(t) for t in texts]
    mat = np.vstack(rows)
    np.nan_to_num(mat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return mat


# ---------------------------------------------------------------------------
# Sklearn transformers
# ---------------------------------------------------------------------------

class StylometricTransformer(BaseEstimator, TransformerMixin):
    """Extracts dense stylometric features (stateless extraction)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return extract_stylometry_matrix(list(X))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)


class MultiViewTfidf(BaseEstimator, TransformerMixin):
    """Multi-view sparse TF-IDF preserving casing, punctuation, unicode & whitespace.

    Views:
      1. char      : 2-5 char n-grams, lowercase=False, sublinear_tf=True
      2. char_wb   : 3-6 char_wb n-grams, lowercase=False, sublinear_tf=True
      3. word      : 1-3 word+punct n-grams, lowercase=False, sublinear_tf=True
      4. shape     : Text-Shape (X/x/d + exact punct/ws), 2-6 char n-grams
      5. punct     : (optional) Punctuation skeleton (W/N + exact punct/ws), 2-5 char n-grams
    """

    def __init__(
        self,
        min_df: int = 2,
        max_features_char: int = 35000,
        max_features_char_wb: int = 35000,
        max_features_word: int = 25000,
        max_features_shape: int = 20000,
        max_features_punct: int = 10000,
        use_punct_view: bool = True,
        weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 0.85, 0.65),
    ):
        self.min_df = min_df
        self.max_features_char = max_features_char
        self.max_features_char_wb = max_features_char_wb
        self.max_features_word = max_features_word
        self.max_features_shape = max_features_shape
        self.max_features_punct = max_features_punct
        self.use_punct_view = use_punct_view
        self.weights = weights

    def _make_vectorizers(self):
        v_char = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), lowercase=False,
            sublinear_tf=True, min_df=self.min_df,
            max_features=self.max_features_char, dtype=np.float32,
            strip_accents=None,
        )
        v_cwb = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 6), lowercase=False,
            sublinear_tf=True, min_df=self.min_df,
            max_features=self.max_features_char_wb, dtype=np.float32,
            strip_accents=None,
        )
        v_word = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 3), lowercase=False,
            token_pattern=r"(?u)\b\w+(?:['\u2019]\w+)*\b|[^\w\s]",
            sublinear_tf=True, min_df=self.min_df,
            max_features=self.max_features_word, dtype=np.float32,
            strip_accents=None,
        )
        v_shape = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 6), lowercase=False,
            sublinear_tf=True, min_df=self.min_df,
            max_features=self.max_features_shape, dtype=np.float32,
            strip_accents=None,
        )
        v_punct = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), lowercase=False,
            sublinear_tf=True, min_df=self.min_df,
            max_features=self.max_features_punct, dtype=np.float32,
            strip_accents=None,
        ) if self.use_punct_view else None
        return v_char, v_cwb, v_word, v_shape, v_punct

    def fit(self, X: Sequence[str], y=None):
        texts = [t if isinstance(t, str) else "" for t in X]
        shapes = [to_text_shape(t) for t in texts]
        self.v_char_, self.v_cwb_, self.v_word_, self.v_shape_, self.v_punct_ = self._make_vectorizers()
        self.v_char_.fit(texts)
        self.v_cwb_.fit(texts)
        self.v_word_.fit(texts)
        self.v_shape_.fit(shapes)
        if self.use_punct_view:
            puncts = [to_punct_skeleton(t) for t in texts]
            self.v_punct_.fit(puncts)
        return self

    def transform_views(self, X: Sequence[str]) -> Dict[str, sparse.csr_matrix]:
        texts = [t if isinstance(t, str) else "" for t in X]
        shapes = [to_text_shape(t) for t in texts]
        views = {
            "char": self.v_char_.transform(texts),
            "char_wb": self.v_cwb_.transform(texts),
            "word": self.v_word_.transform(texts),
            "shape": self.v_shape_.transform(shapes),
        }
        if self.use_punct_view:
            puncts = [to_punct_skeleton(t) for t in texts]
            views["punct"] = self.v_punct_.transform(puncts)
        return views

    def transform(self, X: Sequence[str]) -> sparse.csr_matrix:
        views = self.transform_views(X)
        w = self.weights
        blocks = [
            views["char"] * w[0],
            views["char_wb"] * w[1],
            views["word"] * w[2],
            views["shape"] * w[3],
        ]
        if self.use_punct_view:
            blocks.append(views["punct"] * w[4])
        return sparse.hstack(blocks, format="csr", dtype=np.float32)

    def fit_transform(self, X: Sequence[str], y=None) -> sparse.csr_matrix:
        texts = [t if isinstance(t, str) else "" for t in X]
        shapes = [to_text_shape(t) for t in texts]
        self.v_char_, self.v_cwb_, self.v_word_, self.v_shape_, self.v_punct_ = self._make_vectorizers()
        w = self.weights
        blocks = [
            self.v_char_.fit_transform(texts) * w[0],
            self.v_cwb_.fit_transform(texts) * w[1],
            self.v_word_.fit_transform(texts) * w[2],
            self.v_shape_.fit_transform(shapes) * w[3],
        ]
        if self.use_punct_view:
            puncts = [to_punct_skeleton(t) for t in texts]
            blocks.append(self.v_punct_.fit_transform(puncts) * w[4])
        return sparse.hstack(blocks, format="csr", dtype=np.float32)


def center_by_group_dense(X: np.ndarray, groups: Sequence) -> np.ndarray:
    """Subtract group mean within each prompt group (requires group size >= 2 to remove bias)."""
    out = np.asarray(X, dtype=np.float32).copy()
    g_arr = np.asarray(groups)
    for g in np.unique(g_arr):
        mask = g_arr == g
        if mask.sum() >= 2:
            out[mask] -= out[mask].mean(axis=0, keepdims=True)
    return out


def center_by_group_sparse(X: sparse.csr_matrix, groups: Sequence) -> sparse.csr_matrix:
    """Subtract prompt-group mean feature vector from each row in sparse format (memory-safe)."""
    g_arr = np.asarray(groups)
    uniq = np.unique(g_arr)
    # Build group-mean subtraction only for groups with >= 2 members
    rows_out = []
    # Keep original order using index mapping
    order = np.empty(X.shape[0], dtype=np.int64)
    pos = 0
    for g in uniq:
        idx = np.where(g_arr == g)[0]
        blk = X[idx]
        if idx.size >= 2:
            mean_vec = np.asarray(blk.mean(axis=0))
            # Convert block to dense only if small, else subtract via csr outer-free
            # Groups are <= 18 rows, so dense per-group block is tiny? Wait: vocab ~100k -> 18*100k*4B = 7MB, fine!
            blk_c = blk.toarray() - mean_vec
            rows_out.append(sparse.csr_matrix(blk_c, dtype=np.float32))
        else:
            rows_out.append(blk.astype(np.float32))
        order[idx] = np.arange(pos, pos + idx.size)
        pos += idx.size
    stacked = sparse.vstack(rows_out, format="csr", dtype=np.float32)
    return stacked[order]


def center_by_group_sparse_fast(X: sparse.csr_matrix, groups: Sequence) -> sparse.csr_matrix:
    """Fast group centering using sparse indicator matrix: X - G @ X (zero dense alloc)."""
    g_arr = np.asarray(groups)
    uniq, inv = np.unique(g_arr, return_inverse=True)
    counts = np.bincount(inv)
    n = X.shape[0]
    m = uniq.size
    # Group averaging matrix A: (m, n), row g has 1/count[g] on its members (only if count >= 2)
    # For singleton groups, set row to 0 so X is unchanged.
    valid = counts[inv] >= 2
    rows = inv[valid]
    cols = np.where(valid)[0]
    data = 1.0 / counts[inv[valid]].astype(np.float32)
    A = sparse.csr_matrix((data, (rows, cols)), shape=(m, n), dtype=np.float32)
    # Group selector S: (n, m), row i has 1 at inv[i]
    S = sparse.csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), inv)), shape=(n, m), dtype=np.float32)
    # Means per group: (m, d)
    G_means = A @ X
    return (X - S @ G_means).tocsr()


if __name__ == "__main__":
    import pandas as pd, time
    t0 = time.time()
    df = pd.read_csv(r"c:\Users\shesh\Downloads\name-that-llm\train.csv")
    S = extract_stylometry_matrix(df["text"].tolist())
    print(f"Stylometry extracted: shape={S.shape}, n_names={len(FEATURE_NAMES)}, time={time.time()-t0:.2f}s, nan={np.isnan(S).sum()}")
    assert S.shape[1] == len(FEATURE_NAMES), f"Mismatch {S.shape[1]} != {len(FEATURE_NAMES)}"
    t1 = time.time()
    mv = MultiViewTfidf()
    X = mv.fit_transform(df["text"].tolist())
    print(f"MultiViewTfidf extracted: shape={X.shape}, nnz={X.nnz}, time={time.time()-t1:.2f}s")
