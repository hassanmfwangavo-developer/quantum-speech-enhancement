"""Speech-quality and ASR metrics for 8 kHz telephone audio."""
from __future__ import annotations

import re
import unicodedata

import numpy as np

SR = 8000


# --------------------------------------------------------------------------- signal metrics
def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    """Scale-invariant SDR in dB (higher is better)."""
    ref = ref.astype(np.float64) - ref.mean()
    est = est.astype(np.float64) - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return float(10 * np.log10((np.dot(t, t) + 1e-12) / (np.dot(est - t, est - t) + 1e-12)))


def pesq_nb(ref: np.ndarray, est: np.ndarray, sr: int = SR) -> float:
    """Narrow-band PESQ (P.862, MOS-LQO ~1.0-4.5). NaN if PESQ can't score the clip
    (e.g. no speech detected)."""
    from pesq import pesq

    try:
        return float(pesq(sr, ref.astype(np.float32), est.astype(np.float32), "nb"))
    except Exception:
        return float("nan")


def stoi(ref: np.ndarray, est: np.ndarray, sr: int = SR) -> float:
    """Short-time objective intelligibility (0-1)."""
    from pystoi import stoi as _stoi

    try:
        return float(_stoi(ref, est, sr, extended=False))
    except Exception:
        return float("nan")


def output_lag(x: np.ndarray, y: np.ndarray, max_lag: int = 400) -> int:
    """Samples by which output y lags input x (cross-correlation peak within ±max_lag).
    A well-behaved system returns ~0; a model that learned/kept a delay shows it here."""
    n = len(x)
    if n < 4 * max_lag or not np.any(x) or not np.any(y):
        return 0
    L = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(y, L) * np.conj(np.fft.rfft(x, L)), L)
    c = np.concatenate([c[-max_lag:], c[: max_lag + 1]])
    return int(np.argmax(c)) - max_lag


# --------------------------------------------------------------------------- text
_PUNCT = re.compile(r"[^\w\s']|_", re.UNICODE)


def normalize_text(s: str) -> str:
    """Lowercase, NFKC, punctuation -> space, collapse spaces. Keeps apostrophes
    inside words (Swahili: ng'ombe)."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = s.replace("’", "'").replace("`", "'")
    s = _PUNCT.sub(" ", s)
    s = re.sub(r"(^|\s)'+|'+(\s|$)", " ", s)
    return " ".join(s.split())


def edit_distance(ref: list, hyp: list) -> int:
    """Levenshtein distance (substitutions + deletions + insertions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def word_errors(ref: str, hyp: str) -> tuple[int, int]:
    """(errors, reference word count) after normalisation. Sum these over a corpus
    and divide: corpus WER, not the mean of per-clip WERs."""
    r, h = normalize_text(ref).split(), normalize_text(hyp).split()
    return edit_distance(r, h), len(r)


def char_errors(ref: str, hyp: str) -> tuple[int, int]:
    r, h = normalize_text(ref).replace(" ", ""), normalize_text(hyp).replace(" ", "")
    return edit_distance(list(r), list(h)), len(r)


# --------------------------------------------------------------------------- key details
def parse_keywords(field: str) -> list[list[str]]:
    """'Juma/juma | 5000/elfu tano | Kariakoo' -> [['juma','juma'], ['5000','elfu tano'], ['kariakoo']].
    `|` separates key details, `/` separates accepted spellings of one detail."""
    out = []
    for kw in (field or "").split("|"):
        alts = [normalize_text(a) for a in kw.split("/") if normalize_text(a)]
        if alts:
            out.append(alts)
    return out


def keyword_hits(keywords: list[list[str]], hyp: str) -> int:
    """Number of key details whose (any) spelling appears as a whole-word sequence in hyp."""
    h = f" {normalize_text(hyp)} "
    return sum(any(f" {alt} " in h for alt in alts) for alts in keywords)
