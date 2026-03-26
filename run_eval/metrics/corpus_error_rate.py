"""
Corpus-level WER / CER / MER calculation functions for ASR evaluation.
"""

import re
import string
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import editdistance as ed
import jiwer
from jiwer import cer, wer
import opencc
import regex
from rapidfuzz.distance import Levenshtein as RFLevenshtein
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

# ---------------------------------------------------------------------------
# Module-level singletons (always available)
# ---------------------------------------------------------------------------

PUNCS = "!,.?;:"

converter = opencc.OpenCC("t2s")
english_normalizer = EnglishTextNormalizer()

# ---------------------------------------------------------------------------
# Lazy-loaded singletons (heavy deps, only needed for corpus-level functions)
# ---------------------------------------------------------------------------

_lazy = {}


def _get_lazy(key: str):
    if key not in _lazy:
        if key == "jp_converter":
            import mozcpy
            _lazy[key] = mozcpy.Converter()
        elif key == "en_tn_model":
            from tn.english.normalizer import Normalizer as EnNormalizer
            _lazy[key] = EnNormalizer(overwrite_cache=False)
        elif key == "zh_tn_model":
            from tn.chinese.normalizer import Normalizer as ZhNormalizer
            _lazy[key] = ZhNormalizer(overwrite_cache=False)
        elif key == "ja_tn_model":
            from tn.japanese.normalizer import Normalizer as JaNormalizer
            _lazy[key] = JaNormalizer(overwrite_cache=False)
        elif key == "wer_metric":
            import evaluate
            _lazy[key] = evaluate.load("wer")
        elif key == "cer_metric":
            import evaluate
            _lazy[key] = evaluate.load("cer")
    return _lazy[key]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CorpusScore:
    language: str
    metric: str  # "wer", "cer", or "mer"
    score: float
    n_items: int
    norm_predictions: List[str]
    norm_references: List[str]
    breakdown: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Text normalization helpers
# ---------------------------------------------------------------------------

class BasicMultilingualTextNormalizer:
    """Basic text normalizer for multilingual ASR evaluation."""

    def __init__(self, remove_diacritics: bool = True):
        self._basic_normalizer = BasicTextNormalizer()

    def __call__(self, s: str) -> str:
        s = s.lower()
        s = re.sub(r"[<\[][^>\]]*[>\]]", "", s)
        s = re.sub(r"\(([^)]+?)\)", "", s)
        s = self._basic_normalizer(s).lower()
        s = re.sub(r"[^\w\s]", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s


basic_normalizer = BasicMultilingualTextNormalizer()


def remove_punctuation(text: str) -> str:
    """Remove punctuation from text."""
    translator = str.maketrans("", "", string.punctuation)
    return text.translate(translator)


def normalize_chinese(text: str) -> str:
    """Normalize Chinese text by removing spaces and converting to simplified."""
    text = converter.convert(text)
    text = re.sub(r"\s+", "", text)
    return text


def normalize_text(text: str, language: str) -> str:
    """Normalize text based on language."""
    text = text.lower().strip()
    text = re.sub(r"<\|.*?\|>", " ", text)
    text = re.sub(r"\s+", " ", text)

    if language in ["zh", "yue"]:
        text = normalize_chinese(text)
        text = remove_punctuation(text)
    elif language == "en":
        text = english_normalizer(text)
    else:
        text = remove_punctuation(text)

    return text.strip()


# ---------------------------------------------------------------------------
# Per-sample WER calculators
# ---------------------------------------------------------------------------

def calculate_wer_qwen(gt: str, pred: str, language: str = "en") -> Tuple[float, float]:
    """
    Calculate WER using Qwen2-Audio inspired method.

    Returns:
        Tuple of (distance, reference_length)
    """
    gt = normalize_text(gt, language)
    pred = normalize_text(pred, language)

    if language in ["zh", "yue"]:
        gt_items = list(gt)
        pred_items = list(pred)
    else:
        gt_items = gt.split()
        pred_items = pred.split()

    if len(gt_items) == 0:
        return len(pred_items), 1

    distance = ed.eval(gt_items, pred_items)
    ref_length = len(gt_items)
    return distance, ref_length


def calculate_wer_cv17(gt: str, pred: str, language: str = "en") -> Tuple[float, float]:
    """
    Calculate WER using Common Voice 17 normalization conventions.

    Returns:
        Tuple of (distance, reference_length)
    """
    if language == "en":
        normalizer = english_normalizer
    else:
        normalizer = basic_normalizer

    if "zh" in language:
        normalizer = lambda x, fn=normalizer: converter.convert(fn(x))

    if language in ["yue", "ko", "ja", "th"] or "zh" in language:
        normalizer = lambda x, fn=normalizer: " ".join(fn(x))

    gt = normalizer(str(gt))
    pred = normalizer(str(pred))

    if not gt.strip():
        return len(pred.split()), 1

    result = jiwer.process_words(gt, pred)
    ref_length = len(gt.split())
    distance = result.substitutions + result.deletions + result.insertions
    return distance, ref_length


def calculate_wer_seed_tts(
    gt: str, pred: str, language: str = "en"
) -> Tuple[float, float]:
    """
    Calculate WER using Seed-TTS method.

    Returns:
        Tuple of (distance, reference_length)
    """
    gt = remove_punctuation(gt).replace("  ", " ").strip()
    pred = remove_punctuation(pred).replace("  ", " ").strip()

    if language[-2:] in ["zh", "ja", "ko"]:
        gt = " ".join(list(gt))
        pred = " ".join(list(pred))
    else:
        gt = gt.lower()
        pred = pred.lower()

    if not gt.strip():
        return len(pred.split()), 1

    result = jiwer.process_words(gt, pred)
    ref_length = len(gt.split())
    distance = result.substitutions + result.deletions + result.insertions
    return distance, ref_length


def get_wer_calculator(method: str):
    """Get WER calculation function by method name."""
    calculators = {
        "qwen": calculate_wer_qwen,
        "cv17": calculate_wer_cv17,
        "seed_tts": calculate_wer_seed_tts,
    }
    if method not in calculators:
        raise ValueError(f"Unknown WER method: {method}. Available: {list(calculators.keys())}")
    return calculators[method]


def _bounded_normalized_error(
    ref: str,
    hyp: str,
    char_level: bool,
) -> float:
    """
    Bounded normalized edit distance in [0, 1]:
    - For English: units = words
    - For CJK:     units = characters
    """
    if char_level:
        ref_units = list(ref)
        hyp_units = list(hyp)
    else:
        ref_units = ref.split()
        hyp_units = hyp.split()

    denom = max(len(ref_units), len(hyp_units))
    if denom == 0:
        return 0.0

    dist = RFLevenshtein.distance(ref_units, hyp_units)
    return dist / denom


def calculate_wer_explicit(predictions: str, references: str, language: str):
    """Calculate WER per sample."""
    lang = language.lower()
    # remove all punctuations, including chinese unicode punctuation
    predictions = regex.sub(r"[\p{P}]+", "", predictions).strip()
    references = regex.sub(r"[\p{P}]+", "", references).strip()

    if lang.startswith("en"):
        normalizer = EnglishTextNormalizer()
        norm_refs = normalizer(references)
        norm_hyps = normalizer(predictions)
        return _bounded_normalized_error(norm_refs, norm_hyps, char_level=False), norm_hyps, norm_refs

    elif (
        lang.startswith(("zh", "chi", "cn"))
        or lang.startswith(("ja", "jpn"))
        or lang.startswith(("ko", "kor"))
    ):
        normalizer = BasicTextNormalizer()
        norm_refs = normalizer(references)
        norm_hyps = normalizer(predictions)

        if lang.startswith(("zh", "chi", "cn")):
            norm_refs = converter.convert(norm_refs)
            norm_hyps = converter.convert(norm_hyps)

        return _bounded_normalized_error(norm_refs, norm_hyps, char_level=True), norm_hyps, norm_refs

    else:
        raise RuntimeError(f"Language not supported: {language}")


# ---------------------------------------------------------------------------
# Corpus-level WER / CER
# ---------------------------------------------------------------------------

def _as_list(x: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(x, str):
        return [x]
    return list(x)


def calculate_wer_reproduce_corpus(
    predictions: Union[str, Sequence[str]],
    references: Union[str, Sequence[str]],
    language: str,
    use_jiwer: bool = False,
) -> CorpusScore:
    """
    Compute corpus-level WER/CER (i.e., aggregate over the whole list),
    using the same normalization logic as your per-sample function.

    - English => WER with EnglishTextNormalizer
    - zh/ja/ko => CER with BasicTextNormalizer
      * ja/zh/ko: whitespace removed before CER to avoid spacing artifacts
      * zh: additionally convert to simplified Chinese via `converter.convert()`

    Returns:
        CorpusScore with corpus-level score + normalized strings for audit/debug.
    """
    preds = _as_list(predictions)
    refs = _as_list(references)
    if len(preds) != len(refs):
        raise ValueError(f"predictions and references must have same length: {len(preds)} != {len(refs)}")

    lang = language.lower()

    norm_preds: List[str] = []
    norm_refs: List[str] = []

    def strip_punc(s: str) -> str:
        return regex.sub(r"[\p{P}]+", "", s).strip()

    if lang.startswith("en"):
        normalizer = EnglishTextNormalizer()
        for p, r in zip(preds, refs):
            p2 = normalizer(strip_punc(p))
            r2 = normalizer(strip_punc(r))
            r2 = _get_lazy("en_tn_model").normalize(r2)
            p2 = _get_lazy("en_tn_model").normalize(p2)
            if r2 == "":
                # normalizer removes filler words causing the reference to be empty
                r2 = strip_punc(r)
            assert r2 != ""
            assert r2 is not None
            norm_preds.append(p2)
            norm_refs.append(r2)

        if use_jiwer:
            score = wer(reference=norm_refs, hypothesis=norm_preds)
        else:
            score = _get_lazy("wer_metric").compute(references=norm_refs, predictions=norm_preds)

        return CorpusScore(
            language=language,
            metric="wer",
            score=float(score),
            n_items=len(norm_refs),
            norm_predictions=norm_preds,
            norm_references=norm_refs,
        )

    if lang.startswith(("zh", "chi", "cn", "ja", "jpn", "ko", "kor")):
        normalizer = BasicTextNormalizer()
        for p, r in zip(preds, refs):
            p2 = normalizer(strip_punc(p))
            r2 = normalizer(strip_punc(r))

            if lang.startswith(("zh", "chi", "cn")):
                r2 = converter.convert(r2)
                p2 = converter.convert(p2)
                r2 = _get_lazy("zh_tn_model").normalize(r2)
                p2 = _get_lazy("zh_tn_model").normalize(p2)
            elif lang.startswith(("ja", "jpn")):
                r2 = _get_lazy("jp_converter").convert(r2)
                p2 = _get_lazy("jp_converter").convert(p2)
                r2 = _get_lazy("ja_tn_model").normalize(r2)
                p2 = _get_lazy("ja_tn_model").normalize(p2)

            # remove spaces for CER-style evaluation (avoids FLEURS spacing quirks)
            r2 = r2.replace(" ", "")
            p2 = p2.replace(" ", "")

            norm_preds.append(p2)
            norm_refs.append(r2)

        if use_jiwer:
            score = cer(reference=norm_refs, hypothesis=norm_preds)
        else:
            score = _get_lazy("cer_metric").compute(references=norm_refs, predictions=norm_preds)

        return CorpusScore(
            language=language,
            metric="cer",
            score=score,
            n_items=len(norm_refs),
            norm_predictions=norm_preds,
            norm_references=norm_refs,
        )

    raise RuntimeError(f"Language not supported: {language}")


# ---------------------------------------------------------------------------
# Corpus-level MER (Mixed Error Rate for code-switched ASR)
# ---------------------------------------------------------------------------

def calculate_mer_reproduce_corpus(
    predictions: Union[str, Sequence[str]],
    references: Union[str, Sequence[str]],
    language: str,
    use_jiwer: bool = False,
) -> CorpusScore:
    """
    Compute corpus-level MER (Mixed Error Rate) for code-switched ASR.

    MER is computed as WER over a mixed tokenization:
      - English/Latin runs -> word tokens
      - zh/ja/ko scripts  -> character tokens (each char is a token)

    Additionally returns a simple language/script breakdown:
      - en: word-level WER
      - zh: char-level error rate over Han characters (CER-like)
      - ja: char-level error rate over Hiragana+Katakana (CER-like)
      - ko: char-level error rate over Hangul (CER-like)
      - cjk: char-level error rate over all CJK chars combined (CER-like)

    IMPORTANT LIMITATION (kept simple on purpose):
      - "zh" here means Han script. Japanese Kanji are also Han, so they will
        be counted under "zh" unless you add a more advanced classifier.
    """
    preds = _as_list(predictions)
    refs = _as_list(references)
    if len(preds) != len(refs):
        raise ValueError(f"predictions and references must have same length: {len(preds)} != {len(refs)}")

    def _infer_main_cjk_language(lang_str: str) -> str | None:
        s = lang_str.lower()
        if any(k in s for k in ("ja", "jpn", "japanese")):
            return "ja"
        if any(k in s for k in ("ko", "kor", "korean")):
            return "ko"
        if any(k in s for k in ("zh", "chi", "cn", "chinese")):
            return "zh"
        return None

    lang = language.lower()
    main_cjk = _infer_main_cjk_language(lang)
    han_bucket = main_cjk

    _en_normalizer = EnglishTextNormalizer()
    _basic_normalizer = BasicTextNormalizer()

    PUNC_RE = regex.compile(r"[\p{P}]+")
    HAN_RE = regex.compile(r"[\p{Script=Han}]")
    HIRAGANA_RE = regex.compile(r"[\p{Script=Hiragana}]")
    KATAKANA_RE = regex.compile(r"[\p{Script=Katakana}]")
    HANGUL_RE = regex.compile(r"[\p{Script=Hangul}]")

    def strip_punc(s: str) -> str:
        return PUNC_RE.sub("", s).strip()

    def token_lang(tok: str) -> str:
        if len(tok) == 1:
            if HANGUL_RE.fullmatch(tok):
                return "ko"
            if HIRAGANA_RE.fullmatch(tok) or KATAKANA_RE.fullmatch(tok):
                return "ja"
            if HAN_RE.fullmatch(tok):
                return han_bucket
        return "en"

    def mixed_tokenize(text: str) -> List[str]:
        cleaned = strip_punc(text)
        cleaned = _basic_normalizer(cleaned)

        if cleaned == "":
            return []

        tokens: List[str] = []
        buf: List[str] = []

        def flush_non_cjk_buffer() -> None:
            if not buf:
                return
            raw = "".join(buf)
            buf.clear()

            norm = _en_normalizer(raw)
            if norm == "":
                norm = raw

            for t in norm.split():
                if t:
                    tokens.append(t)

        for ch in cleaned:
            if ch.isspace():
                flush_non_cjk_buffer()
                continue

            if HAN_RE.fullmatch(ch) or HIRAGANA_RE.fullmatch(ch) or KATAKANA_RE.fullmatch(ch) or HANGUL_RE.fullmatch(ch):
                flush_non_cjk_buffer()
                tokens.append(ch)
            else:
                buf.append(ch)

        flush_non_cjk_buffer()
        return tokens

    norm_preds: List[str] = []
    norm_refs: List[str] = []

    ref_tokens_by_lang: Dict[str, List[str]] = {"en": [], "zh": [], "ja": [], "ko": [], "cjk": []}
    hyp_tokens_by_lang: Dict[str, List[str]] = {"en": [], "zh": [], "ja": [], "ko": [], "cjk": []}

    for p, r in zip(preds, refs):
        p_tokens = mixed_tokenize(p)
        r_tokens = mixed_tokenize(r)

        if len(r_tokens) == 0:
            raise ValueError(f"Empty reference after MER normalization. Raw ref={r!r}")

        norm_preds.append(" ".join(p_tokens))
        norm_refs.append(" ".join(r_tokens))

        for t in r_tokens:
            k = token_lang(t)
            ref_tokens_by_lang[k].append(t)
            if k in ("zh", "ja", "ko"):
                ref_tokens_by_lang["cjk"].append(t)

        for t in p_tokens:
            k = token_lang(t)
            hyp_tokens_by_lang[k].append(t)
            if k in ("zh", "ja", "ko"):
                hyp_tokens_by_lang["cjk"].append(t)

        if main_cjk == "ja":
            ref_tokens_by_lang["ja"].extend(ref_tokens_by_lang["zh"])
            hyp_tokens_by_lang["ja"].extend(hyp_tokens_by_lang["zh"])
            ref_tokens_by_lang["zh"].clear()
            hyp_tokens_by_lang["zh"].clear()

    if use_jiwer:
        mer_score = wer(reference=norm_refs, hypothesis=norm_preds)
    else:
        mer_score = _get_lazy("wer_metric").compute(references=norm_refs, predictions=norm_preds)

    def _score_token_stream(ref_toks: List[str], hyp_toks: List[str]) -> float:
        ref_str = " ".join(ref_toks)
        hyp_str = " ".join(hyp_toks)
        if use_jiwer:
            return float(wer(reference=[ref_str], hypothesis=[hyp_str]))
        return float(_get_lazy("wer_metric").compute(references=[ref_str], predictions=[hyp_str]))

    breakdown: Dict[str, Any] = {}
    for k in ("en", "zh", "ja", "ko", "cjk"):
        ref_count = len(ref_tokens_by_lang[k])
        hyp_count = len(hyp_tokens_by_lang[k])

        if ref_count == 0:
            breakdown[k] = {
                "metric": "wer" if k == "en" else "cer",
                "score": None,
                "ref_tokens": 0,
                "hyp_tokens": hyp_count,
            }
            continue

        breakdown[k] = {
            "metric": "wer" if k == "en" else "cer",
            "score": _score_token_stream(ref_tokens_by_lang[k], hyp_tokens_by_lang[k]),
            "ref_tokens": ref_count,
            "hyp_tokens": hyp_count,
        }

    return CorpusScore(
        language=language,
        metric="mer",
        score=float(mer_score),
        n_items=len(norm_refs),
        norm_predictions=norm_preds,
        norm_references=norm_refs,
        breakdown=breakdown,
    )
