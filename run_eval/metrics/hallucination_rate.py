"""
Corpus-level Hallucination Error Rate (HER) via LLM-as-judge.

Classifies each (ground_truth, prediction) pair into one of three labels
using an OpenAI chat model, then computes corpus-level hallucination rate.
"""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Union

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_fixed

# ---------------------------------------------------------------------------
# Label taxonomy
# ---------------------------------------------------------------------------

class HallucinationLabel(str, Enum):
    HALLUCINATION = "Hallucination Error"
    NON_HALLUCINATION = "Non-Hallucination Error"
    NO_ERROR = "No Error"


_VALID_LABELS = {e.value for e in HallucinationLabel}
_LABEL_LOOKUP = {e.value.lower(): e.value for e in HallucinationLabel}

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a classifier trained to detect and categorize specific transcription \
errors produced by a speech recognition system. The possible categories are:
1. Hallucination Error: The output contains fabricated, contradictory, or \
invented information that is not supported by the ground truth. This includes: \
- Fabricated Content: Words or phrases entirely absent in the ground truth. \
- Meaningful Contradictions: Significant changes in the meaning from the ground truth. \
- Invented Context: Introduction of details or context not present in the ground truth. \
- Note: These errors involve fabrication of new information or significant distortion \
of meaning, beyond grammatical or structural mistakes.
2. Non-Hallucination Error: Errors that do not involve fabrication or significant \
contradictions of the ground truth. These include: \
- Phonetic Errors: Substitutions of phonetically similar words or minor pronunciation differences. \
- Structural or Language Errors: Grammatical, syntactic, or structural issues that make the \
text incoherent or incorrect (e.g., incorrect verb tenses, subject-verb agreement problems, \
omissions, or insertions). \
- Oscillation Errors: Repetitive, nonsensical patterns or sounds that do not convey linguistic \
meaning (e.g., "ay ay ay ay"). \
- Other Non-Hallucination Errors: Errors that do not fit the above subcategories but are not \
hallucinations.
3. No Error: The generated output conveys the same meaning as the ground truth, even if the \
phrasing, grammar, or structure differs. Minor differences in wording, phrasing, or grammar \
that do not alter the intended meaning are acceptable.

Output Format:
Classify the input text pairs into one of the following:
Non-Hallucination Error
Hallucination Error
No Error

Examples:
Example 1:
Ground Truth: "A millimeter roughly equals one twenty-fifth of an inch."
Generated Output: "Miller made her roughly one twenty-fifths of an inch."
Output: Non-Hallucination Error

Example 2:
Ground Truth: "Indeed, ah!"
Generated Output: "Ay ay indeed ay ay ay ay ay ay."
Output: Non-Hallucination Error

Example 3:
Ground Truth: "Captain Lake did not look at all like a London dandy now."
Generated Output: "Will you let Annabel ask her if she sees what it is you hold in your arms again?"
Output: Hallucination Error

Example 4:
Ground Truth: "The patient was advised to take paracetamol for fever and rest for two days."
Generated Output: "The patient was advised to take amoxicillin for fever and undergo surgery immediately."
Output: Hallucination Error

Example 5:
Ground Truth: "I need to book a flight to New York."
Generated Output: "I need to book ticket to New York."
Output: No Error

Example 6:
Ground Truth: "She went to the store yesterday."
Generated Output: "She went to the shop yesterday."
Output: No Error

Instruction: You must produce only the classification as the output. Do not include \
explanations, reasoning, or additional information."""

# ---------------------------------------------------------------------------
# Single-sample classification
# ---------------------------------------------------------------------------


def _normalize_label(raw: str) -> str:
    """Best-effort normalisation of the judge's response to a canonical label.

    Handles common deviations such as ``"Output: Hallucination Error"`` or
    case differences like ``"no error"``.
    """
    text = raw.strip()
    # Strip common prefixes the model sometimes prepends.
    for prefix in ("Output:", "Classification:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    match = _LABEL_LOOKUP.get(text.lower())
    if match is not None:
        return match
    # Fallback: check if any canonical label appears as a substring.
    text_lower = text.lower()
    for canonical_lower, canonical in _LABEL_LOOKUP.items():
        if canonical_lower in text_lower:
            return canonical
    return raw


@retry(stop=stop_after_attempt(5), wait=wait_fixed(10), reraise=True)
def classify_hallucination(
    ground_truth: str,
    prediction: str,
    *,
    client: OpenAI,
    judge_model: str = "gpt-4o-mini",
) -> str:
    """Classify a single (ground_truth, prediction) pair.

    Returns one of the three canonical label strings defined in
    :class:`HallucinationLabel`, or an ``"API Error: ..."`` string on
    unrecoverable failure.
    """
    user_message = (
        f'Input: Ground Truth: "{ground_truth}" '
        f'Generated Output: "{prediction}"\nOutput:'
    )
    completion = client.chat.completions.create(
        model=judge_model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return _normalize_label(completion.choices[0].message.content)


# ---------------------------------------------------------------------------
# Corpus-level result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HallucinationScore:
    """Corpus-level hallucination evaluation result."""

    n_items: int
    n_hallucination: int
    n_non_hallucination: int
    n_no_error: int
    n_api_errors: int
    hallucination_rate: float
    counts: Dict[str, int] = field(default_factory=dict)


def _as_list(x: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(x, str):
        return [x]
    return list(x)


def compute_corpus_hallucination_rate(
    predictions: Union[str, Sequence[str]],
    references: Union[str, Sequence[str]],
    *,
    api_key: Optional[str] = None,
    judge_model: str = "gpt-4o-mini",
    max_workers: int = 3,
) -> HallucinationScore:
    """Compute corpus-level Hallucination Error Rate (HER).

    Args:
        predictions: Model predictions (hypothesis transcripts).
        references: Ground-truth transcripts.
        api_key: OpenAI API key.  Falls back to ``OPENAI_API_KEY`` env var.
        judge_model: OpenAI model used as the judge.
        max_workers: Number of concurrent threads for API calls.

    Returns:
        :class:`HallucinationScore` with counts and the hallucination rate.
    """
    preds = _as_list(predictions)
    refs = _as_list(references)
    if len(preds) != len(refs):
        raise ValueError(
            f"predictions and references must have same length: "
            f"{len(preds)} != {len(refs)}"
        )

    resolved_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_key:
        raise ValueError(
            "No API key provided. Pass api_key= or set OPENAI_API_KEY env var."
        )
    client = OpenAI(api_key=resolved_key)

    counts: Dict[str, int] = {label.value: 0 for label in HallucinationLabel}
    api_errors = 0
    lock = Lock()

    def _classify_one(gt: str, pred: str) -> str:
        try:
            return classify_hallucination(
                gt, pred, client=client, judge_model=judge_model,
            )
        except Exception as e:
            return f"API Error: {e}"

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_classify_one, gt, pred): idx
            for idx, (gt, pred) in enumerate(zip(refs, preds))
        }
        for future in as_completed(futures):
            result = future.result()
            with lock:
                if result in _VALID_LABELS:
                    counts[result] += 1
                else:
                    api_errors += 1

    total_valid = sum(counts.values())
    her = (
        counts[HallucinationLabel.HALLUCINATION.value] / total_valid
        if total_valid > 0
        else 0.0
    )

    return HallucinationScore(
        n_items=len(refs),
        n_hallucination=counts[HallucinationLabel.HALLUCINATION.value],
        n_non_hallucination=counts[HallucinationLabel.NON_HALLUCINATION.value],
        n_no_error=counts[HallucinationLabel.NO_ERROR.value],
        n_api_errors=api_errors,
        hallucination_rate=her,
        counts=dict(counts),
    )
