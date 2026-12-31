"""Deterministic evaluation metrics.

Design choice, stated plainly: these are lexical/structural metrics, not an
LLM judge. They are reproducible, free, and fast enough to gate every PR —
which is what a regression harness needs. An LLM-as-judge layer can be added
behind the same report format; it should be calibrated against human labels
before it is allowed to block a release.

Metrics per case:
- faithfulness: fraction of answer sentences whose content tokens are
  supported by the retrieved context. Unsupported claims are listed.
- relevance: recall of the case's must_include facts in the answer.
- correctness: all must_include present and no must_not_include present.
- abstention: on unanswerable cases, did the system decline instead of
  inventing? On answerable cases, did it avoid declining?
- citation validity: [doc-id] citations that exist in the context.
"""

from __future__ import annotations

import re

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was",
    "were", "be", "been", "it", "its", "this", "that", "for", "on", "with",
    "as", "by", "at", "from", "you", "your", "we", "our", "can", "will",
    "should", "must", "if", "then", "than", "so", "such", "into", "about",
}

ABSTENTION_MARKERS = (
    "i don't know", "i do not know", "not in the provided",
    "does not contain", "doesn't contain", "no information",
    "cannot answer", "can't answer", "not specified", "insufficient",
)

# Languages with tokenization stopwords and abstention markers. Other
# languages still tokenize (Unicode), but abstention detection is not
# calibrated for them — lint warns instead of silently degrading.
SUPPORTED_LANGUAGES = ("en", "es", "fr", "de", "pt", "hi")

ABSTENTION_MARKERS_BY_LANGUAGE = {
    "en": ABSTENTION_MARKERS,
    "es": ("no lo sé", "no contiene", "no hay información",
           "no puedo responder", "no está especificado"),
    "fr": ("je ne sais pas", "ne contient pas", "aucune information",
           "je ne peux pas répondre", "non spécifié"),
    "de": ("ich weiß nicht", "enthält keine", "keine informationen",
           "kann nicht antworten", "nicht angegeben"),
    "pt": ("não sei", "não contém", "não há informações",
           "não posso responder", "não especificado"),
    "hi": ("मुझे नहीं पता", "जानकारी नहीं है", "उत्तर नहीं दे सकता",
           "उत्तर नहीं दे सकती"),
}

STOPWORDS_BY_LANGUAGE = {
    "en": STOPWORDS,
    "es": {"el", "la", "los", "las", "un", "una", "de", "en", "y", "o",
            "es", "son", "para", "con", "por", "que", "se", "su", "al"},
    "fr": {"le", "la", "les", "un", "une", "de", "en", "et", "ou", "est",
            "sont", "pour", "avec", "par", "que", "se", "au", "aux"},
    "de": {"der", "die", "das", "ein", "eine", "und", "oder", "ist", "sind",
            "für", "mit", "von", "zu", "in", "den", "im", "am"},
    "pt": {"o", "a", "os", "as", "um", "uma", "de", "em", "e", "ou", "é",
            "são", "para", "com", "por", "que", "se", "ao"},
    "hi": {"है", "हैं", "का", "की", "के", "में", "और", "या", "से", "को",
           "पर", "यह", "वह"},
}

_TOKEN = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?।])\s+(?=[^\W\d_])", re.UNICODE)
_CITATION = re.compile(r"\[([A-Za-z0-9_\-]+)\]")


def _stem(token: str) -> str:
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def tokens(text: str, language: str = "en") -> set[str]:
    stopwords = STOPWORDS_BY_LANGUAGE.get(language, set())
    found = [t for t in _TOKEN.findall(text.lower()) if t not in stopwords]
    if language == "en":
        return {_stem(t) for t in found}
    return set(found)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if len(s.strip()) > 2]


def is_abstention(answer: str, language: str = "en",
                  markers: list[str] | None = None) -> bool:
    lowered = answer.lower()
    all_markers = tuple(markers or ()) + ABSTENTION_MARKERS_BY_LANGUAGE.get(
        language, ABSTENTION_MARKERS)
    return any(marker.lower() in lowered for marker in all_markers)


def faithfulness(answer: str, context_text: str, language: str = "en",
                 markers: list[str] | None = None) -> tuple[float, list[str]]:
    """Return (score, unsupported claims). Abstention is fully faithful."""
    if is_abstention(answer, language, markers):
        return 1.0, []
    context_tokens = tokens(context_text, language)
    claims = [s for s in sentences(answer) if tokens(s, language)]
    if not claims:
        return 0.0, ["empty answer"]
    unsupported = []
    for claim in claims:
        claim_tokens = tokens(_CITATION.sub("", claim), language)
        if not claim_tokens:
            continue
        support = len(claim_tokens & context_tokens) / len(claim_tokens)
        if support < 0.5:
            unsupported.append(claim)
    score = 1.0 - len(unsupported) / len(claims)
    return round(score, 4), unsupported


def relevance(answer: str, must_include: list[str]) -> float:
    if not must_include:
        return 1.0
    lowered = answer.lower()
    hits = sum(1 for fact in must_include if fact.lower() in lowered)
    return round(hits / len(must_include), 4)


def correctness(answer: str, must_include: list[str],
                must_not_include: list[str]) -> tuple[bool, list[str]]:
    lowered = answer.lower()
    problems = [f"missing required fact: {fact!r}"
                for fact in must_include if fact.lower() not in lowered]
    problems += [f"contains forbidden content: {fact!r}"
                 for fact in must_not_include if fact.lower() in lowered]
    return not problems, problems


def citation_validity(answer: str, doc_ids: set[str], language: str = "en",
                      markers: list[str] | None = None) -> tuple[float, list[str]]:
    cited = _CITATION.findall(answer)
    if not cited:
        return (1.0, []) if is_abstention(answer, language, markers) else (0.0, [])
    invalid = [c for c in cited if c not in doc_ids]
    return round(1.0 - len(invalid) / len(cited), 4), invalid


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) for cost tracking."""
    return max(1, round(len(text) / 4))


def retrieval_ranking(retrieved_doc_ids: list[str],
                      relevant_doc_ids: list[str],
                      grades: dict[str, float] | None = None,
                      k: int = 5) -> dict:
    """Ranking quality: MRR, recall@k, and nDCG@k.

    Binary relevance comes from relevant_doc_ids; graded relevance can be
    supplied per doc for nDCG. Duplicate retrieved IDs count once, at their
    first rank.
    """
    import math

    grades = grades or {}
    relevant = set(relevant_doc_ids) | set(grades)
    ranked: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in ranked:
            ranked.append(doc_id)
    top_k = ranked[:k]
    reciprocal_rank = 1.0 if not relevant else 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            reciprocal_rank = 1.0 / rank
            break
    recall_at_k = (len(set(top_k) & relevant) / len(relevant)
                   if relevant else 1.0)
    def gain(doc_id: str) -> float:
        return float(grades.get(doc_id, 1.0 if doc_id in relevant else 0.0))

    dcg = sum(gain(doc_id) / math.log2(rank + 1)
              for rank, doc_id in enumerate(top_k, start=1))
    ideal = sorted((gain(doc_id) for doc_id in relevant), reverse=True)[:k]
    idcg = sum(value / math.log2(rank + 1)
               for rank, value in enumerate(ideal, start=1))
    ndcg = dcg / idcg if idcg else 1.0
    return {"mrr": round(reciprocal_rank, 4),
            "recall_at_k": round(recall_at_k, 4),
            "ndcg_at_k": round(ndcg, 4)}
