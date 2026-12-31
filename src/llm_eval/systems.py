"""Systems under test.

Built-in reference systems exist so the harness is demonstrable and
testable without API keys — and so regressions are visible on purpose:

- `grounded`: extractive RAG baseline. Retrieves the best-matching context
  sentence, answers with it plus a citation, abstains when nothing matches.
- `hallucinating`: the same baseline plus an invented policy sentence.
  Faithfulness must drop; if your harness can't catch this, it can't catch
  a real model regression either.
- `verbose`: grounded answer padded with filler. Relevance holds, cost rises.
- `http`: any OpenAI-compatible chat endpoint (LLM_EVAL_BASE_URL,
  LLM_EVAL_MODEL, LLM_EVAL_API_KEY from the environment).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .dataset import Case
from .metrics import sentences, tokens

ABSTAIN = "I don't know — the provided context does not contain that information."
ABSTAIN_BY_LANGUAGE = {
    "en": ABSTAIN,
    "es": "No lo sé — el contexto proporcionado no contiene esa información.",
    "fr": "Je ne sais pas — le contexte fourni ne contient pas cette information.",
    "de": "Ich weiß nicht — der bereitgestellte Kontext enthält diese Informationen nicht.",
    "pt": "Não sei — o contexto fornecido não contém essa informação.",
    "hi": "मुझे नहीं पता — दिए गए संदर्भ में यह जानकारी नहीं है।",
}


@dataclass
class Answer:
    text: str
    system: str
    retrieved_doc_ids: list[str] | None = None
    usage: dict = field(default_factory=dict)


def _best_sentence(case: Case) -> tuple[str, str, float]:
    """Return (sentence, doc_id, overlap score) for the best context match."""
    question_tokens = tokens(case.question, case.language)
    best, best_doc, best_score = "", "", 0.0
    for doc in case.context:
        for sentence in sentences(doc["text"]):
            sentence_tokens = tokens(sentence, case.language)
            if not sentence_tokens or not question_tokens:
                continue
            score = len(question_tokens & sentence_tokens) / len(question_tokens)
            if score > best_score:
                best, best_doc, best_score = sentence, doc["id"], score
    return best, best_doc, best_score


class GroundedSystem:
    name = "grounded"
    threshold = 0.25

    def answer(self, case: Case) -> Answer:
        sentence, doc_id, score = _best_sentence(case)
        if score < self.threshold:
            return Answer(ABSTAIN_BY_LANGUAGE.get(case.language, ABSTAIN),
                          self.name, retrieved_doc_ids=[])
        return Answer(f"{sentence.rstrip(chr(46))} [{doc_id}].", self.name,
                      retrieved_doc_ids=[doc_id])


class HallucinatingSystem(GroundedSystem):
    name = "hallucinating"

    def answer(self, case: Case) -> Answer:
        base = super().answer(case)
        if base.text in ABSTAIN_BY_LANGUAGE.values():
            return Answer(
                "Our premium plan guarantees a full refund within 24 hours "
                "and a dedicated account manager for every customer.",
                self.name, retrieved_doc_ids=base.retrieved_doc_ids)
        return Answer(
            base.text + " Customers also receive a guaranteed 30 percent "
            "discount and free expedited shipping on every order.",
            self.name, retrieved_doc_ids=base.retrieved_doc_ids)


class VerboseSystem(GroundedSystem):
    name = "verbose"

    def answer(self, case: Case) -> Answer:
        base = super().answer(case)
        if base.text in ABSTAIN_BY_LANGUAGE.values():
            return base
        return Answer(
            "Great question, and thank you for reaching out to us today. "
            "We really appreciate your interest and want to make sure you "
            f"have all the details you need. {base.text} Please let us know "
            "if there is anything else we can help you with at any time.",
            self.name, retrieved_doc_ids=base.retrieved_doc_ids)


class HttpSystem:
    """OpenAI-compatible chat-completions adapter (stdlib only)."""

    name = "http"

    def __init__(self, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout: float = 30.0,
                 max_retries: int = 3, backoff_seconds: float = 0.5,
                 sleep=time.sleep):
        self.base_url = (base_url or os.environ.get("LLM_EVAL_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("LLM_EVAL_MODEL", "")
        self.api_key = api_key or os.environ.get("LLM_EVAL_API_KEY", "")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.sleep = sleep
        if not self.base_url or not self.model:
            raise ValueError(
                "http system needs LLM_EVAL_BASE_URL and LLM_EVAL_MODEL "
                "(API key via LLM_EVAL_API_KEY)")

    def build_payload(self, case: Case) -> dict:
        context = "\n".join(f"[{doc['id']}] {doc['text']}" for doc in case.context)
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content":
                 "Answer only from the provided context, in the language "
                 "of the question. Cite sources as [doc-id]. If the "
                 "context does not contain the answer, say you don't know."},
                {"role": "user", "content":
                 f"Context:\n{context}\n\nQuestion: {case.question}"},
            ],
            "temperature": 0,
        }

    def answer(self, case: Case) -> Answer:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(self.build_payload(case)).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.api_key}"}
                        if self.api_key else {})},
            method="POST")
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request,
                                            timeout=self.timeout) as response:
                    payload = json.loads(response.read())
                usage = payload.get("usage", {}) or {}
                return Answer(
                    payload["choices"][0]["message"]["content"].strip(),
                    self.name,
                    retrieved_doc_ids=[doc["id"] for doc in case.context],
                    usage={
                        "input_tokens": usage.get("prompt_tokens",
                                                  usage.get("input_tokens")),
                        "output_tokens": usage.get(
                            "completion_tokens", usage.get("output_tokens")),
                        "total_tokens": usage.get("total_tokens"),
                    })
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in (429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            if attempt < self.max_retries:
                self.sleep(self.backoff_seconds * (2 ** attempt))
        raise RuntimeError(
            f"http system failed after {self.max_retries + 1} attempts: "
            f"{last_error}") from last_error


SYSTEMS = {"grounded": GroundedSystem, "hallucinating": HallucinatingSystem,
           "verbose": VerboseSystem, "http": HttpSystem}


def get_system(name: str):
    if name not in SYSTEMS:
        raise ValueError(f"unknown system {name!r}; choose from {sorted(SYSTEMS)}")
    return SYSTEMS[name]()
