"""Judge layer and calibration against human labels.

A judge (lexical or LLM) must earn the right to block a release. This
module measures agreement with human faithfulness labels — accuracy,
precision/recall for the unfaithful class, and Cohen's kappa — on a
labeled calibration set that deliberately includes the cases lexical
metrics are known to miss: negation, numeric swaps, correct paraphrases.

Promotion rule of thumb encoded in `calibrate`: kappa >= 0.6 and
unfaithful recall >= 0.8 before a judge may gate; below that it stays
advisory. Teams should set their own bar — the point is that the bar
exists and is measured.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .metrics import faithfulness


@dataclass
class Judgment:
    faithful: bool
    score: float
    reason: str = ""


class LexicalJudge:
    """The deterministic faithfulness metric, judged as a classifier."""

    name = "lexical"

    def judge(self, context: str, answer: str) -> Judgment:
        score, unsupported = faithfulness(answer, context)
        return Judgment(faithful=score >= 0.999, score=score,
                        reason="; ".join(unsupported))


class HttpJudge:
    """LLM-as-judge over any OpenAI-compatible endpoint.

    Configured by LLM_EVAL_JUDGE_BASE_URL / LLM_EVAL_JUDGE_MODEL /
    LLM_EVAL_JUDGE_API_KEY (falls back to the LLM_EVAL_* system settings).
    """

    name = "http-judge"
    prompt_version = "judge-v1"

    def __init__(self, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout: float = 30.0):
        self.base_url = (base_url or os.environ.get("LLM_EVAL_JUDGE_BASE_URL")
                         or os.environ.get("LLM_EVAL_BASE_URL", "")).rstrip("/")
        self.model = (model or os.environ.get("LLM_EVAL_JUDGE_MODEL")
                      or os.environ.get("LLM_EVAL_MODEL", ""))
        self.api_key = (api_key or os.environ.get("LLM_EVAL_JUDGE_API_KEY")
                        or os.environ.get("LLM_EVAL_API_KEY", ""))
        self.timeout = timeout
        if not self.base_url or not self.model:
            raise ValueError(
                "http judge needs LLM_EVAL_JUDGE_BASE_URL and "
                "LLM_EVAL_JUDGE_MODEL (or the LLM_EVAL_* equivalents)")

    def build_payload(self, context: str, answer: str) -> dict:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content":
                 "You judge whether an answer is faithful to the provided "
                 "context: every claim must be supported, with no negation, "
                 "numeric, or entity changes. Reply with JSON only: "
                 '{"faithful": true|false, "score": 0.0-1.0, '
                 '"reason": "short"}'},
                {"role": "user", "content":
                 f"Context:\n{context}\n\nAnswer:\n{answer}"},
            ],
            "temperature": 0,
        }

    @staticmethod
    def parse_judgment(content: str) -> Judgment:
        start, end = content.find("{"), content.rfind("}")
        if start < 0 or end < start:
            raise ValueError(f"judge did not return JSON: {content[:120]!r}")
        data = json.loads(content[start:end + 1])
        return Judgment(faithful=bool(data["faithful"]),
                        score=float(data.get("score", 1.0 if data["faithful"] else 0.0)),
                        reason=str(data.get("reason", "")))

    def judge(self, context: str, answer: str) -> Judgment:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(self.build_payload(context, answer)).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.api_key}"}
                        if self.api_key else {})},
            method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read())
        return self.parse_judgment(
            payload["choices"][0]["message"]["content"])


JUDGES = {"lexical": LexicalJudge, "http": HttpJudge}


def get_judge(name: str):
    if name not in JUDGES:
        raise ValueError(f"unknown judge {name!r}; choose from {sorted(JUDGES)}")
    return JUDGES[name]()


def load_calibration(path: Path) -> list[dict]:
    rows = []
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ("id", "context", "answer", "human_faithful"):
            if key not in row:
                raise ValueError(f"{path}:{lineno}: missing {key!r}")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no calibration rows")
    return rows


def calibrate(judge, rows: list[dict]) -> dict:
    tp = fp = fn = tn = 0  # positive class = unfaithful (the catch)
    disagreements = []
    for row in rows:
        judgment = judge.judge(row["context"], row["answer"])
        human_unfaithful = not row["human_faithful"]
        judge_unfaithful = not judgment.faithful
        if judge_unfaithful and human_unfaithful:
            tp += 1
        elif judge_unfaithful:
            fp += 1
            disagreements.append({"id": row["id"], "kind": "false_block",
                                  "answer": row["answer"]})
        elif human_unfaithful:
            fn += 1
            disagreements.append({"id": row["id"], "kind": "false_pass",
                                  "answer": row["answer"]})
        else:
            tn += 1
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    # Cohen's kappa
    p_judge_pos = (tp + fp) / total
    p_human_pos = (tp + fn) / total
    expected = p_judge_pos * p_human_pos + (1 - p_judge_pos) * (1 - p_human_pos)
    kappa = (accuracy - expected) / (1 - expected) if expected < 1 else 1.0
    return {
        "judge": judge.name,
        "cases": total,
        "accuracy": round(accuracy, 4),
        "unfaithful_precision": round(precision, 4),
        "unfaithful_recall": round(recall, 4),
        "cohens_kappa": round(kappa, 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "disagreements": disagreements,
        "promotion_ready": kappa >= 0.6 and recall >= 0.8,
    }
