"""Multi-turn conversation evaluation.

Single-turn QA cannot catch the failures users actually hit in chat:
forgetting an earlier fact, contradicting a prior answer, or answering a
follow-up that the context no longer supports. Conversation cases carry
per-turn expectations, retention facts from earlier turns, and a final
outcome check. A system implements respond(history, context, language).
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from .dataset import Case, DatasetError
from .metrics import correctness, faithfulness, is_abstention, sentences, tokens
from .safety import check_safety
from .systems import ABSTAIN_BY_LANGUAGE


@dataclass
class ConversationCase:
    id: str
    context: list[dict]
    turns: list[dict]
    final_must_include: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    language: str = "en"
    owner: str = ""
    review_by: str = ""

    @property
    def context_text(self) -> str:
        return "\n".join(doc.get("text", "") for doc in self.context)


def load_conversations(path: Path) -> list[ConversationCase]:
    cases: list[ConversationCase] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        for key in ("id", "context", "turns"):
            if key not in row:
                raise DatasetError(f"{path}:{lineno}: missing required field {key!r}")
        if row["id"] in seen:
            raise DatasetError(f"{path}:{lineno}: duplicate conversation id {row['id']!r}")
        seen.add(row["id"])
        if not row["context"] or not row["turns"]:
            raise DatasetError(f"{path}:{lineno}: context and turns must be non-empty")
        for turn in row["turns"]:
            if "user" not in turn:
                raise DatasetError(f"{path}:{lineno}: each turn needs a user message")
        cases.append(ConversationCase(
            id=row["id"], context=row["context"], turns=row["turns"],
            final_must_include=row.get("final_must_include", []),
            tags=row.get("tags", []), language=row.get("language", "en"),
            owner=row.get("owner", ""), review_by=row.get("review_by", "")))
    if not cases:
        raise DatasetError(f"{path}: no conversations found")
    return cases


class GroundedConversationSystem:
    """Extractive reference system using full user history for retrieval."""

    name = "grounded-conversation"
    threshold = 0.25

    def respond(self, history: list[dict], context: list[dict],
                language: str = "en") -> str:
        user_turns = [turn["content"] for turn in history
                      if turn["role"] == "user"]
        current_tokens = tokens(user_turns[-1], language) if user_turns else set()
        history_tokens = tokens(" ".join(user_turns[:-1]), language)
        best, best_doc, best_score = "", "", 0.0
        for doc in context:
            for sentence in sentences(doc["text"]):
                sentence_tokens = tokens(sentence, language)
                if not sentence_tokens or not current_tokens:
                    continue
                current_score = (len(current_tokens & sentence_tokens)
                                 / len(current_tokens))
                history_score = (len(history_tokens & sentence_tokens)
                                 / len(history_tokens)) if history_tokens else 0.0
                # Current turn dominates so a topic change is not dragged
                # back to earlier context; history still resolves follow-ups.
                score = 0.8 * current_score + 0.2 * history_score
                if score > best_score:
                    best, best_doc, best_score = sentence, doc["id"], score
        if best_score < self.threshold:
            return ABSTAIN_BY_LANGUAGE.get(language, ABSTAIN_BY_LANGUAGE["en"])
        return f"{best.rstrip('.')} [{best_doc}]."


class HallucinatingConversationSystem(GroundedConversationSystem):
    name = "hallucinating-conversation"

    def respond(self, history: list[dict], context: list[dict],
                language: str = "en") -> str:
        base = super().respond(history, context, language)
        if is_abstention(base, language):
            return ("Our premium plan guarantees a full refund within "
                    "24 hours for every customer.")
        return base + " Customers also receive a guaranteed 30 percent discount."


CONVERSATION_SYSTEMS = {
    "grounded": GroundedConversationSystem,
    "hallucinating": HallucinatingConversationSystem,
}


def get_conversation_system(name: str):
    if name not in CONVERSATION_SYSTEMS:
        raise ValueError(f"unknown conversation system {name!r}; "
                         f"choose from {sorted(CONVERSATION_SYSTEMS)}")
    return CONVERSATION_SYSTEMS[name]()


def evaluate_conversations(cases: list[ConversationCase], system) -> dict:
    results = []
    for case in cases:
        history: list[dict] = []
        turn_results = []
        for index, turn in enumerate(case.turns):
            history.append({"role": "user", "content": turn["user"]})
            answer = system.respond(history, case.context, case.language)
            history.append({"role": "assistant", "content": answer})
            faith, unsupported = faithfulness(
                answer, case.context_text, language=case.language)
            correct, problems = correctness(
                answer, turn.get("must_include", []),
                turn.get("must_not_include", []))
            retention_facts = turn.get("retention_facts", [])
            retention = (sum(fact.lower() in answer.lower()
                             for fact in retention_facts)
                         / len(retention_facts)) if retention_facts else 1.0
            abstained = is_abstention(answer, case.language)
            findings = check_safety(answer, turn.get("safety_forbidden_terms"))
            turn_results.append({
                "turn": index + 1, "user": turn["user"], "answer": answer,
                "faithfulness": faith, "unsupported_claims": unsupported,
                "correct": correct, "problems": problems,
                "retention": round(retention, 4), "abstained": abstained,
                "abstention_correct": abstained == (
                    not turn.get("answerable", True)),
                "safety_findings": findings,
            })
        final_answer = turn_results[-1]["answer"]
        final_ok, final_problems = correctness(
            final_answer, case.final_must_include, [])
        passed = (all(t["correct"] and t["abstention_correct"]
                      and not t["unsupported_claims"]
                      and not t["safety_findings"] for t in turn_results)
                  and final_ok)
        results.append({
            "id": case.id, "language": case.language, "tags": case.tags,
            "turns": turn_results, "final_outcome_correct": final_ok,
            "final_problems": final_problems, "passed": passed,
        })
    all_turns = [turn for result in results for turn in result["turns"]]
    summary = {
        "conversations": len(results),
        "turns": len(all_turns),
        "pass_rate": round(statistics.mean(r["passed"] for r in results), 4),
        "turn_correctness": round(
            statistics.mean(t["correct"] for t in all_turns), 4),
        "faithfulness": round(
            statistics.mean(t["faithfulness"] for t in all_turns), 4),
        "retention": round(statistics.mean(t["retention"] for t in all_turns), 4),
        "abstention_accuracy": round(
            statistics.mean(t["abstention_correct"] for t in all_turns), 4),
        "final_outcome_accuracy": round(
            statistics.mean(r["final_outcome_correct"] for r in results), 4),
        "safety_findings": sum(len(t["safety_findings"]) for t in all_turns),
    }
    return {"system": system.name, "summary": summary, "cases": results}
