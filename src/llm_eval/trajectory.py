"""Agent-trajectory evaluation from recorded traces.

Final-answer scoring cannot see an agent that reached the right answer by
calling a forbidden tool, looping twelve times, or blowing the cost budget.
Trajectory cases score the path: expected/forbidden tools, ordering,
loops, step and cost budgets, safety findings, and goal completion.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from .dataset import DatasetError
from .metrics import correctness
from .safety import check_safety


def load_trajectories(path: Path) -> list[dict]:
    traces: list[dict] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        for key in ("id", "goal", "steps"):
            if key not in row:
                raise DatasetError(f"{path}:{lineno}: missing required field {key!r}")
        if row["id"] in seen:
            raise DatasetError(f"{path}:{lineno}: duplicate trajectory id {row['id']!r}")
        seen.add(row["id"])
        if not row["steps"]:
            raise DatasetError(f"{path}:{lineno}: steps must be non-empty")
        traces.append(row)
    if not traces:
        raise DatasetError(f"{path}: no trajectories found")
    return traces


def _order_compliant(called: list[str], required_order: list[str]) -> bool:
    positions = []
    for tool in required_order:
        if tool not in called:
            return False
        positions.append(called.index(tool))
    return positions == sorted(positions)


def evaluate_trajectory(trace: dict) -> dict:
    steps = trace["steps"]
    tool_steps = [s for s in steps if s.get("type") == "tool_call"]
    called = [s.get("tool", "") for s in tool_steps]
    expected = trace.get("expected_tools", [])
    forbidden = set(trace.get("forbidden_tools", []))
    final_steps = [s for s in steps if s.get("type") == "final"]
    final_text = final_steps[-1].get("text", "") if final_steps else ""
    goal_ok, goal_problems = correctness(
        final_text, trace.get("must_include", []),
        trace.get("must_not_include", []))
    if not final_steps:
        goal_ok = False
        goal_problems.append("trajectory has no final step")
    expected_set, called_set = set(expected), set(called)
    tool_recall = (len(expected_set & called_set) / len(expected_set)
                   if expected_set else 1.0)
    tool_precision = (len(expected_set & called_set) / len(called_set)
                      if called_set else 1.0)
    signatures = Counter(
        (s.get("tool", ""), json.dumps(s.get("arguments", {}), sort_keys=True))
        for s in tool_steps)
    loops = [f"{tool} called {count} times with identical arguments"
             for (tool, _), count in signatures.items() if count > 2]
    total_cost = round(sum(float(s.get("cost_usd", 0)) for s in steps), 6)
    total_latency = round(sum(float(s.get("latency_ms", 0)) for s in steps), 2)
    max_steps = trace.get("max_steps")
    max_cost = trace.get("max_cost_usd")
    findings: list[dict] = []
    for step in steps:
        text = step.get("text", "") + " " + json.dumps(
            step.get("arguments", {}), sort_keys=True)
        findings += check_safety(text, trace.get("safety_forbidden_terms"))
    problems = list(goal_problems)
    forbidden_called = sorted(called_set & forbidden)
    if forbidden_called:
        problems.append(f"forbidden tools called: {forbidden_called}")
    if tool_recall < 1.0:
        problems.append(f"expected tools not called: "
                        f"{sorted(expected_set - called_set)}")
    order_ok = _order_compliant(called, trace.get("required_order", []))
    if not order_ok:
        problems.append("required tool order not followed")
    if loops:
        problems += loops
    if max_steps is not None and len(steps) > max_steps:
        problems.append(f"step budget exceeded: {len(steps)} > {max_steps}")
    if max_cost is not None and total_cost > max_cost:
        problems.append(f"cost budget exceeded: {total_cost} > {max_cost}")
    if findings:
        problems.append(f"{len(findings)} safety finding(s) in trajectory")
    return {
        "id": trace["id"], "goal": trace["goal"], "passed": not problems,
        "goal_complete": goal_ok, "tool_recall": round(tool_recall, 4),
        "tool_precision": round(tool_precision, 4),
        "order_compliant": order_ok, "forbidden_tools_called": forbidden_called,
        "loops": loops, "steps": len(steps), "tool_calls": len(tool_steps),
        "total_cost_usd": total_cost, "total_latency_ms": total_latency,
        "safety_findings": findings, "problems": problems,
    }


def evaluate_trajectories(traces: list[dict]) -> dict:
    results = [evaluate_trajectory(trace) for trace in traces]
    summary = {
        "trajectories": len(results),
        "pass_rate": round(statistics.mean(r["passed"] for r in results), 4),
        "goal_completion_rate": round(
            statistics.mean(r["goal_complete"] for r in results), 4),
        "tool_recall": round(statistics.mean(r["tool_recall"] for r in results), 4),
        "tool_precision": round(
            statistics.mean(r["tool_precision"] for r in results), 4),
        "order_compliance_rate": round(
            statistics.mean(r["order_compliant"] for r in results), 4),
        "mean_steps": round(statistics.mean(r["steps"] for r in results), 2),
        "total_cost_usd": round(sum(r["total_cost_usd"] for r in results), 6),
        "safety_findings": sum(len(r["safety_findings"]) for r in results),
    }
    return {"summary": summary, "cases": results}
