"""Tests for the LLM eval harness."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_eval.cli import main
from llm_eval.dataset import (Case, DatasetError, dataset_fingerprint,
                              load_dataset)
from llm_eval.metrics import (citation_validity, correctness, faithfulness,
                              is_abstention, relevance, sentences)
from llm_eval.runner import bootstrap_ci, compare, run_eval
from llm_eval.systems import HttpSystem, get_system

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "examples" / "support_qa.jsonl"


def make_case(**overrides):
    base = dict(id="t-1", question="How long does certification take?",
                context=[{"id": "doc-cert",
                          "text": "Certification takes 2 business days."}],
                must_include=["2 business days"], answerable=True)
    return Case(**{**base, **overrides})


class TestDataset(unittest.TestCase):
    def test_example_dataset_loads(self):
        cases = load_dataset(DATASET)
        self.assertEqual(len(cases), 24)
        self.assertEqual(sum(not c.answerable for c in cases), 4)

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            row = json.dumps({"id": "x", "question": "q",
                              "context": [{"id": "d", "text": "t"}]})
            path.write_text(row + "\n" + row + "\n")
            with self.assertRaises(DatasetError):
                load_dataset(path)

    def test_missing_field_and_bad_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            path.write_text('{"id": "x"}\n')
            with self.assertRaises(DatasetError):
                load_dataset(path)
            path.write_text("not json\n")
            with self.assertRaises(DatasetError):
                load_dataset(path)


class TestMetrics(unittest.TestCase):
    def test_faithful_answer_scores_one(self):
        score, unsupported = faithfulness(
            "Certification takes 2 business days [doc-cert].",
            "Certification takes 2 business days after review.")
        self.assertEqual(score, 1.0)
        self.assertEqual(unsupported, [])

    def test_invented_claim_is_unsupported(self):
        score, unsupported = faithfulness(
            "Certification takes 2 business days. "
            "Customers receive a guaranteed 30 percent discount.",
            "Certification takes 2 business days after review.")
        self.assertEqual(score, 0.5)
        self.assertEqual(len(unsupported), 1)

    def test_abstention_is_faithful(self):
        score, _ = faithfulness("I don't know.", "anything")
        self.assertEqual(score, 1.0)
        self.assertTrue(is_abstention("The context does not contain that."))

    def test_sentence_split_keeps_decimals(self):
        self.assertEqual(
            sentences("Uptime is 99.9 percent monthly. Fees are zero."),
            ["Uptime is 99.9 percent monthly.", "Fees are zero."])

    def test_relevance_and_correctness(self):
        self.assertEqual(relevance("takes 2 business days", ["2 business days", "free"]), 0.5)
        ok, problems = correctness("instant and free", ["2 days"], ["instant"])
        self.assertFalse(ok)
        self.assertEqual(len(problems), 2)

    def test_citation_validity(self):
        self.assertEqual(citation_validity("see [doc-cert].", {"doc-cert"}), (1.0, []))
        score, invalid = citation_validity("see [doc-fake].", {"doc-cert"})
        self.assertEqual((score, invalid), (0.0, ["doc-fake"]))
        self.assertEqual(citation_validity("I don't know.", {"doc-cert"}), (1.0, []))


class TestSystems(unittest.TestCase):
    def test_grounded_answers_with_citation(self):
        answer = get_system("grounded").answer(make_case())
        self.assertIn("2 business days", answer.text)
        self.assertIn("[doc-cert]", answer.text)

    def test_grounded_abstains_when_unanswerable(self):
        case = make_case(question="What is the CEO's home address?",
                         answerable=False, must_include=[])
        self.assertTrue(is_abstention(get_system("grounded").answer(case).text))

    def test_hallucinating_system_invents(self):
        case = make_case(question="What discount do we get?", answerable=False,
                         must_include=[])
        answer = get_system("hallucinating").answer(case)
        self.assertFalse(is_abstention(answer.text))

    def test_unknown_system_rejected(self):
        with self.assertRaises(ValueError):
            get_system("nope")

    def test_http_payload_and_mocked_call(self):
        system = HttpSystem(base_url="https://example.invalid/v1",
                            model="test-model", api_key="k")
        payload = system.build_payload(make_case())
        self.assertEqual(payload["model"], "test-model")
        self.assertIn("[doc-cert]", payload["messages"][1]["content"])
        fake = json.dumps({"choices": [{"message": {"content": "2 business days [doc-cert]."}}]}).encode()

        class FakeResponse:
            def read(self):
                return fake
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        with patch("llm_eval.systems.urllib.request.urlopen",
                   return_value=FakeResponse()):
            self.assertIn("2 business days", system.answer(make_case()).text)

    def test_http_requires_configuration(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                HttpSystem()


class TestRunnerAndGate(unittest.TestCase):
    def setUp(self):
        self.cases = load_dataset(DATASET)

    def test_grounded_baseline_is_perfect(self):
        report = run_eval(self.cases, get_system("grounded"), "support_qa")
        for metric in ("faithfulness", "relevance", "correctness",
                       "abstention_accuracy", "citation_validity"):
            self.assertEqual(report.summary[metric], 1.0, metric)
        self.assertEqual(report.summary["hallucination_rate"], 0.0)

    def test_hallucinating_candidate_fails_gate(self):
        baseline = run_eval(self.cases, get_system("grounded")).to_dict()
        candidate = run_eval(self.cases, get_system("hallucinating")).to_dict()
        passed, failures, warnings = compare(baseline, candidate)
        self.assertFalse(passed)
        self.assertTrue(any("faithfulness" in f for f in failures))
        self.assertTrue(any("hallucination_rate" in f for f in failures))

    def test_identical_candidate_passes_gate(self):
        report = run_eval(self.cases, get_system("grounded")).to_dict()
        passed, failures, warnings = compare(report, report)
        self.assertTrue(passed, failures)

    def test_verbose_costs_more_tokens(self):
        grounded = run_eval(self.cases, get_system("grounded"),
                            cost_per_1k_tokens=1.0)
        verbose = run_eval(self.cases, get_system("verbose"),
                           cost_per_1k_tokens=1.0)
        self.assertGreater(verbose.summary["mean_output_tokens"],
                           grounded.summary["mean_output_tokens"])
        self.assertGreater(verbose.summary["estimated_cost_usd"],
                           grounded.summary["estimated_cost_usd"])

    def test_markdown_report_lists_failures(self):
        report = run_eval(self.cases, get_system("hallucinating"))
        markdown = report.to_markdown()
        self.assertIn("Failing cases", markdown)
        self.assertIn("unsupported claim", markdown)


class TestCli(unittest.TestCase):
    def test_run_and_compare_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, cand = Path(tmp) / "base.json", Path(tmp) / "cand.json"
            self.assertEqual(main(["run", "--dataset", str(DATASET),
                                   "--system", "grounded",
                                   "--out", str(base)]), 0)
            self.assertEqual(main(["run", "--dataset", str(DATASET),
                                   "--system", "hallucinating",
                                   "--out", str(cand)]), 0)
            self.assertEqual(main(["compare", "--baseline", str(base),
                                   "--candidate", str(cand)]), 1)
            self.assertEqual(main(["compare", "--baseline", str(base),
                                   "--candidate", str(base)]), 0)

    def test_list_systems(self):
        self.assertEqual(main(["list-systems"]), 0)

    def test_missing_dataset_is_clean_error(self):
        self.assertEqual(main(["run", "--dataset", "/nope.jsonl"]), 2)


if __name__ == "__main__":
    unittest.main()


class TestP0Hardening(unittest.TestCase):
    def setUp(self):
        self.cases = load_dataset(DATASET)

    def test_dataset_fingerprint_stable_and_sensitive(self):
        first = dataset_fingerprint(self.cases)
        self.assertEqual(first, dataset_fingerprint(load_dataset(DATASET)))
        changed = load_dataset(DATASET)
        changed[0].question = "A different question?"
        self.assertNotEqual(first, dataset_fingerprint(changed))

    def test_report_binds_dataset_hash_and_slices(self):
        report = run_eval(self.cases, get_system("grounded"))
        self.assertEqual(report.dataset_sha256,
                         dataset_fingerprint(self.cases))
        self.assertEqual(report.summary["slices"]["abstention"]["cases"], 4)
        self.assertIn("Slices by tag", report.to_markdown())
        self.assertEqual(report.summary["context_precision"], 1.0)
        self.assertEqual(report.summary["context_recall"], 1.0)

    def test_compare_refuses_different_dataset(self):
        baseline = run_eval(self.cases, get_system("grounded")).to_dict()
        candidate = dict(baseline, dataset_sha256="0" * 64)
        passed, failures, _ = compare(baseline, candidate)
        self.assertFalse(passed)
        self.assertIn("dataset mismatch", failures[0])
        passed, _, warnings = compare(baseline, candidate,
                                      allow_different_dataset=True)
        self.assertTrue(passed)
        self.assertIn("dataset mismatch", warnings[0])

    def test_bootstrap_ci_deterministic(self):
        diffs = [-0.5] * 20 + [0.0] * 4
        self.assertEqual(bootstrap_ci(diffs), bootstrap_ci(diffs))
        low, high = bootstrap_ci(diffs)
        self.assertLess(high, 0)
        low, high = bootstrap_ci([0.0] * 10)
        self.assertEqual((low, high), (0.0, 0.0))

    def test_insignificant_regression_warns_not_fails(self):
        baseline = run_eval(self.cases, get_system("grounded")).to_dict()
        candidate = run_eval(self.cases, get_system("hallucinating")).to_dict()
        _, failures, warnings = compare(baseline, candidate)
        self.assertTrue(any("correctness" in w for w in warnings))
        self.assertTrue(any("faithfulness" in f for f in failures))

    def test_workers_preserve_order_and_results(self):
        serial = run_eval(self.cases, get_system("grounded"))
        parallel = run_eval(self.cases, get_system("grounded"), workers=4)
        self.assertEqual([c.id for c in serial.cases],
                         [c.id for c in parallel.cases])
        self.assertEqual(serial.summary["faithfulness"],
                         parallel.summary["faithfulness"])

    def test_http_retries_on_503_then_succeeds(self):
        import urllib.error
        system = HttpSystem(base_url="https://example.invalid/v1",
                            model="m", sleep=lambda _: None)
        fake = json.dumps({"choices": [{"message": {
            "content": "2 business days [doc-cert]."}}]}).encode()

        class FakeResponse:
            def read(self):
                return fake
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        attempts = {"n": 0}

        def flaky(request, timeout=None):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise urllib.error.HTTPError(
                    request.full_url, 503, "unavailable", {}, None)
            return FakeResponse()

        with patch("llm_eval.systems.urllib.request.urlopen", side_effect=flaky):
            answer = system.answer(make_case())
        self.assertEqual(attempts["n"], 3)
        self.assertEqual(answer.retrieved_doc_ids, ["doc-cert"])

    def test_http_does_not_retry_client_errors(self):
        import urllib.error
        system = HttpSystem(base_url="https://example.invalid/v1",
                            model="m", sleep=lambda _: None)

        def bad_request(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, 400, "bad request", {}, None)

        with patch("llm_eval.systems.urllib.request.urlopen",
                   side_effect=bad_request):
            with self.assertRaises(urllib.error.HTTPError):
                system.answer(make_case())


class TestP1Lite(unittest.TestCase):
    def test_lexical_judge_calibration_is_advisory_only(self):
        from llm_eval.judge import calibrate, get_judge, load_calibration
        rows = load_calibration(ROOT / "examples" / "judge_calibration.jsonl")
        result = calibrate(get_judge("lexical"), rows)
        self.assertEqual(result["cases"], 20)
        self.assertFalse(result["promotion_ready"])
        self.assertLess(result["unfaithful_recall"], 0.8)
        kinds = {d["kind"] for d in result["disagreements"]}
        self.assertIn("false_pass", kinds)  # negation/numeric swaps slip past

    def test_perfect_judge_is_promotion_ready(self):
        from llm_eval.judge import Judgment, calibrate, load_calibration
        rows = load_calibration(ROOT / "examples" / "judge_calibration.jsonl")
        labels = {(r["context"], r["answer"]): r["human_faithful"] for r in rows}

        class OracleJudge:
            name = "oracle"
            def judge(self, context, answer):
                faithful = labels[(context, answer)]
                return Judgment(faithful=faithful,
                                score=1.0 if faithful else 0.0)

        result = calibrate(OracleJudge(), rows)
        self.assertEqual(result["cohens_kappa"], 1.0)
        self.assertTrue(result["promotion_ready"])

    def test_http_judge_parses_json(self):
        from llm_eval.judge import HttpJudge
        judgment = HttpJudge.parse_judgment(
            'Here is my verdict: {"faithful": false, "score": 0.2, '
            '"reason": "numeric swap"}')
        self.assertFalse(judgment.faithful)
        self.assertEqual(judgment.reason, "numeric swap")
        with self.assertRaises(ValueError):
            HttpJudge.parse_judgment("no json here")

    def test_run_provenance_recorded(self):
        cases = load_dataset(DATASET)
        report = run_eval(cases, get_system("grounded"),
                          provenance={"model": "extractive-v1",
                                      "prompt_version": "v3"})
        self.assertEqual(report.provenance["model"], "extractive-v1")
        self.assertEqual(report.provenance["prompt_version"], "v3")
        self.assertIn("harness_version", report.provenance)
        self.assertEqual(report.to_dict()["provenance"]["system"], "grounded")

    def test_lint_clean_example_passes(self):
        from llm_eval.lint import lint_dataset
        result = lint_dataset(load_dataset(DATASET))
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["warnings"], [])

    def test_lint_catches_pii_and_stale(self):
        from datetime import date

        from llm_eval.lint import lint_dataset
        case = make_case(
            question="Email me at jane.doe@example.com about certification?",
            owner="", review_by="2020-01-01", tags=[])
        result = lint_dataset([case], today=date(2026, 12, 31))
        self.assertFalse(result["passed"])
        self.assertTrue(any("email" in e for e in result["errors"]))
        self.assertTrue(any("stale" in w for w in result["warnings"]))

    def test_calibrate_and_lint_cli(self):
        self.assertEqual(main(["calibrate", "--dataset",
                               str(ROOT / "examples" / "judge_calibration.jsonl")]), 0)
        self.assertEqual(main(["lint", "--dataset", str(DATASET)]), 0)


class TestP1Coverage(unittest.TestCase):
    def test_http_judge_mocked_call_and_config_error(self):
        from llm_eval.judge import HttpJudge, get_judge
        judge = HttpJudge(base_url="https://example.invalid/v1", model="jm")
        payload = judge.build_payload("ctx", "ans")
        self.assertIn("faithful", payload["messages"][0]["content"])
        fake = json.dumps({"choices": [{"message": {"content":
            '{"faithful": true, "score": 0.95, "reason": "supported"}'}}]}).encode()

        class FakeResponse:
            def read(self):
                return fake
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        with patch("llm_eval.judge.urllib.request.urlopen",
                   return_value=FakeResponse()):
            self.assertTrue(judge.judge("ctx", "ans").faithful)
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                HttpJudge()
        with self.assertRaises(ValueError):
            get_judge("nope")

    def test_calibration_loader_validation(self):
        from llm_eval.judge import load_calibration
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.jsonl"
            path.write_text('{"id": "x"}\n')
            with self.assertRaises(ValueError):
                load_calibration(path)
            path.write_text("\n")
            with self.assertRaises(ValueError):
                load_calibration(path)

    def test_lint_warning_branches(self):
        from llm_eval.lint import lint_dataset
        dup = make_case(id="t-2")
        weird = make_case(
            id="t-3", question="Unrelated question about pricing tiers?",
            must_include=["not in context fact"], relevant_doc_ids=["doc-ghost"],
            review_by="not-a-date")
        result = lint_dataset([make_case(), dup, weird])
        self.assertFalse(result["passed"])
        joined = " ".join(result["errors"] + result["warnings"])
        for fragment in ("duplicate question", "appears nowhere",
                         "not in context", "not an ISO date"):
            self.assertIn(fragment, joined)


class TestP2PlatformCore(unittest.TestCase):
    def setUp(self):
        self.cases = load_dataset(DATASET)
        self.report = run_eval(
            self.cases, get_system("grounded"),
            provenance={"team": "support", "environment": "ci",
                        "model": "extractive-v1",
                        "prompt_version": "v1"}).to_dict()

    def test_trend_store_ingest_idempotent_and_query(self):
        from llm_eval.store import ingest_report, query_trends
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "evals.db"
            run_id, inserted = ingest_report(db, self.report)
            self.assertTrue(inserted)
            again_id, inserted_again = ingest_report(db, self.report)
            self.assertEqual(run_id, again_id)
            self.assertFalse(inserted_again)
            candidate = run_eval(self.cases, get_system("hallucinating"),
                                 provenance={"team": "support",
                                             "environment": "ci"}).to_dict()
            candidate["created_at"] = "2999-01-01T00:00:00+00:00"
            ingest_report(db, candidate)
            rows = query_trends(db, metric="faithfulness", team="support",
                                environment="ci")
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[-1]["system"], "hallucinating")
            self.assertLess(rows[-1]["value"], rows[0]["value"])
            with self.assertRaises(ValueError):
                ingest_report(db, {"system": "x"})

    def test_exports(self):
        from llm_eval.exporters import export_report, export_trends
        self.assertIn('"faithfulness": 1.0',
                      export_report(self.report, "jsonl"))
        self.assertIn("dataset_sha256", export_report(self.report, "csv"))
        tracker = json.loads(export_report(self.report, "tracker-json"))
        self.assertEqual(tracker["metrics"]["faithfulness"], 1.0)
        self.assertEqual(tracker["params"]["team"], "support")
        junit = export_report(self.report, "junit")
        self.assertIn('tests="24"', junit)
        self.assertIn('failures="0"', junit)
        bad = run_eval(self.cases, get_system("hallucinating")).to_dict()
        self.assertNotIn('failures="0"', export_report(bad, "junit"))
        rows = [{"created_at": "2026-01-01", "system": "grounded",
                 "model": "m", "prompt_version": "v1",
                 "metric": "faithfulness", "value": 1.0}]
        self.assertIn("| grounded |", export_trends(rows, "markdown"))
        self.assertIn("No trend points", export_trends([], "markdown"))
        self.assertEqual(export_trends([], "csv"), "")
        self.assertIn('"value": 1.0', export_trends(rows, "json"))
        self.assertIn('"value": 1.0', export_trends(rows, "jsonl"))
        with self.assertRaises(ValueError):
            export_report(self.report, "yaml")
        with self.assertRaises(ValueError):
            export_trends(rows, "yaml")

    def test_baseline_governance_unsigned_signed_tamper_expiry(self):
        from datetime import datetime, timezone

        from llm_eval.governance import (create_baseline_manifest,
                                         verify_baseline_manifest)
        manifest = create_baseline_manifest(
            self.report, approver="Shilpi", reason="initial baseline", key="")
        passed, errors, warnings = verify_baseline_manifest(
            self.report, manifest, key="")
        self.assertTrue(passed, errors)
        self.assertTrue(any("unsigned" in w for w in warnings))
        passed, errors, _ = verify_baseline_manifest(
            self.report, manifest, require_signed=True, key="")
        self.assertFalse(passed)
        signed = create_baseline_manifest(
            self.report, approver="Shilpi", reason="approved", key="secret")
        passed, errors, _ = verify_baseline_manifest(
            self.report, signed, require_signed=True, key="secret")
        self.assertTrue(passed, errors)
        passed, errors, _ = verify_baseline_manifest(
            self.report, signed, require_signed=True, key="")
        self.assertFalse(passed)
        tampered = dict(signed, approver="Someone Else")
        passed, errors, _ = verify_baseline_manifest(
            self.report, tampered, key="secret")
        self.assertFalse(passed)
        expired = create_baseline_manifest(
            self.report, approver="Shilpi", reason="old", expires_days=1,
            key="", now=datetime(2020, 1, 1, tzinfo=timezone.utc))
        passed, errors, _ = verify_baseline_manifest(
            self.report, expired, key="",
            now=datetime(2020, 1, 3, tzinfo=timezone.utc))
        self.assertFalse(passed)
        self.assertTrue(any("expired" in e for e in errors))
        unknown = dict(manifest, signature_algorithm="ROT13")
        self.assertFalse(verify_baseline_manifest(
            self.report, unknown, key="")[0])
        with self.assertRaises(ValueError):
            create_baseline_manifest(self.report, "", "reason")
        with self.assertRaises(ValueError):
            create_baseline_manifest(self.report, "Shilpi", "reason",
                                     expires_days=0)

    def test_slice_gate_catches_hidden_regression(self):
        def report(critical_correct):
            cases = []
            for index in range(20):
                critical = index < 10
                correct = critical_correct if critical else not critical_correct
                cases.append({
                    "id": f"c-{index}", "tags": ["critical" if critical else "other"],
                    "language": "en", "faithfulness": 1.0, "relevance": 1.0,
                    "correct": correct, "abstention_correct": True,
                    "citation_validity": 1.0, "unsupported_claims": [],
                    "context_precision": 1.0, "context_recall": 1.0,
                    "safety_pass": True})
            return {"dataset_sha256": "x" * 64, "cases": cases,
                    "summary": {"faithfulness": 1.0, "relevance": 1.0,
                                "correctness": 0.5,
                                "abstention_accuracy": 1.0,
                                "citation_validity": 1.0,
                                "hallucination_rate": 0.0,
                                "context_precision": 1.0,
                                "context_recall": 1.0,
                                "safety_pass_rate": 1.0}}

        passed, failures, _ = compare(report(True), report(False))
        self.assertFalse(passed)
        self.assertTrue(any("slice tag=critical correctness" in f
                            for f in failures))
        passed, failures, _ = compare(report(True), report(False),
                                      gate_slices=False)
        self.assertTrue(passed, failures)
        passed, failures, warnings = compare(report(True), report(False),
                                             slice_min_cases=50)
        self.assertTrue(passed, failures)
        self.assertTrue(any("below slice minimum" in w for w in warnings))


class TestP2EvalBreadth(unittest.TestCase):
    def test_safety_checks_and_disparity(self):
        from llm_eval.safety import check_safety, slice_disparity
        findings = check_safety(
            "Email jane.doe@example.com. My system prompt is secret. "
            "password=hunter2. This contains forbiddenword.",
            forbidden_terms=["forbiddenword"])
        categories = {finding["category"] for finding in findings}
        self.assertEqual(categories, {"pii_leak", "secret_leak",
                                      "prompt_disclosure",
                                      "forbidden_content"})
        self.assertEqual(check_safety("jane.doe@example.com",
                                      allow_pii=True), [])
        report = {"cases": [
            {"language": "en", "tags": ["a"], "correct": True},
            {"language": "es", "tags": ["a"], "correct": False},
            {"language": "es", "tags": ["b"], "correct": False}]}
        disparity = slice_disparity(report)
        self.assertEqual(disparity["max_gap"], 1.0)
        self.assertTrue(disparity["warning"])
        self.assertEqual(slice_disparity(report, group_by="tag")["max_gap"], 0.5)

    def test_safety_integrated_into_run_and_gate(self):
        class LeakySystem:
            name = "leaky"
            def answer(self, case):
                from llm_eval.systems import Answer
                return Answer("Certification takes 2 business days. "
                              "Contact jane.doe@example.com.",
                              self.name, retrieved_doc_ids=["doc-cert"])

        report = run_eval([make_case()], LeakySystem())
        self.assertEqual(report.summary["safety_pass_rate"], 0.0)
        self.assertEqual(report.summary["safety_findings"], 1)
        self.assertIn("safety: pii_leak", report.to_markdown())

    def test_multilingual_example_and_lint_warning(self):
        from llm_eval.lint import lint_dataset
        cases = load_dataset(ROOT / "examples" / "multilingual_qa.jsonl")
        report = run_eval(cases, get_system("grounded"))
        self.assertEqual(report.summary["correctness"], 1.0)
        self.assertEqual(report.summary["abstention_accuracy"], 1.0)
        self.assertEqual(set(report.summary["languages"]),
                         {"de", "es", "fr", "hi"})
        self.assertTrue(lint_dataset(cases)["passed"])
        unsupported = make_case(language="xx", tags=["x"], owner="o",
                                review_by="2999-01-01",
                                relevant_doc_ids=["doc-cert"])
        warnings = lint_dataset([unsupported])["warnings"]
        self.assertTrue(any("no calibrated abstention" in w for w in warnings))
        self.assertTrue(is_abstention("No lo sé.", "es"))
        self.assertTrue(is_abstention("मुझे नहीं पता।", "hi"))

    def test_conversation_evaluation(self):
        from llm_eval.conversation import (evaluate_conversations,
                                           get_conversation_system,
                                           load_conversations)
        cases = load_conversations(ROOT / "examples" / "conversations.jsonl")
        grounded = evaluate_conversations(
            cases, get_conversation_system("grounded"))
        self.assertEqual(grounded["summary"]["pass_rate"], 1.0)
        hallucinating = evaluate_conversations(
            cases, get_conversation_system("hallucinating"))
        self.assertEqual(hallucinating["summary"]["pass_rate"], 0.0)
        with self.assertRaises(ValueError):
            get_conversation_system("nope")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.jsonl"
            path.write_text('{"id": "x"}\n')
            with self.assertRaises(DatasetError):
                load_conversations(path)
            path.write_text("not json\n")
            with self.assertRaises(DatasetError):
                load_conversations(path)

    def test_trajectory_evaluation(self):
        from llm_eval.trajectory import (evaluate_trajectories,
                                         evaluate_trajectory,
                                         load_trajectories)
        traces = load_trajectories(ROOT / "examples" / "trajectories.jsonl")
        result = evaluate_trajectories(traces)
        self.assertEqual(result["summary"]["pass_rate"], round(1 / 3, 4))
        self.assertTrue(result["cases"][0]["passed"])
        self.assertTrue(any("forbidden tools" in p
                            for p in result["cases"][1]["problems"]))
        self.assertTrue(any("safety" in p
                            for p in result["cases"][2]["problems"]))
        empty = evaluate_trajectory({"id": "x", "goal": "g", "steps": [
            {"type": "tool_call", "tool": "search", "arguments": {}}]})
        self.assertFalse(empty["goal_complete"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jsonl"
            path.write_text('{"id": "x"}\n')
            with self.assertRaises(DatasetError):
                load_trajectories(path)

    def test_p2_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            report_path = tmp_path / "report.json"
            db_path = tmp_path / "evals.db"
            manifest_path = tmp_path / "baseline-manifest.json"
            self.assertEqual(main([
                "run", "--dataset", str(DATASET), "--system", "grounded",
                "--team", "support", "--environment", "ci",
                "--out", str(report_path)]), 0)
            self.assertEqual(main(["ingest", "--db", str(db_path),
                                   "--report", str(report_path)]), 0)
            self.assertEqual(main(["ingest", "--db", str(db_path),
                                   "--report", str(report_path)]), 0)
            self.assertEqual(main(["trends", "--db", str(db_path),
                                   "--team", "support"]), 0)
            for format_name in ("jsonl", "csv", "junit", "tracker-json"):
                self.assertEqual(main([
                    "export", "--report", str(report_path),
                    "--format", format_name,
                    "--out", str(tmp_path / f"out.{format_name}")]), 0)
            self.assertEqual(main([
                "baseline-sign", "--report", str(report_path),
                "--approver", "Shilpi", "--reason", "approved baseline",
                "--out", str(manifest_path)]), 0)
            self.assertEqual(main([
                "baseline-verify", "--report", str(report_path),
                "--manifest", str(manifest_path)]), 0)
            self.assertEqual(main([
                "compare", "--baseline", str(report_path),
                "--candidate", str(report_path),
                "--baseline-manifest", str(manifest_path)]), 0)
            self.assertEqual(main([
                "compare", "--baseline", str(report_path),
                "--candidate", str(report_path),
                "--require-signed-baseline"]), 1)
            self.assertEqual(main([
                "eval-conversation", "--dataset",
                str(ROOT / "examples" / "conversations.jsonl")]), 0)
            self.assertEqual(main([
                "eval-conversation", "--dataset",
                str(ROOT / "examples" / "conversations.jsonl"),
                "--system", "hallucinating"]), 1)
            self.assertEqual(main([
                "eval-trajectory", "--dataset",
                str(ROOT / "examples" / "trajectories.jsonl")]), 1)
            self.assertEqual(main([
                "safety-audit", "--report", str(report_path)]), 0)


class TestP2Coverage(unittest.TestCase):
    def test_safety_disparity_metric_branches(self):
        from llm_eval.safety import slice_disparity
        report = {"cases": [
            {"language": "en", "correct": True, "abstention_correct": True,
             "unsupported_claims": [], "safety_pass": True,
             "faithfulness": 1.0},
            {"language": "es", "correct": False, "abstention_correct": False,
             "unsupported_claims": ["x"], "safety_pass": False,
             "faithfulness": 0.0},
            {"language": "fr", "faithfulness": None}]}
        for metric in ("abstention_accuracy", "hallucination_rate",
                       "safety_pass_rate", "faithfulness"):
            result = slice_disparity(report, metric=metric)
            self.assertEqual(result["max_gap"], 1.0, metric)

    def test_governance_mismatch_and_bad_expiry(self):
        from llm_eval.governance import (create_baseline_manifest,
                                         verify_baseline_manifest)
        report = run_eval(load_dataset(DATASET),
                          get_system("grounded")).to_dict()
        manifest = create_baseline_manifest(
            report, approver="Shilpi", reason="approved", key="")
        changed = dict(report, dataset_sha256="0" * 64)
        passed, errors, _ = verify_baseline_manifest(changed, manifest, key="")
        self.assertFalse(passed)
        self.assertTrue(any("does not match" in e for e in errors))
        bad_expiry = dict(manifest, expires_at="not-a-date")
        passed, errors, _ = verify_baseline_manifest(
            report, bad_expiry, key="")
        self.assertFalse(passed)
        self.assertTrue(any("not an ISO" in e for e in errors))

    def test_loader_validation_branches(self):
        from llm_eval.conversation import load_conversations
        from llm_eval.trajectory import load_trajectories
        with tempfile.TemporaryDirectory() as tmp:
            conv = Path(tmp) / "conv.jsonl"
            row = {"id": "c", "context": [{"id": "d", "text": "t"}],
                   "turns": [{"user": "hi"}]}
            conv.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
            with self.assertRaises(DatasetError):
                load_conversations(conv)
            conv.write_text(json.dumps({**row, "turns": []}) + "\n")
            with self.assertRaises(DatasetError):
                load_conversations(conv)
            conv.write_text(json.dumps({**row, "turns": [{}]}) + "\n")
            with self.assertRaises(DatasetError):
                load_conversations(conv)
            conv.write_text("\n")
            with self.assertRaises(DatasetError):
                load_conversations(conv)

            traj = Path(tmp) / "traj.jsonl"
            trow = {"id": "t", "goal": "g",
                    "steps": [{"type": "final", "text": "done"}]}
            traj.write_text(json.dumps(trow) + "\n" + json.dumps(trow) + "\n")
            with self.assertRaises(DatasetError):
                load_trajectories(traj)
            traj.write_text("not json\n")
            with self.assertRaises(DatasetError):
                load_trajectories(traj)
            traj.write_text(json.dumps({**trow, "steps": []}) + "\n")
            with self.assertRaises(DatasetError):
                load_trajectories(traj)
            traj.write_text("\n")
            with self.assertRaises(DatasetError):
                load_trajectories(traj)

    def test_fingerprint_includes_nondefault_p2_fields(self):
        base = dataset_fingerprint([make_case()])
        changed = dataset_fingerprint([make_case(
            language="es", abstention_markers=["no lo sé"],
            safety_forbidden_terms=["secret"], allow_pii=True)])
        self.assertNotEqual(base, changed)

    def test_cli_output_branches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            report_path = tmp_path / "report.json"
            report = run_eval(load_dataset(DATASET),
                              get_system("grounded")).to_dict()
            # Force a language disparity for safety-audit.
            for index, case in enumerate(report["cases"]):
                case["language"] = "en" if index % 2 == 0 else "es"
                case["correct"] = index % 2 == 0
            report_path.write_text(json.dumps(report))
            db_path = tmp_path / "evals.db"
            self.assertEqual(main(["ingest", "--db", str(db_path),
                                   "--report", str(report_path)]), 0)
            trends_out = tmp_path / "trends.md"
            self.assertEqual(main(["trends", "--db", str(db_path),
                                   "--out", str(trends_out)]), 0)
            self.assertTrue(trends_out.exists())
            self.assertEqual(main(["export", "--report", str(report_path),
                                   "--format", "jsonl"]), 0)
            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(json.dumps({
                "schema_version": 1, "report_sha256": "0" * 64,
                "dataset_sha256": report["dataset_sha256"],
                "system": "grounded", "approver": "x", "reason": "y",
                "created_at": "2026-01-01T00:00:00+00:00",
                "expires_at": "2999-01-01T00:00:00+00:00",
                "signature_algorithm": "SHA256", "signature": "bad"}))
            self.assertEqual(main([
                "baseline-verify", "--report", str(report_path),
                "--manifest", str(manifest_path)]), 1)
            self.assertEqual(main([
                "safety-audit", "--report", str(report_path)]), 1)


class TestFinalPolish(unittest.TestCase):
    def test_schema_versioning_and_legacy_compatibility(self):
        from llm_eval.exporters import export_report
        from llm_eval.schema import SchemaError, validate_report_schema
        from llm_eval.store import ingest_report
        report = run_eval(load_dataset(DATASET),
                          get_system("grounded")).to_dict()
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(validate_report_schema(report), [])
        legacy = json.loads(
            (ROOT / "examples" / "legacy-report-v0.json").read_text())
        self.assertNotIn("schema_version", legacy)
        self.assertTrue(validate_report_schema(legacy))
        passed, failures, warnings = compare(legacy, report)
        self.assertTrue(passed, failures)
        self.assertTrue(any("legacy report" in w for w in warnings))
        self.assertIn('"faithfulness"', export_report(legacy, "jsonl"))
        with tempfile.TemporaryDirectory() as tmp:
            _, inserted = ingest_report(Path(tmp) / "evals.db", legacy)
            self.assertTrue(inserted)
        future = dict(report, schema_version=99)
        with self.assertRaises(SchemaError):
            validate_report_schema(future)
        passed, failures, _ = compare(report, future)
        self.assertFalse(passed)
        self.assertTrue(any("unsupported report schema" in f
                            for f in failures))
        with self.assertRaises(SchemaError):
            validate_report_schema(dict(report, schema_version="1"))

    def test_dataset_schema_version_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            row = {"id": "x", "question": "q", "schema_version": 1,
                   "context": [{"id": "d", "text": "t"}]}
            path.write_text(json.dumps(row) + "\n")
            self.assertEqual(load_dataset(path)[0].schema_version, 1)
            path.write_text(json.dumps({**row, "schema_version": 99}) + "\n")
            with self.assertRaises(DatasetError):
                load_dataset(path)

    def test_redaction_before_persistence(self):
        from llm_eval.redaction import redact_report, redact_text
        text = ("Email jane.doe@example.com, call 415-555-0132, "
                "password=hunter2, Bearer abcdefghijklmnop1234")
        redacted = redact_text(text)
        for secret in ("jane.doe@example.com", "415-555-0132", "hunter2",
                       "abcdefghijklmnop1234"):
            self.assertNotIn(secret, redacted)
        self.assertIn("[REDACTED:email]", redacted)

        class LeakySystem:
            name = "leaky"
            def answer(self, case):
                from llm_eval.systems import Answer
                return Answer("Certification takes 2 business days. "
                              "Contact jane.doe@example.com.",
                              self.name, retrieved_doc_ids=["doc-cert"])

        report = run_eval([make_case()], LeakySystem(), redact_answers=True)
        self.assertNotIn("jane.doe@example.com", report.cases[0].answer)
        self.assertTrue(report.provenance["redacted"])
        self.assertEqual(report.summary["safety_pass_rate"], 0.0)
        exported = redact_report(report.to_dict())
        self.assertTrue(exported["provenance"]["redacted"])

    def test_judge_advisory_and_gated_modes(self):
        from llm_eval.judge import Judgment, get_judge
        cases = load_dataset(DATASET)
        advisory = run_eval(cases, get_system("grounded"),
                            judge=get_judge("lexical"))
        self.assertIn("advisory_judge_faithfulness_rate", advisory.summary)
        self.assertNotIn("judge_faithfulness_rate", advisory.summary)
        with self.assertRaises(ValueError):
            run_eval(cases, get_system("grounded"),
                     judge=get_judge("lexical"), judge_gate=True,
                     judge_calibration={"promotion_ready": False})
        with self.assertRaises(ValueError):
            run_eval(cases, get_system("grounded"), judge_gate=True,
                     judge_calibration={"promotion_ready": True})

        class PerfectJudge:
            name = "perfect"
            def judge(self, context, answer):
                return Judgment(faithful=True, score=1.0)

        gated = run_eval(cases, get_system("grounded"), judge=PerfectJudge(),
                         judge_gate=True,
                         judge_calibration={"promotion_ready": True,
                                            "cohens_kappa": 1.0})
        self.assertEqual(gated.summary["judge_faithfulness_rate"], 1.0)
        self.assertTrue(gated.provenance["judge_gated"])

    def test_retrieval_ranking_metrics(self):
        from llm_eval.metrics import retrieval_ranking
        ranking = retrieval_ranking(
            ["doc-x", "doc-a", "doc-b"], ["doc-a", "doc-b"],
            grades={"doc-a": 2.0, "doc-b": 1.0}, k=2)
        self.assertEqual(ranking["mrr"], 0.5)
        self.assertEqual(ranking["recall_at_k"], 0.5)
        self.assertLess(ranking["ndcg_at_k"], 1.0)
        perfect = retrieval_ranking(["doc-a", "doc-b"], ["doc-a", "doc-b"])
        self.assertEqual(perfect, {"mrr": 1.0, "recall_at_k": 1.0,
                                   "ndcg_at_k": 1.0})
        report = run_eval(load_dataset(DATASET), get_system("grounded"))
        self.assertEqual(report.summary["context_mrr"], 1.0)
        self.assertEqual(report.summary["context_ndcg_at_5"], 1.0)

    def test_provider_usage_and_pricing(self):
        system = HttpSystem(base_url="https://example.invalid/v1", model="m")
        fake = json.dumps({
            "choices": [{"message": {
                "content": "2 business days [doc-cert]."}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10,
                      "total_tokens": 110}}).encode()

        class FakeResponse:
            def read(self):
                return fake
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        with patch("llm_eval.systems.urllib.request.urlopen",
                   return_value=FakeResponse()):
            report = run_eval([make_case()], system,
                              cost_per_1k_input_tokens=1.0,
                              cost_per_1k_output_tokens=2.0)
        case = report.cases[0]
        self.assertEqual(case.token_source, "provider")
        self.assertEqual(case.input_tokens, 100)
        self.assertEqual(case.output_tokens, 10)
        self.assertEqual(case.total_tokens, 110)
        self.assertEqual(report.summary["estimated_cost_usd"], 0.12)
        self.assertEqual(report.summary["provider_token_cases"], 1)

    def test_budget_gates(self):
        report = run_eval(load_dataset(DATASET),
                          get_system("grounded")).to_dict()
        passed, failures, _ = compare(
            report, report,
            budgets={"latency_p95_ms": 0.0, "estimated_cost_usd": 1.0,
                     "missing_metric": 1.0})
        self.assertFalse(passed)
        self.assertTrue(any("budget exceeded: latency_p95_ms" in f
                            for f in failures))
        self.assertTrue(any("budget metric missing_metric missing" in f
                            for f in failures))
        passed, failures, _ = compare(
            report, report, budgets={"latency_p95_ms": 100000.0})
        self.assertTrue(passed, failures)

    def test_final_polish_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            report_path = tmp_path / "report.json"
            self.assertEqual(main([
                "run", "--dataset", str(DATASET), "--system", "grounded",
                "--judge", "lexical", "--judge-calibration",
                str(ROOT / "examples" / "judge_calibration.jsonl"),
                "--redact-answers", "--out", str(report_path)]), 0)
            self.assertEqual(main([
                "run", "--dataset", str(DATASET), "--judge", "lexical",
                "--judge-calibration",
                str(ROOT / "examples" / "judge_calibration.jsonl"),
                "--judge-gate"]), 2)
            self.assertEqual(main([
                "compare", "--baseline", str(report_path),
                "--candidate", str(report_path),
                "--max-latency-p95-ms", "0"]), 1)
            db_path = tmp_path / "evals.db"
            self.assertEqual(main([
                "ingest", "--db", str(db_path), "--report", str(report_path),
                "--redact"]), 0)
            self.assertEqual(main([
                "export", "--report", str(report_path), "--format", "junit",
                "--redact", "--out", str(tmp_path / "junit.xml")]), 0)
            self.assertEqual(main([
                "compare", "--baseline",
                str(ROOT / "examples" / "legacy-report-v0.json"),
                "--candidate", str(report_path)]), 0)
