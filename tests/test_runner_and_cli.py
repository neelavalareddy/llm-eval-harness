import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evalharness.cli import main
from evalharness.dataset import Case, DatasetError, load_dataset
from evalharness.models import MockModel, build_model
from evalharness.runner import run_dataset

ROOT = Path(__file__).resolve().parent.parent


def write_dataset(dirpath: Path, rows: list[dict]) -> Path:
    path = dirpath / "data.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def write_config(dirpath: Path, name: str, variant: str) -> Path:
    path = dirpath / f"{name}.json"
    path.write_text(json.dumps(
        {"name": name, "model": {"type": "mock", "variant": variant}}),
        encoding="utf-8")
    return path


SENTIMENT_ROWS = [
    {"id": "s1", "input": "Classify the sentiment: \"not good\"",
     "expected": "negative", "scorer": {"type": "exact"},
     "metadata": {"task": "sentiment"}},
    {"id": "s2", "input": "Classify the sentiment: \"great and happy\"",
     "expected": "positive", "scorer": {"type": "exact"},
     "metadata": {"task": "sentiment"}},
    {"id": "a1", "input": "What is 3 + 4 * 5?",
     "expected": "23", "scorer": {"type": "numeric", "abs_tol": 0.01},
     "metadata": {"task": "arithmetic"}},
]


class TestDataset(unittest.TestCase):
    def test_loads_demo_dataset(self):
        cases = load_dataset(ROOT / "data" / "demo.jsonl")
        self.assertEqual(len(cases), 150)
        self.assertEqual({c.task for c in cases},
                         {"arithmetic", "extraction", "sentiment"})

    def test_rejects_duplicate_ids_and_bad_lines(self):
        with tempfile.TemporaryDirectory() as td:
            dup = write_dataset(Path(td), [SENTIMENT_ROWS[0]] * 2)
            with self.assertRaises(DatasetError):
                load_dataset(dup)
            bad = Path(td) / "bad.jsonl"
            bad.write_text('{"id": "x"}\n', encoding="utf-8")
            with self.assertRaises(DatasetError):
                load_dataset(bad)
            bad.write_text("not json\n", encoding="utf-8")
            with self.assertRaises(DatasetError):
                load_dataset(bad)


class TestMockModels(unittest.TestCase):
    def test_strong_beats_weak_on_designed_cases(self):
        strong, weak = MockModel("strong"), MockModel("weak")
        self.assertEqual(strong.complete("What is 3 + 4 * 5?"), "23")
        self.assertEqual(weak.complete("What is 3 + 4 * 5?"), "35")
        self.assertEqual(strong.complete("What is 10 / 3?"), "3.33")
        self.assertEqual(weak.complete("What is 10 / 3?"), "3")
        prompt = 'Extract the email from: "Write to a.b@example.com."'
        self.assertEqual(strong.complete(prompt), "a.b@example.com")
        self.assertEqual(weak.complete(prompt), "a.b@example.com.")
        self.assertEqual(strong.complete(
            'Classify the sentiment: "not good"'), "negative")
        self.assertEqual(weak.complete(
            'Classify the sentiment: "not good"'), "positive")

    def test_build_model_rejects_unknown_type(self):
        with self.assertRaises(ValueError):
            build_model({"type": "carrier-pigeon"})

    def test_http_adapter_builds_without_network(self):
        model = build_model({"type": "openai_compatible",
                             "base_url": "https://example.invalid/v1",
                             "model": "some-model"})
        self.assertEqual(model.name, "some-model")
        # Deliberately never call .complete(): tests stay offline.


class TestRunner(unittest.TestCase):
    def test_model_error_is_isolated_per_case(self):
        class ExplodingModel:
            name = "boom"

            def complete(self, prompt):
                if "explode" in prompt:
                    raise RuntimeError("kaboom")
                return "positive"

        cases = [Case(id="ok", input="classify", expected="positive"),
                 Case(id="bad", input="explode please", expected="positive")]
        run = run_dataset(cases, ExplodingModel(), config_name="t")
        self.assertEqual(run.results[0].score, 1.0)
        self.assertEqual(run.results[1].score, 0.0)
        self.assertIn("kaboom", run.results[1].error)
        self.assertEqual(run.n_errors, 1)


class TestCLI(unittest.TestCase):
    def test_run_pass_and_min_score_gate(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            data = write_dataset(td, SENTIMENT_ROWS)
            strong = write_config(td, "strong", "strong")
            out, html = td / "run.json", td / "run.html"
            rc = main(["run", "--dataset", str(data), "--config", str(strong),
                       "--out", str(out), "--html", str(html)])
            self.assertEqual(rc, 0)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["summary"]["mean_score"], 1.0)
            self.assertIn("Eval run", html.read_text())
            # Impossible min-score must trip the gate with exit 1.
            rc = main(["run", "--dataset", str(data), "--config", str(strong),
                       "--min-score", "1.01"])
            self.assertEqual(rc, 1)

    def test_compare_regression_fails_and_improvement_passes(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            data = write_dataset(td, SENTIMENT_ROWS)
            strong = write_config(td, "strong", "strong")
            weak = write_config(td, "weak", "weak")
            out, html = td / "cmp.json", td / "cmp.html"
            # A=strong, B=weak: B regresses on 2 of 3 cases -> exit 1.
            rc = main(["compare", "--dataset", str(data),
                       "--config-a", str(strong), "--config-b", str(weak),
                       "--threshold", "0.02", "--resamples", "1000",
                       "--out", str(out), "--html", str(html)])
            self.assertEqual(rc, 1)
            payload = json.loads(out.read_text())
            self.assertTrue(payload["regressed"])
            self.assertAlmostEqual(
                payload["comparison"]["mean_diff_b_minus_a"], -2 / 3)
            self.assertIn("Regression gate: FAIL", html.read_text())
            # Reversed: B improves -> exit 0.
            rc = main(["compare", "--dataset", str(data),
                       "--config-a", str(weak), "--config-b", str(strong),
                       "--threshold", "0.02", "--resamples", "1000"])
            self.assertEqual(rc, 0)
            # Identical configs -> exit 0.
            rc = main(["compare", "--dataset", str(data),
                       "--config-a", str(strong), "--config-b", str(strong),
                       "--resamples", "1000"])
            self.assertEqual(rc, 0)

    def test_bad_dataset_exits_2(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            strong = write_config(td, "strong", "strong")
            rc = main(["run", "--dataset", str(td / "missing.jsonl"),
                       "--config", str(strong)])
            self.assertEqual(rc, 2)

    def test_html_escapes_model_output(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rows = [{"id": "x1", "input": "Classify sentiment: \"<script>\"",
                     "expected": "positive", "scorer": {"type": "exact"},
                     "metadata": {"task": "sentiment"}}]
            data = write_dataset(td, rows)
            strong = write_config(td, "strong", "strong")
            html = td / "r.html"
            main(["run", "--dataset", str(data), "--config", str(strong),
                  "--html", str(html)])
            self.assertNotIn("<script>", html.read_text())
            self.assertIn("&lt;script&gt;", html.read_text())


if __name__ == "__main__":
    unittest.main()
