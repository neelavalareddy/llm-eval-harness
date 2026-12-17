import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evalharness.dataset import Case
from evalharness.scorers import (MockJudge, extract_number, score_case,
                                 score_exact, score_numeric, score_regex)


def case(expected, scorer):
    return Case(id="t1", input="prompt", expected=expected, scorer=scorer)


class TestExact(unittest.TestCase):
    def test_case_and_whitespace_insensitive_by_default(self):
        self.assertTrue(score_exact("Positive", "  positive \n", {}).passed)
        self.assertTrue(score_exact("a  b", "a b", {}).passed)

    def test_case_sensitive_option(self):
        self.assertFalse(score_exact(
            "Positive", "positive", {"case_sensitive": True}).passed)

    def test_mismatch_scores_zero_with_detail(self):
        s = score_exact("yes", "no", {})
        self.assertEqual(s.value, 0.0)
        self.assertIn("yes", s.detail)


class TestNumeric(unittest.TestCase):
    def test_within_abs_tolerance(self):
        self.assertTrue(score_numeric("3.14", "3.14159",
                                      {"abs_tol": 0.01}).passed)

    def test_outside_tolerance(self):
        s = score_numeric("10", "10.5", {"abs_tol": 0.01})
        self.assertFalse(s.passed)
        self.assertIn("10.5", s.detail)

    def test_rel_tolerance(self):
        self.assertTrue(score_numeric("1000", "1005",
                                      {"rel_tol": 0.01}).passed)
        self.assertFalse(score_numeric("1000", "1020",
                                       {"rel_tol": 0.01}).passed)

    def test_extracts_number_from_prose_and_commas(self):
        self.assertEqual(extract_number("The answer is 1,350 units."), 1350.0)
        self.assertEqual(extract_number("about -2.5e3"), -2500.0)
        self.assertIsNone(extract_number("no digits here"))

    def test_no_number_in_output_fails_cleanly(self):
        self.assertFalse(score_numeric("5", "five", {}).passed)


class TestRegexAndContains(unittest.TestCase):
    def test_regex_search(self):
        self.assertTrue(score_regex(r"\d{4}-\d{2}-\d{2}",
                                    "due 2027-01-15 ok", {}).passed)
        self.assertFalse(score_regex(r"\d{4}", "no year", {}).passed)

    def test_regex_pattern_param_overrides_expected(self):
        s = score_case(case("anything", {"type": "regex",
                                         "pattern": r"^ok$"}), "ok")
        self.assertTrue(s.passed)

    def test_invalid_regex_is_a_failed_score_not_a_crash(self):
        s = score_regex("[unclosed", "text", {})
        self.assertFalse(s.passed)
        self.assertIn("invalid regex", s.detail)

    def test_contains(self):
        self.assertTrue(score_case(
            case("Paris", {"type": "contains"}),
            "The capital is paris.").passed)
        self.assertFalse(score_case(
            case("Paris", {"type": "contains"}), "London").passed)


class TestMockJudge(unittest.TestCase):
    def setUp(self):
        self.judge = MockJudge(threshold=0.8)

    def test_identical_text_scores_one(self):
        s = self.judge.judge(prompt="p", expected="the cat sat",
                             actual="the cat sat")
        self.assertEqual(s.value, 1.0)
        self.assertTrue(s.passed)

    def test_disjoint_text_scores_zero(self):
        s = self.judge.judge(prompt="p", expected="alpha beta",
                             actual="gamma delta")
        self.assertEqual(s.value, 0.0)
        self.assertFalse(s.passed)

    def test_partial_credit_is_token_f1(self):
        # expected {a,b,c,d}, actual {a,b}: P=1, R=0.5, F1=2/3.
        s = self.judge.judge(prompt="p", expected="a b c d", actual="a b")
        self.assertAlmostEqual(s.value, 2 / 3, places=5)
        self.assertFalse(s.passed)  # below 0.8 threshold

    def test_repeated_tokens_cannot_inflate(self):
        s = self.judge.judge(prompt="p", expected="cat",
                             actual="cat cat cat cat")
        self.assertAlmostEqual(s.value, 0.4, places=5)  # P=1/4, R=1

    def test_judge_scorer_dispatch(self):
        s = score_case(case("hello world", {"type": "judge"}), "hello world")
        self.assertTrue(s.passed)


if __name__ == "__main__":
    unittest.main()
