"""evalharness: offline-first LLM eval / prompt-regression harness (stdlib only)."""

__version__ = "0.1.0"

from .dataset import Case, load_dataset
from .models import MockModel, Model, OpenAICompatibleModel, build_model
from .runner import CaseResult, RunResult, run_dataset
from .scorers import Score, score_case
from .stats import Comparison, compare_paired

__all__ = [
    "Case", "load_dataset", "MockModel", "Model", "OpenAICompatibleModel",
    "build_model", "CaseResult", "RunResult", "run_dataset", "Score",
    "score_case", "Comparison", "compare_paired", "__version__",
]
