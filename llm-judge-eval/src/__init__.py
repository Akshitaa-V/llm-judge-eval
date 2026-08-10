"""llm-judge-eval: an LLM-as-Judge evaluation framework -- golden
datasets, judge prompt/response harness, and human-agreement metrics."""

from .golden_dataset import GoldenExample, GoldenDataset
from .judge import LLMJudge, JudgeResult, build_prompt, parse_judge_response, ParseError, DEFAULT_RUBRIC
from .agreement import compute_agreement, compare_rubrics, AgreementReport
from .mock_llm import mock_llm_judge_call

__all__ = [
    "GoldenExample",
    "GoldenDataset",
    "LLMJudge",
    "JudgeResult",
    "build_prompt",
    "parse_judge_response",
    "ParseError",
    "DEFAULT_RUBRIC",
    "compute_agreement",
    "compare_rubrics",
    "AgreementReport",
    "mock_llm_judge_call",
]
