"""
Agreement metrics between automated LLM-as-Judge scores and human
golden-dataset labels -- the core loop this kind of evaluation work
is actually built around: does the automated metric track what a
human would actually say, not just "does it run."
"""

from __future__ import annotations
from dataclasses import dataclass

from .golden_dataset import GoldenExample
from .judge import JudgeResult


@dataclass
class AgreementReport:
    n_examples: int
    exact_match_rate: float          # fraction where judge score == human score exactly
    within_one_rate: float           # fraction within +/-1 of human score
    mean_absolute_error: float
    per_example_errors: list[tuple[str, int, int]]  # (example_id, judge_score, human_score)


def compute_agreement(
    golden_examples: list[GoldenExample], judge_results: list[JudgeResult]
) -> AgreementReport:
    if len(golden_examples) != len(judge_results):
        raise ValueError(
            f"Mismatched lengths: {len(golden_examples)} golden examples "
            f"vs {len(judge_results)} judge results"
        )

    golden_by_id = {ex.example_id: ex.human_score for ex in golden_examples}

    exact_matches = 0
    within_one = 0
    total_abs_error = 0
    per_example_errors = []

    for result in judge_results:
        if result.example_id not in golden_by_id:
            raise ValueError(f"Judge result for unknown example_id: {result.example_id}")

        human_score = golden_by_id[result.example_id]
        error = abs(result.score - human_score)

        if error == 0:
            exact_matches += 1
        if error <= 1:
            within_one += 1

        total_abs_error += error
        per_example_errors.append((result.example_id, result.score, human_score))

    n = len(judge_results)
    return AgreementReport(
        n_examples=n,
        exact_match_rate=exact_matches / n,
        within_one_rate=within_one / n,
        mean_absolute_error=total_abs_error / n,
        per_example_errors=per_example_errors,
    )


def compare_rubrics(
    golden_examples: list[GoldenExample],
    rubric_results: dict[str, list[JudgeResult]],
) -> dict[str, AgreementReport]:
    """Compares agreement across multiple candidate rubrics/prompts
    against the same golden dataset -- the "iterate on the evaluation
    prompts and logic" step, made measurable rather than a guess.
    """
    return {
        rubric_name: compute_agreement(golden_examples, results)
        for rubric_name, results in rubric_results.items()
    }
