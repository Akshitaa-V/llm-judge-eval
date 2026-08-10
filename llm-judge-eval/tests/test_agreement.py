import pytest
from src.golden_dataset import GoldenExample
from src.judge import JudgeResult
from src.agreement import compute_agreement, compare_rubrics


def _examples():
    return [
        GoldenExample("ex1", "c1", "r1", human_score=5),
        GoldenExample("ex2", "c2", "r2", human_score=3),
        GoldenExample("ex3", "c3", "r3", human_score=1),
        GoldenExample("ex4", "c4", "r4", human_score=4),
    ]


def test_compute_agreement_perfect_match():
    golden = _examples()
    results = [
        JudgeResult("ex1", score=5, reasoning="", raw_response=""),
        JudgeResult("ex2", score=3, reasoning="", raw_response=""),
        JudgeResult("ex3", score=1, reasoning="", raw_response=""),
        JudgeResult("ex4", score=4, reasoning="", raw_response=""),
    ]

    report = compute_agreement(golden, results)

    assert report.exact_match_rate == 1.0
    assert report.within_one_rate == 1.0
    assert report.mean_absolute_error == 0.0


def test_compute_agreement_hand_verified_partial_match():
    """Hand-computed expected values:
    ex1: judge=4, human=5, error=1
    ex2: judge=3, human=3, error=0
    ex3: judge=3, human=1, error=2
    ex4: judge=4, human=4, error=0

    exact matches: ex2, ex4 -> 2/4 = 0.5
    within one (error <= 1): ex1, ex2, ex4 -> 3/4 = 0.75
    mean absolute error: (1 + 0 + 2 + 0) / 4 = 0.75
    """
    golden = _examples()
    results = [
        JudgeResult("ex1", score=4, reasoning="", raw_response=""),
        JudgeResult("ex2", score=3, reasoning="", raw_response=""),
        JudgeResult("ex3", score=3, reasoning="", raw_response=""),
        JudgeResult("ex4", score=4, reasoning="", raw_response=""),
    ]

    report = compute_agreement(golden, results)

    assert report.exact_match_rate == pytest.approx(0.5)
    assert report.within_one_rate == pytest.approx(0.75)
    assert report.mean_absolute_error == pytest.approx(0.75)


def test_compute_agreement_mismatched_lengths_raises():
    golden = _examples()
    results = [JudgeResult("ex1", score=5, reasoning="", raw_response="")]
    with pytest.raises(ValueError):
        compute_agreement(golden, results)


def test_compute_agreement_unknown_example_id_raises():
    golden = _examples()
    results = [
        JudgeResult("ex1", score=5, reasoning="", raw_response=""),
        JudgeResult("ex2", score=3, reasoning="", raw_response=""),
        JudgeResult("ex3", score=1, reasoning="", raw_response=""),
        JudgeResult("unknown_id", score=4, reasoning="", raw_response=""),
    ]
    with pytest.raises(ValueError):
        compute_agreement(golden, results)


def test_compare_rubrics_returns_report_per_rubric():
    golden = _examples()
    perfect_results = [
        JudgeResult("ex1", score=5, reasoning="", raw_response=""),
        JudgeResult("ex2", score=3, reasoning="", raw_response=""),
        JudgeResult("ex3", score=1, reasoning="", raw_response=""),
        JudgeResult("ex4", score=4, reasoning="", raw_response=""),
    ]
    worse_results = [
        JudgeResult("ex1", score=1, reasoning="", raw_response=""),
        JudgeResult("ex2", score=1, reasoning="", raw_response=""),
        JudgeResult("ex3", score=1, reasoning="", raw_response=""),
        JudgeResult("ex4", score=1, reasoning="", raw_response=""),
    ]

    reports = compare_rubrics(golden, {"rubric_a": perfect_results, "rubric_b": worse_results})

    assert reports["rubric_a"].exact_match_rate == 1.0
    assert reports["rubric_b"].exact_match_rate < reports["rubric_a"].exact_match_rate
