from src.golden_dataset import GoldenDataset
from src.judge import LLMJudge
from src.agreement import compute_agreement
from src.mock_llm import mock_llm_judge_call


SAMPLE_DATASET_JSON = """
[
  {
    "example_id": "ex1",
    "conversation": "How do I reset my password for my account",
    "candidate_response": "You can reset your password by clicking the forgot password link on the login page and following the account reset instructions",
    "human_score": 5
  },
  {
    "example_id": "ex2",
    "conversation": "My order has not arrived yet and I am worried",
    "candidate_response": "idk",
    "human_score": 1
  }
]
"""


def test_end_to_end_pipeline_runs_without_error():
    """Verifies the full pipeline -- golden dataset load, judge
    evaluation, agreement computation -- runs end to end and produces
    a well-formed report.
    """
    dataset = GoldenDataset.from_json(SAMPLE_DATASET_JSON)
    judge = LLMJudge(judge_call=mock_llm_judge_call)

    results = judge.evaluate_dataset(dataset)
    report = compute_agreement(list(dataset), results)

    assert report.n_examples == 2
    assert 0.0 <= report.exact_match_rate <= 1.0
    assert 0.0 <= report.within_one_rate <= 1.0
    assert report.mean_absolute_error >= 0.0
    assert len(report.per_example_errors) == 2


def test_end_to_end_pipeline_distinguishes_good_and_bad_responses():
    """The mock judge should score the detailed, relevant response
    (ex1) higher than the useless one-word response (ex2), confirming
    the heuristic signal is at least directionally meaningful for
    testing the pipeline, even though it is not real LLM judgment.
    """
    dataset = GoldenDataset.from_json(SAMPLE_DATASET_JSON)
    judge = LLMJudge(judge_call=mock_llm_judge_call)

    results = {r.example_id: r for r in judge.evaluate_dataset(dataset)}

    assert results["ex1"].score > results["ex2"].score
