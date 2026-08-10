import pytest
from src.golden_dataset import GoldenExample, GoldenDataset

SAMPLE_JSON = """
[
  {"example_id": "ex1", "conversation": "How do I reset my password?", "candidate_response": "Click forgot password on the login page.", "human_score": 5},
  {"example_id": "ex2", "conversation": "My order is late.", "candidate_response": "I don't know.", "human_score": 1}
]
"""


def test_golden_example_valid_score():
    ex = GoldenExample("ex1", "conv", "response", human_score=3)
    assert ex.human_score == 3


def test_golden_example_invalid_score_raises():
    with pytest.raises(ValueError):
        GoldenExample("ex1", "conv", "response", human_score=6)
    with pytest.raises(ValueError):
        GoldenExample("ex1", "conv", "response", human_score=0)


def test_dataset_cannot_be_empty():
    with pytest.raises(ValueError):
        GoldenDataset([])


def test_dataset_from_json_parses_correctly():
    dataset = GoldenDataset.from_json(SAMPLE_JSON)
    assert len(dataset) == 2
    examples = list(dataset)
    assert examples[0].example_id == "ex1"
    assert examples[0].human_score == 5
    assert examples[1].human_score == 1


def test_dataset_is_iterable():
    dataset = GoldenDataset.from_json(SAMPLE_JSON)
    ids = [ex.example_id for ex in dataset]
    assert ids == ["ex1", "ex2"]
