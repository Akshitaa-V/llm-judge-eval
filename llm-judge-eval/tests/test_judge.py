import pytest
from src.golden_dataset import GoldenExample
from src.judge import build_prompt, parse_judge_response, ParseError, DEFAULT_RUBRIC, LLMJudge


def test_build_prompt_includes_conversation_and_response():
    example = GoldenExample("ex1", "How do I reset my password?", "Click forgot password.", human_score=5)
    prompt = build_prompt(DEFAULT_RUBRIC, example)
    assert "How do I reset my password?" in prompt
    assert "Click forgot password." in prompt


def test_parse_judge_response_well_formed():
    raw = "SCORE: 4\nREASONING: The response is helpful and relevant."
    score, reasoning = parse_judge_response(raw)
    assert score == 4
    assert "helpful" in reasoning


def test_parse_judge_response_missing_score_raises():
    raw = "REASONING: No score given here."
    with pytest.raises(ParseError):
        parse_judge_response(raw)


def test_parse_judge_response_out_of_range_score_raises():
    raw = "SCORE: 7\nREASONING: Something."
    with pytest.raises(ParseError):
        parse_judge_response(raw)


def test_parse_judge_response_missing_reasoning_defaults_to_empty():
    raw = "SCORE: 3"
    score, reasoning = parse_judge_response(raw)
    assert score == 3
    assert reasoning == ""


def test_llm_judge_evaluate_returns_structured_result():
    example = GoldenExample("ex1", "conversation text", "candidate response text", human_score=4)

    def fake_judge_call(prompt, conversation, candidate_response):
        return "SCORE: 4\nREASONING: matches expectations"

    judge = LLMJudge(judge_call=fake_judge_call)
    result = judge.evaluate(example)

    assert result.example_id == "ex1"
    assert result.score == 4
    assert result.reasoning == "matches expectations"


def test_llm_judge_propagates_parse_errors():
    example = GoldenExample("ex1", "conv", "response", human_score=3)

    def broken_judge_call(prompt, conversation, candidate_response):
        return "this response has no valid score field"

    judge = LLMJudge(judge_call=broken_judge_call)
    with pytest.raises(ParseError):
        judge.evaluate(example)


def test_llm_judge_evaluate_dataset_processes_all_examples():
    examples = [
        GoldenExample("ex1", "c1", "r1", human_score=3),
        GoldenExample("ex2", "c2", "r2", human_score=5),
    ]

    def fake_judge_call(prompt, conversation, candidate_response):
        return "SCORE: 3\nREASONING: ok"

    judge = LLMJudge(judge_call=fake_judge_call)
    results = judge.evaluate_dataset(examples)

    assert len(results) == 2
    assert [r.example_id for r in results] == ["ex1", "ex2"]
