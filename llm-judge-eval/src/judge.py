"""
The LLM-as-Judge harness: builds the judging prompt from a rubric and
a candidate response, calls the judge model, and parses the result
into a structured score. This is the actual engineering surface of
"LLM-as-Judge" evaluation -- prompt construction and reliable parsing
of a free-text model response into something you can compute metrics
on -- independent of which model (mock or real) sits behind the call.
"""

from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Callable

from .golden_dataset import GoldenExample


DEFAULT_RUBRIC = """You are evaluating the quality of a customer support agent's response.
Rate the response on a scale of 1-5, where 5 is excellent (accurate, helpful, relevant to the conversation)
and 1 is poor (irrelevant, unhelpful, or incorrect).

Conversation context:
{conversation}

Candidate response:
{candidate_response}

Respond in the format:
SCORE: <1-5>
REASONING: <your reasoning>"""


@dataclass
class JudgeResult:
    example_id: str
    score: int
    reasoning: str
    raw_response: str


class ParseError(Exception):
    """Raised when a judge's raw response can't be parsed into a score."""


def build_prompt(rubric: str, example: GoldenExample) -> str:
    return rubric.format(
        conversation=example.conversation,
        candidate_response=example.candidate_response,
    )


def parse_judge_response(raw_response: str) -> tuple[int, str]:
    """Parses a judge's raw text response into (score, reasoning).
    Raises ParseError if the expected format isn't found, since a
    silently-defaulted score would corrupt every downstream metric.
    """
    score_match = re.search(r"SCORE:\s*(\d+)", raw_response)
    reasoning_match = re.search(r"REASONING:\s*(.+)", raw_response, re.DOTALL)

    if not score_match:
        raise ParseError(f"Could not find SCORE in judge response: {raw_response!r}")

    score = int(score_match.group(1))
    if not (1 <= score <= 5):
        raise ParseError(f"Parsed score {score} is outside the valid 1-5 range")

    reasoning = reasoning_match.group(1).strip() if reasoning_match else ""

    return score, reasoning


class LLMJudge:
    """Runs a golden dataset through a judge model call and returns
    structured, parsed results.
    """

    def __init__(
        self,
        judge_call: Callable[[str, str, str], str],
        rubric: str = DEFAULT_RUBRIC,
    ):
        self.judge_call = judge_call
        self.rubric = rubric

    def evaluate(self, example: GoldenExample) -> JudgeResult:
        prompt = build_prompt(self.rubric, example)
        raw_response = self.judge_call(prompt, example.conversation, example.candidate_response)
        score, reasoning = parse_judge_response(raw_response)
        return JudgeResult(
            example_id=example.example_id,
            score=score,
            reasoning=reasoning,
            raw_response=raw_response,
        )

    def evaluate_dataset(self, examples) -> list[JudgeResult]:
        return [self.evaluate(example) for example in examples]
