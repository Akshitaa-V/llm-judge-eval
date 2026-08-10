"""
Golden dataset: a curated set of benchmark examples, each with a
candidate response and a human-assigned reference score, the "source
of truth" an automated LLM-as-Judge evaluator is measured against.
"""

from __future__ import annotations
from dataclasses import dataclass
import json


@dataclass
class GoldenExample:
    example_id: str
    conversation: str
    candidate_response: str
    human_score: int  # 1-5 scale, the ground-truth human judgment
    rubric_notes: str = ""

    def __post_init__(self):
        if not (1 <= self.human_score <= 5):
            raise ValueError(f"human_score must be 1-5, got {self.human_score}")


class GoldenDataset:
    """A collection of GoldenExamples, loadable from JSON."""

    def __init__(self, examples: list[GoldenExample]):
        if not examples:
            raise ValueError("GoldenDataset cannot be empty")
        self.examples = examples

    @classmethod
    def from_json(cls, json_text: str) -> "GoldenDataset":
        raw = json.loads(json_text)
        examples = [
            GoldenExample(
                example_id=item["example_id"],
                conversation=item["conversation"],
                candidate_response=item["candidate_response"],
                human_score=item["human_score"],
                rubric_notes=item.get("rubric_notes", ""),
            )
            for item in raw
        ]
        return cls(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self):
        return iter(self.examples)
