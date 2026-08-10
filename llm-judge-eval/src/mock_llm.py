"""
A mock LLM backend standing in for a real LLM API call (e.g. to
Anthropic or OpenAI), since no live LLM API is available in this
environment. It is clearly a heuristic, not real judgment -- see
README for the honest scope note. Its purpose is to let the judge
harness, prompt construction, response parsing, and agreement-metric
pipeline be built and tested end to end.

The heuristic: response quality is approximated by a simple lexical
overlap between the candidate response and the conversation context,
which is a real (if crude) reference-based scoring signal used in some
lightweight NLP metrics, not an arbitrary random number.
"""

from __future__ import annotations
import re


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def mock_llm_judge_call(prompt: str, conversation: str, candidate_response: str) -> str:
    """Simulates an LLM-as-Judge API call: given a judging prompt, the
    conversation, and the candidate response, returns a raw text
    response containing a score and reasoning, the same shape a real
    LLM judge call would return.
    """
    conv_tokens = _tokenize(conversation)
    response_tokens = _tokenize(candidate_response)

    if not conv_tokens:
        overlap_ratio = 0.0
    else:
        overlap_ratio = len(conv_tokens & response_tokens) / len(conv_tokens)

    length_penalty = 1.0 if 10 <= len(candidate_response.split()) <= 200 else 0.7

    raw_score = overlap_ratio * length_penalty

    # Map the continuous heuristic score onto the same 1-5 scale as
    # the human golden labels, so the two are directly comparable.
    if raw_score >= 0.5:
        score = 5
    elif raw_score >= 0.35:
        score = 4
    elif raw_score >= 0.2:
        score = 3
    elif raw_score >= 0.1:
        score = 2
    else:
        score = 1

    reasoning = (
        f"Lexical overlap with conversation context: {overlap_ratio:.2f}. "
        f"Response length: {len(candidate_response.split())} words."
    )

    return f"SCORE: {score}\nREASONING: {reasoning}"
