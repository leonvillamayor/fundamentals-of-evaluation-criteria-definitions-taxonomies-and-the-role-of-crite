"""
annotation_guideline.py

Operationalizing a scoring rubric for LLM-as-a-Judge evaluation.
This module turns a prose guideline into a versioned, testable artifact
that an AI judge (or human annotator) can consume to produce
reproducible 0/1 (or Likert) scores.

Run:  python annotation_guideline.py
"""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Sequence

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator


# ---------------------------------------------------------------------------
# 1. Rubric schema (versioned, serializable to YAML)
# ---------------------------------------------------------------------------

class ScaleType(str, Enum):
    BINARY = "binary"          # 0 / 1
    LIKERT_5 = "likert_5"      # 1..5
    LIKERT_3 = "likert_3"      # 1..3


class Criterion(BaseModel):
    """A single, atomic, unambiguously-scorable criterion."""

    id: str = Field(..., pattern=r"^[a-z][a-z0-9_]{1,40}$")
    name: str
    definition: str = Field(..., min_length=20)
    scale: ScaleType
    positive_examples: list[str] = Field(default_factory=list, min_length=1)
    negative_examples: list[str] = Field(default_factory=list, min_length=1)
    decision_rules: list[str] = Field(default_factory=list)
    edge_cases: dict[str, int] = Field(
        default_factory=dict,
        description="Mapping: edge-case description -> expected score",
    )

    @field_validator("positive_examples", "negative_examples")
    @classmethod
    def _no_empty(cls, v: list[str]) -> list[str]:
        if any(not s.strip() for s in v):
            raise ValueError("examples must be non-empty strings")
        return v


class Rubric(BaseModel):
    """A complete annotation guideline. Version it like a model."""

    rubric_id: str
    version: str = Field(..., pattern=r"^\d+\.\d+\.\d+$")  # semver
    task: str
    criteria: list[Criterion]
    global_rules: list[str] = Field(default_factory=list)

    def to_yaml(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                self.model_dump(mode="json"),
                f,
                sort_keys=False,
                allow_unicode=True,
            )

    @classmethod
    def from_yaml(cls, path: str) -> "Rubric":
        with open(path, "r", encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))


# ---------------------------------------------------------------------------
# 2. A concrete rubric: faithfulness for a RAG summarization task
# ---------------------------------------------------------------------------

RUBRIC_YAML = """
rubric_id: rag_summarization_faithfulness
version: 1.2.0
task: "Score whether a summary is faithful to a given source document."
global_rules:
  - "If the summary introduces information not present in the source, score 0."
  - "If you are uncertain, choose the lower score and add a note."
  - "Ignore stylistic preferences; judge content only."
criteria:
  - id: factual_consistency
    name: Factual Consistency
    definition: >
      Every factual claim in the summary must be entailed by the source.
      Paraphrasing is allowed; new facts are not.
    scale: binary
    positive_examples:
      - "Summary: 'The treaty was signed in 2015.' Source mentions 2015."
      - "Summary rephrases a source fact without adding entities or numbers."
    negative_examples:
      - "Summary invents a number, date, or named entity absent in source."
      - "Summary flips a negation (e.g., 'increased' vs 'decreased')."
    decision_rules:
      - "Numerals must match exactly unless the source is approximate."
      - "Negation polarity must be preserved."
    edge_cases:
      "Source says 'about 100', summary says 'roughly 100'": 1
      "Source is silent, summary asserts a fact": 0
"""

rubric = Rubric.from_yaml_string = Rubric.model_validate  # alias for brevity
rubric = Rubric.model_validate(yaml.safe_load(RUBRIC_YAML))


# ---------------------------------------------------------------------------
# 3. Structured judge prompt (guideline + few-shot in one place)
# ---------------------------------------------------------------------------

def render_judge_prompt(rubric: Rubric, source: str, response: str) -> str:
    """Embed the rubric into a judge prompt so the model sees guideline + examples."""
    crit = rubric.criteria[0]  # single-criterion example
    lines = [
        f"You are an evaluator. Follow the guideline EXACTLY.",
        f"Task: {rubric.task}",
        f"Criterion: {crit.name} ({crit.scale.value})",
        f"Definition: {crit.definition.strip()}",
        "",
        "Decision rules:",
        *[f"  - {r}" for r in crit.decision_rules],
        "",
        "Positive examples (score=1):",
        *[f"  + {e}" for e in crit.positive_examples],
        "",
        "Negative examples (score=0):",
        *[f"  - {e}" for e in crit.negative_examples],
        "",
        "Edge cases:",
        *[f"  ? {k} -> {v}" for k, v in crit.edge_cases.items()],
        "",
        "Global rules:",
        *[f"  * {r}" for r in rubric.global_rules],
        "",
        "--- Now evaluate ---",
        f"SOURCE:\n{source}",
        f"\nRESPONSE:\n{response}",
        "\nReturn JSON: {\"score\": <int>, \"reason\": \"<one sentence>\"}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Mocked LLM judge (replace with your provider; do NOT hardcode keys)
# ---------------------------------------------------------------------------

@dataclass
class JudgeOutput:
    score: int
    reason: str


JudgeFn = Callable[[str], JudgeOutput]


def mock_judge(prompt: str, seed: int = 0) -> JudgeOutput:
    """Deterministic stand-in. Real impl: call OpenAI / Anthropic / vLLM."""
    rng = random.Random(seed + len(prompt))
    score = 1 if "treaty" in prompt or "signed" in prompt else rng.choice([0, 1])
    return JudgeOutput(score=score, reason="mocked judgment")


# ---------------------------------------------------------------------------
# 5. Evaluation loop with decontamination & inter-judge agreement
# ---------------------------------------------------------------------------

@dataclass
class EvalSample:
    sample_id: str
    source: str
    response: str
    human_score: int | None = None  # optional gold


def run_judge(samples: Sequence[EvalSample], judge: JudgeFn) -> list[JudgeOutput]:
    return [judge(render_judge_prompt(rubric, s.source, s.response)) for s in samples]


def decontaminate(samples: Iterable[EvalSample], seen_ngrams: set[str]) -> list[EvalSample]:
    """Drop samples whose response shares >5 5-grams with the training set."""
    keep = []
    for s in samples:
        toks = s.response.lower().split()
        grams = {" ".join(toks[i:i+5]) for i in range(len(toks) - 4)}
        if len(grams & seen_ngrams) / max(len(grams), 1) < 0.2:
            keep.append(s)
    return keep


def percent_agreement(a: Sequence[int], b: Sequence[int]) -> float:
    assert len(a) == len(b) and len(a) > 0
    return sum(int(x == y) for x, y in zip(a, b)) / len(a)


def cohens_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    n = len(a)
    po = percent_agreement(a, b)
    pyes = ((sum(a) / n) + (sum(b) / n)) / 2
    pe = pyes**2 + (1 - pyes) ** 2
    return (po - pe) / (1 - pe) if pe != 1 else 1.0


def bootstrap_ci(
    metric: Callable[[Sequence[int], Sequence[int]], float],
    a: Sequence[int],
    b: Sequence[int],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(a)
    boots = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(metric([a[i] for i in idx], [b[i] for i in idx]))
    boots.sort()
    lo, hi = boots[int(alpha / 2 * n_boot)], boots[int((1 - alpha / 2) * n_boot)]
    return metric(a, b), lo, hi


# ---------------------------------------------------------------------------
# 6. Demo
# ---------------------------------------------------------------------------

def main() -> None:
    samples = [
        EvalSample("s1", "The treaty was signed in 2015 in Paris.",
                   "The treaty was signed in 2015.", human_score=1),
        EvalSample("s2", "The treaty was signed in 2015.",
                   "The treaty was signed in 2018 in Berlin.", human_score=0),
        EvalSample("s3", "Revenue grew 10% year-over-year.",
                   "Revenue grew 10% in Q3.", human_score=0),  # Q3 not in source
    ]

    # 1. Save rubric (version-controlled artifact)
    rubric.to_yaml("rubric_v1.2.0.yaml")

    # 2. Run two judges (different seeds) to measure self-consistency
    j1 = run_judge(samples, lambda p: mock_judge(p, seed=1))
    j2 = run_judge(samples, lambda p: mock_judge(p, seed=2))

    s1 = [o.score for o in j1]
    s2 = [o.score for o in j2]
    human = [s.human_score for s in samples]

    print("Judge-1 scores :", s1)
    print("Judge-2 scores :", s2)
    print("Human scores   :", human)

    for name, ref in [("judge1_vs_judge2", s2), ("judge1_vs_human", human)]:
        a = s1 if name.startswith("judge1") else s2
        m, lo, hi = bootstrap_ci(cohens_kappa, a, ref)
        print(f"{name:20s} kappa={m:.3f}  CI=[{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()