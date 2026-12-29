from dataclasses import dataclass
from typing import Callable
from .llm import LLM
from .agent import TinyAgent
from .memory import Memory
from .tools.native_tools import NativeTools
from .planning import NativeReAct

JUDGE_PROMPT = """You are grading an answer to a trivia question.

Question: {question}

Accepted answers (matching any one of them is enough):
{accepted}

Answer to grade:
<answer>
{prediction}
</answer>

Rules:
- PASS if the answer gives an accepted answer, even with different wording, a shorter or longer form of a name, or extra detail.
- FAIL if it gives a different answer, or contradicts the accepted answers.
- FAIL if it refuses, asks for clarification, or says the information is not available, even if it mentions an accepted answer along the way.
- Trust the accepted answers over your own knowledge.

Reply with only one word: PASS or FAIL."""

# Type hint for the scorers
Scorer = Callable[[str, dict], bool | float]

@dataclass
class Benchmark:
  name: str
  examples: list[dict]
  scorer: Callable


class Evaluator:
  """Run a TinyAgent over a Benchmark and aggregate the results."""

  def __init__(self, create_agent: Callable[[LLM], TinyAgent], llm: LLM):
    """Initialize with a function that creates a new agent instance."""
    self.create_agent = create_agent
    self.llm = llm

  def run(self, benchmark: Benchmark) -> dict:
    """Run the agent on each example in the benchmark and score the results."""

    # Run each example and collect results
    results = []
    for example in benchmark.examples:
      agent = self.create_agent(self.llm)
      prediction = agent.run(example["task"]) or ""
      passed = benchmark.scorer(prediction, example)
      results.append(
        {
          "prediction": prediction,
          "passed": passed,
        }
      )

    # Aggregate pass rate
    pass_rate = 0
    if results:
      pass_rate = sum(result["passed"] for result in results) / len(results)

    # Return detailed results and overall pass rate
    return {
      "name": benchmark.name,
      "pass_rate": pass_rate,
      "results": results,
    }

def create_agent(llm: LLM):
  """Create a new instance of TinyAgent"""
  return TinyAgent(
    llm=llm,
    memory=Memory(),
    tools=NativeTools(),
    planner=NativeReAct()
  )


# -- Metrics ---------------------
def recall_at_k(retrieved: list[str], relevant: set[str]) -> float:
  """Fraction of the relevant passages that were retrieved."""
  found = relevant.intersection(retrieved)
  return len(found) / len(relevant)


def pass_at_k(attempts: list[list[bool]]) -> float:
  """Fraction of questions answered correctly at least once in k attempts.

  Each inner list holds the k results for one question.
  """
  passed = [any(results) for results in attempts]
  return sum(passed) / len(passed)


def pass_hat_k(attempts: list[list[bool]]) -> float:
  """Fraction of questions answered correctly in all k attempts.

  Each inner list holds the k results for one question.
  """
  passed = [all(results) for results in attempts]
  return sum(passed) / len(passed)


def judge_scorer(
  judge: LLM, question: str, prediction: str, example: dict
) -> bool:
  """Whether an LLM judge accepts the prediction.

  `example["expected"]` is one accepted answer or a list of them.
  """
  accepted = example["expected"]
  if isinstance(accepted, str):
    accepted = [accepted]

  prompt = JUDGE_PROMPT.format(
    question=question,
    accepted="\n".join(f"- {answer}" for answer in accepted),
    prediction=prediction,
  )
  response = judge.generate([{"role": "user", "content": prompt}])

  verdict = (response.content or "").strip(" .*\n").upper()
  if verdict not in ("PASS", "FAIL"):
    raise ValueError(f"Unexpected judge reply: {response.content!r}")

  return verdict == "PASS"
