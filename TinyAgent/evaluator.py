from dataclasses import dataclass
from typing import Callable
from .llm import LLM
from .agent import TinyAgent
from .memory import Memory
from .tools.native_tools import NativeTools
from .planning import NativeReAct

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