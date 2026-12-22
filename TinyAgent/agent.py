from .trajectory import Trajectory
from .llm import LLM


class TinyAgent:
  """A minimal, modular, and educational agent framework."""

  def  __init__(self, llm: LLM):
    self.llm = llm  # Ch 2, 3: Add LLM
    self.memory = None  # Ch 4: Add Memory
    self.tools = None  # Ch 5: Add Tools
    self.planner = None  # Ch 6: Add Planning

    self.trajectory = Trajectory()


  def run(self, task: str) -> str:
    """Run the agent on a task"""
    self.trajectory.initialize(task)
    return self._step(task)


  def _step(self, task: str) -> str:
    """Perform a single step."""
    messages = [{"role": "user", "content": task}]
    response = self.llm.generate(messages)
    self.trajectory.add(response)
    
    return response.content


  def _execute_action(self, action: str) -> str:
    """Execute a tool action"""
    # Placeholder - will be implemented in later chapters
    return f"Executed action: {action}"


