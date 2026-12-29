from .trajectory import Trajectory
from .llm import LLM, Response
from .memory import Memory
from .tools.tools import Tools
from .planning import ReAct
from .display import Display


class TinyAgent:
  """A minimal, modular, and educational agent framework."""

  def  __init__(
    self, 
    llm: LLM, 
    memory: Memory, 
    tools: Tools, 
    planner: ReAct,
    display: Display | None = None,
  ):
    self.llm = llm  # Ch 2, 3: Add LLM
    self.memory = memory  # Ch 4: Add Memory
    self.tools = tools  # Ch 5: Add Tools
    self.planner = planner  # Ch 6: Add Planning
    self.display = display  # Ch 10: Add Coding Agent display

    self.trajectory = Trajectory()

    # Build system prompt with all components
    system_prompt = "You are a helpful assistant.\n\n"
    system_prompt += self.planner.prompt
    system_prompt += self.tools.prompt
    self.memory.add("system", system_prompt)


  def run(self, task: str) -> str:
    """Run the agent on a task"""
    self.memory.add("user", task)
    self.trajectory.initialize(task)

    # *Autonomy* loop:
    for step in range(self.planner.max_steps):
      result = self._step()
      if result is not None:
        return result

    return "Max steps reached without completion."

  def _step(self) -> str | None:
    """Perform a single step."""
    # THOUGHT: Generate response and add to memory
    if self.display:
      self.display("thinking")
    response = self.llm.generate(
      self.memory.get_messages(), tools=self.tools.schemas
    )
    self.memory.add(
      "assistant", response.content, tool_call=response.tool_call
    )
    if self.display:
      self.display("response", response)
    
    # Tool parsing
    response = self.planner.parse(response)
    response = self.tools.parse(response)

    # ANSWER: Stopping mechanism
    if self.tools.is_done(response):
      self.trajectory.add(response)
      return response.content
    
    return self._execute_action(response)


  def _execute_action(self, response: Response) -> None:
    """Execute a tool action"""

    # ACTION: execute tools
    if self.display:
      self.display("tool_call", response)
    result = self.tools.execute(response)

    # OBSERVATION: add tool results to memory and display
    role, observation = self.tools.observation(result)
    self.memory.add(role, observation)
    self.trajectory.add(response, observation)
    if self.display:
      self.display("observation", observation)

    return None


