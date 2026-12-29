import json
from typing import Any, Callable
from ..llm import Response

class Tools:
  """Tool registry for the Agent."""

  def __init__(self, requires_approval: list[str] = []):
    """Initialize and select tools that require approval before execution."""
    self.registry = {}
    self.requires_approval = requires_approval

  def add_tool(self, name: str, func: Callable, description: str | None = None): 
    """Register a tool that the Agent can use.
    
       Arguments:
        name: The name of the tool.
        func: The function implementing the tool.
        description: A description of the tool.
    """
    self.registry[name] = {"function": func, "description": description}

  @property
  def schemas(self) -> list[dict] | None:
    """Used only for native tool-calling"""
    return None

  @property
  def descriptions(self):
    """Get descriptions of all registered tools."""
    return "\n".join(
      f"`{tool}`: {self.registry[tool]['description']}" for tool in self.registry
    )

  @property
  def prompt(self):
    return f"""
      # Tools

      If needed, you can only use the following tools to assist you in completing tasks:

      {self.descriptions}

      To use a tool, respond with JSON: {{"tool": "name", "kwargs": {{"param": "value"}}}}
      """

  #TODO: won't work with complex JSON structures -- fixed by NativeTools?
  def parse(self, response: Response) -> Response:
    """Parse a JSON tool call from text."""
    text = response.content

    if '"tool":' in text or '"tool:"' in text:
      start, end = text.find("{"), text.rfind("}") + 1
      tool_call = json.loads(text[start:end])

      # Add the parsed tool call to the response
      return Response(
        content=response.content,
        reasoning=response.reasoning,
        tool_call=tool_call
      )

    return response

  def execute(self, response: Response) -> Any:
    """Run a registered tool.
        
      Arguments:
        tool_call: A parsed tool call dict with "tool" and "kwargs" keys.
    """
    tool_call: Any = response.tool_call
    name, kwargs = tool_call["tool"], tool_call.get("kwargs", {})

    # @deprecated 
    # Human-in-the-loop: ask before runningdangerous tools
    if name in self.registry and name in self.requires_approval:
      resp = input(f"Allow {name}? [y/N] ").strip().lower()
      if resp not in ("y", "yes"):
        return f"Tool '{name}' was denied by the user."

    # Handle registered tools
    if name in self.registry:
      tool_func = self.registry[name]["function"]
      return tool_func(**kwargs)

    return f"Tool '{name}' not found."

  # return "user" because right now there is no native Tool calling
  def observation(self, result) -> tuple[str, str]:
    """Return the observation as a user."""
    return "user", f"OBSERVATION: {result}"

  def is_done(self, response: Response) -> bool:
    """The `TinyAgent` is done if there is no tool call,
    or if it uyses the `final_answer` tool."""
    if not response.tool_call:
      return True
    
    if response.tool_call["tool"] == "final_answer":
      response.content = response.tool_call.get("kwargs", "")
      return True

    return False

