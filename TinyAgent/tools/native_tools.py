import json
import inspect
from typing import Callable

from ..llm import Response
from .tools import Tools

# Convert specific types to string descriptions
TYPE_MAP = {
    str: "string", int: "integer", float: "number", 
    bool: "boolean", list: "array", dict: "object"
}

def tool_to_schema(function: Callable) -> dict:
  """Convert a Python function to an OpenAI-style tool schema."""
  signature = inspect.signature(function)

  # Extract meatadata
  properties, required = {}, []
  for name, parameter in signature.parameters.items():
    properties[name] = {"type": TYPE_MAP.get(parameter.annotation, "string")}
    if parameter.default is inspect.Parameter.empty:
      required.append(name)

  # Fill schema
  schema = {
    "type": "function",
    "function": {
      "name": function.__name__,
      "description": inspect.getdoc(function),
      "parameters": {
        "type": "object",
        "properties": properties,
        "required": required,
      },
    },
  }

  return schema

class NativeTools(Tools):
  """Tool registry using native function calling."""

  @property
  def schemas(self) -> list[dict] | None:
    """Return tool functions for native function calling."""
    return [
      tool_to_schema(tool["function"]) for tool in self.registry.values()
    ]

  @property
  def prompt(self) -> str:
    """Empty because we don't need a prompt for native tool calling."""
    return ""

  def parse(self, response: Response) -> Response:
    """Parse a tool call."""
    # If there's no tool call, return the response as is
    if not response.tool_call:
      return response

    # Extract the tool name and arguments from the tool call
    args = response.tool_call["function"]["arguments"]
    if isinstance(args, str):
      args = json.loads(args)
    tool_call = {
      "tool": response.tool_call["function"]["name"],
      "kwargs": args,
    }

    # Add the parsed tool call to the response
    return Response(
      content=response.content,
      reasoning=response.reasoning,
      tool_call=tool_call,
    )

  def observation(self, result: str) -> tuple[str, str]:
    """Native tool resutls use the 'tool' role."""
    return "tool", str(result)

  def is_done(self, response: Response) -> bool:
    """No tool call means the `TinyAgent` is done."""
    return not response.tool_call