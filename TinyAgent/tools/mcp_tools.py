import sys
import asyncio
from pathlib import Path

from .tools import Tools
from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp import ClientSession
from mcp.types import TextContent

SERVER_PATH = str(Path(__file__).parents[1] / "mcp" / "mcp_server.py")

def _describe_tool(tool) -> str:
    """Combine a tool's description with its parameter names and types."""
    params = ", ".join(
      f"{name}: {spec.get('type', 'any')}"
      for name, spec in tool.input_schema.get("properties", {}).items()
    )
    return f"{tool.description or ''} Usage: {tool.name}({params})"

class MCPTools(Tools):
  """MCP-based tool registry that extends Tools."""

  def __init__(self):
    super().__init__()
    self._load_mcp_tools()

  def _get_server_params(self):
    return StdioServerParameters(command=sys.executable, args=[SERVER_PATH])

  def _load_mcp_tools(self):
    """Fetch tools from MCP server and register them."""

    # Fetch the list of tools from the MCP server
    async def fetch():
      async with stdio_client(self._get_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
          await session.initialize()
          tools = await session.list_tools()
          return tools.tools

    mcp_tools = asyncio.run(fetch())

    # Register each MCP tool using parent's add_tool
    for tool in mcp_tools:
      self.add_tool(
        name=tool.name,
        func=self._make_tool_caller(tool.name),
        description=_describe_tool(tool),
      )

  def _make_tool_caller(self, name: str):
    """Create a callable that invokes the MCP tool."""

    def caller(**kwargs):
      return asyncio.run(self._call_tool(name, kwargs))

    return caller


  async def _call_tool(self, name: str, args: dict) -> str:
    """Call a tool on the MCP server."""
    async with stdio_client(self._get_server_params()) as (read, write):
      async with ClientSession(read, write) as session:
        await session.initialize()
        result = await session.call_tool(name, args)
        return "\n".join(
          block.text for block in result.content if isinstance(block, TextContent)
        )