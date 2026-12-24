"""Test MCP Server that's taken from Chapter 5 Jupyter notebook"""

import requests
from mcp.server.mcpserver import MCPServer

# Initialize an MCP server
mcp = MCPServer("file_reader")

# Define and add our tools to the MCP server
@mcp.tool()
def read_markdown(path: str) -> str:
  """Read the content of a marchdown file."""
  return requests.get(path).text

# Run the server
def main():
  mcp.run(transport="stdio")

if __name__ == "__main__":
  main()