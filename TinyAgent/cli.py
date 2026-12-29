from .agent import TinyAgent
from .llm import LLM
from .tools.native_tools import NativeTools
from .tools.toolbox import *
from .planning import NativeReAct
from .memory import Memory
from .display import Display

NAME = """
██████ ██ ███  ██ ██  ██   ▄████▄  ▄████  ██████ ███  ██ ██████
  ██   ██ ██ ▀▄██  ▀██▀    ██▄▄██ ██  ▄▄▄ ██▄▄   ██ ▀▄██   ██
  ██   ██ ██   ██   ██     ██  ██  ▀███▀  ██▄▄▄▄ ██   ██   ██
"""  # ANSI Compact

def main():
  import shutil

  print(f"\n{NAME}\n")

  # Coding Agent
  tools = NativeTools(requires_approval=["write_file", "execute_python"])
  tools.add_tool("read_file", read_file)
  tools.add_tool("list_files", list_files)
  tools.add_tool("write_file", write_file)
  tools.add_tool("execute_python", execute_python)

  agent = TinyAgent(
    llm=LLM(model="gemma4:e4b"), 
    tools=tools, 
    memory=Memory(),
    planner=NativeReAct(),
    display=Display()
  )

  while True:
    try:
      query = input().strip()
      print("\033[0m")
    except (KeyboardInterrupt, EOFError):
      print("\033[0m", end="")
      break
    if not query or query.lower() in ("exit", "quit"):
      break
    try:
      agent.run(query)
    except Exception as e:
      print(f"ERROR: {e}\n")


if __name__ == "__main__":
  main()