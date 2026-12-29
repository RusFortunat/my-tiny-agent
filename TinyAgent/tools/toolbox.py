import random
import requests
import sys
import subprocess
from pathlib import Path

# -- TinyAgent book tools -----------------
def add(a: str, b: str) -> float:
  return float(a) + float(b)

def subtract(a: str, b: str) -> float:
  return float(a) - float(b)

def multiply(a: str, b: str) -> float:
  return float(a) * float(b)

def get_weather(location: str) -> str:
  temperature = random.randint(10, 30)
  status = random.choice(["Sunny", "Cloudy", "Rainy"])
  return f"Weather is {location}: {status}, {temperature}℃"

def read_file(path: str) -> str:
  """Rerad a file's contents."""
  target = Path(path)
  if not target.exists():
    return f"Error: '{path}' not found."
  return target.read_text(encoding="utf-8")

def list_files(directory: str = ".") -> str:
  """List files in a directory."""
  target = Path(directory)
  if not target.is_dir():
    return f"Error: '{directory}' is not a directory."
  entries = sorted(target.iterdir())
  return "\n".join(p.name + ("/" if p.is_dir() else "") for p in entries) or "(empty)"

def write_file(path: str, content: str) -> str:
  """Write content to a file."""
  target = Path(path)
  target.parent.mkdir(parents=True, exist_ok=True)
  target.write_text(content, encoding="utf-8")
  return f"Written to '{path}'."

def execute_python(code: str) -> str:
  """Execute Python code and return output."""
  try:
    result = subprocess.run(
      [sys.executable, "-c", code],
      capture_output=True,
      text=True,
      timeout=60, # change id needed
    )
  except subprocess.TimeoutExpired:
    return "Error: Code execution timed out (60s limit)"

  if result.returncode != 0:
    return (
      f"Exit code {result.returncode}\n"
      f"STDOUT:\n{result.stdout}\n"
      f"STDERR:\n{result.stderr}"
    ).strip()
  
  return result.stdout.strip() or "(no output)"

# -- My tools -----------------
def search_wikipedia(query: str) -> str:
  """Search Wikipedia and return the introductions of the best matching articles."""
  response = requests.get(
    "https://en.wikipedia.org/w/api.php",
    params={
      "action": "query",
      "format": "json",
      "generator": "search",
      "gsrsearch": query,
      "gsrlimit": 3,
      "prop": "extracts",
      "exintro": 1,
      "explaintext": 1,
    },
    headers={"User-Agent": "tiny-agent/0.1"},
    timeout=10,
  )
  response.raise_for_status()

  pages = response.json().get("query", {}).get("pages", {}).values()
  pages = sorted(pages, key=lambda page: page["index"])
  articles = [f"# {page['title']}\n{page.get('extract', '')}" for page in pages]
  return "\n\n".join(articles) or "No articles found."