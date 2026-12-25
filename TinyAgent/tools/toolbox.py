import random
import requests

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