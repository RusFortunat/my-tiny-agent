import json
import urllib.request
import urllib.error
import pickle
import numpy as np
from pathlib import Path

from dataclasses import dataclass

@dataclass
class Response:
  """Structured response from LLM calls."""
  content: str = ""
  reasoning: str | None = None
  tool_call: dict | None = None
  metadata: dict | None = None

class LLM:
  def __init__(
    self,
    model: str,
    base_url: str = "http://localhost:11434/v1",
    api_key: str = "no_key",
    think: bool = False,
    temperature: float | None = None,
  ):
    """Initialize the LLM with the given model.""" 
    self.model = model
    self.base_url = base_url
    self.api_key = api_key
    self.think = think
    self.temperature = temperature

  def generate(
    self, messages: list[dict], tools: list | None = None  
  ) -> Response:
    """Generate a response from the LLM given a list of messages"""
    body = {
      "model": self.model,
      "messages": messages,
    }

    # Tools and Reasoning
    if tools:
      body["tools"] = tools
    
    if not self.think:
      body["reasoning_effort"] = "none"
    else: 
      body["reasoning_effort"] = "medium"

    if self.temperature is not None:
      body["temperature"] = self.temperature

    # POST to the OpenAI-compatible /chat/completions endpoint
    request = urllib.request.Request(
      f"{self.base_url}/chat/completions",
      data=json.dumps(body).encode(),
      headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {self.api_key}",
      },
    )
    
    try:
      with urllib.request.urlopen(request) as response:
        data = json.loads(response.read())
    except urllib.error.HTTPError as error:
      raise RuntimeError(f"LLM request failed: {error.read().decode()}") from error

    # Extract message, tool_call, and metadata
    message = data["choices"][0]["message"]
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    tool_calls = message.get("tool_calls")
    tool_call = tool_calls[0] if tool_calls else None
    metadata = {
      "model": data["model"],
      "prompt_tokens": data["usage"]["prompt_tokens"],
      "completion_tokens": data["usage"]["completion_tokens"],
    }

    # Format as Reponse dataclass
    return Response(
      content=message.get("content"),
      reasoning=reasoning,
      tool_call=tool_call,
      metadata=metadata,
    )


class EmbeddingModel:
  """Generate embeddings."""

  def __init__(
      self,
      model: str,
      base_url: str = "http://localhost:11434/v1"
  ):
    """Initialize the embedding model with the given model."""
    self.model = model
    self.base_url = base_url

  def embed(self, text: str) -> list[float]:
    """Convert text into a numerical vector."""
    request = urllib.request.Request(
      f"{self.base_url}/embeddings",
      data=json.dumps({"model": self.model, "input": text}).encode(),
      headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as resp:
      response = json.loads(resp.read())

    # Extract and return the embedding
    return response["data"][0]["embedding"]

  
class CachedEmbeddingModel(EmbeddingModel):
  """Embeds the documents once, for all memories, and keeps the vectors on disk."""

  def __init__(self, model: str, path: Path):
    super().__init__(model)
    self.path = path
    self.vectors = pickle.loads(path.read_bytes()) if path.exists() else {}

  def preload(self, texts: list[str]) -> None:
    missing = set(texts) - self.vectors.keys()
    for text in missing:
      self.vectors[text] = np.array(super().embed(text), dtype=np.float32)
    if missing:
      self.path.write_bytes(pickle.dumps(self.vectors))

  def embed(self, text: str) -> list[float]:
    # Questions are not preloaded, so their embedding counts towards the search time
    if text in self.vectors:
      return self.vectors[text].tolist()
    return super().embed(text)