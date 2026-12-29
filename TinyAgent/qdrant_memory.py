"""Long-term memory backed by the Qdrant vector database.

Start the Qdrant server first:
  docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant

Install the client:
  pip install -e ".[qdrant]"
"""
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from .memory import Memory, Role

QDRANT_URL = "http://localhost:6333"
COLLECTION = "tiny_agent"
# Downloaded by FastEmbed on first use, then runs locally in this process
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 3


class QdrantRAGMemory(Memory):
  """RAG memory where Qdrant stores and searches the documents.

  Documents stay in the collection between runs, so `documents` can be omitted
  to reuse the ones stored earlier.
  """

  def __init__(
    self,
    documents: list[str] | None = None,
    collection: str = COLLECTION,
    embedding_model: str = EMBEDDING_MODEL,
    url: str = QDRANT_URL,
  ):
    super().__init__()
    self.collection = collection
    self.embedding_model = embedding_model
    self.client = QdrantClient(url=url)

    self._create_collection()
    if documents:
      self.add_documents(documents)

  def add(self, role: str, content: str, tool_call: dict | None = None, **kwargs) -> None:
    # Augment user queries with retrieved context before storing
    if role == Role.USER:
      context = "\n".join(self.search(content))
      content = f"""Context:
      {context}

      Question: {content}"""

    super().add(role, content, tool_call, **kwargs)

  def add_documents(self, documents: list[str]) -> None:
    """Embed the documents and store them in Qdrant."""
    points = [
      models.PointStruct(
        # Same text gives the same id, so re-adding a document does not duplicate it
        id=str(uuid5(NAMESPACE_URL, document)),
        vector=self._embeddable(document),
        payload={"text": document},
      )
      for document in documents
    ]
    self.client.upsert(self.collection, points=points, wait=True)

  def search(self, query: str) -> list[str]:
    """Return the top-k documents most similar to the query."""
    result = self.client.query_points(
      self.collection,
      query=self._embeddable(query),
      limit=TOP_K,
    )
    return [point.payload["text"] for point in result.points if point.payload]

  # --- Helpers ---

  def _create_collection(self) -> None:
    """Create the collection, unless it already exists."""
    if self.client.collection_exists(self.collection):
      return

    self.client.create_collection(
      self.collection,
      vectors_config=models.VectorParams(
        size=self.client.get_embedding_size(self.embedding_model),
        distance=models.Distance.COSINE,
      ),
    )

  def _embeddable(self, text: str) -> models.Document:
    """Wrap text so that the Qdrant client embeds it with FastEmbed."""
    return models.Document(text=text, model=self.embedding_model)
