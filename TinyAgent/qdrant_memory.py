"""Long-term memory backed by the Qdrant vector database.

Start the Qdrant server first:
  docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant

Install the client:
  pip install -e ".[qdrant]"
"""
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models
from .llm import EmbeddingModel

from .memory import Memory, Role

QDRANT_URL = "http://localhost:6333"
COLLECTION = "tiny_agent"
EMBEDDING_MODEL = EmbeddingModel(model="embeddinggemma") 
BATCH_SIZE = 500  # keeps each upload well below Qdrant's 32 MB request limit

# Hybrid search
KEYWORD_MODEL = "Qdrant/bm25"  # downloaded by FastEmbed on first use
KEYWORD_VECTOR = "bm25"
HYBRID_CANDIDATES = 20  # results taken from each search before merging them


class QdrantRAGMemory(Memory):
  """RAG memory where Qdrant stores and searches the documents.

  Documents stay in the collection between runs, so `documents` can be omitted
  to reuse the ones stored earlier.

  With `hybrid`, documents also get a BM25 keyword vector, and a search merges the
  results by meaning with the results by keywords. A collection has to be created
  with `hybrid` to support it, but can then be searched either way.
  """

  def __init__(
    self,
    documents: list[str] | None = None,
    collection: str = COLLECTION,
    embedding_model: EmbeddingModel = EMBEDDING_MODEL,
    url: str = QDRANT_URL,
    top_k: int = 3,
    hybrid: bool | None = False,
  ):
    super().__init__()
    self.collection = collection
    self.embedding_model = embedding_model
    self.client = QdrantClient(url=url)
    self.top_k = top_k
    self.hybrid = hybrid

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
    """Embed the documents and store them in Qdrant, one batch at a time."""
    for start in range(0, len(documents), BATCH_SIZE):
      batch = documents[start:start + BATCH_SIZE]
      points = [
        models.PointStruct(
          # Same text gives the same id, so re-adding a document does not duplicate it
          id=str(uuid5(NAMESPACE_URL, document)),
          vector=self._vectors(document),
          payload={"text": document},
        )
        for document in batch
      ]
      self.client.upsert(self.collection, points=points, wait=True)

  def search(self, query: str) -> list[str]:
    """Return the top-k documents most similar to the query."""
    embedding = self.embedding_model.embed(query)
    if self.hybrid:
      result = self._hybrid_query(query, embedding)
    else:
      result = self.client.query_points(
        self.collection, query=embedding, limit=self.top_k
      )

    return [point.payload["text"] for point in result.points if point.payload]

  # --- Helpers ---

  def _hybrid_query(self, query: str, embedding: list[float]) -> models.QueryResponse:
    """Search by meaning and by keywords, and merge both with Reciprocal Rank Fusion."""
    by_meaning = models.Prefetch(query=embedding, limit=HYBRID_CANDIDATES)
    by_keywords = models.Prefetch(
      query=models.Document(text=query, model=KEYWORD_MODEL),
      using=KEYWORD_VECTOR,
      limit=HYBRID_CANDIDATES,
    )
    return self.client.query_points(
      self.collection,
      prefetch=[by_meaning, by_keywords],
      query=models.FusionQuery(fusion=models.Fusion.RRF),
      limit=self.top_k,
    )

  def _vectors(self, document: str) -> list[float] | dict:
    """Return the embedding, plus the keyword vector if the memory is hybrid."""
    embedding = self.embedding_model.embed(document)
    if not self.hybrid:
      return embedding

    keywords = models.Document(text=document, model=KEYWORD_MODEL)
    return {"": embedding, KEYWORD_VECTOR: keywords}

  def _create_collection(self) -> None:
    """Create the collection, unless it already exists."""
    if self.client.collection_exists(self.collection):
      return

    keyword_config = None
    if self.hybrid:
      # IDF makes rare words count more than common ones
      keyword_config = {
        KEYWORD_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
      }

    self.client.create_collection(
      self.collection,
      vectors_config=models.VectorParams(
        size=len(self.embedding_model.embed(self.embedding_model.model)),
        distance=models.Distance.COSINE,
      ),
      sparse_vectors_config=keyword_config,
    )
