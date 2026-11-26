"""
Layer 1: Semantic Cache
Speed multiplier - skip LLMs on repeated questions using semantic similarity
"""

import json
import re
import numpy as np
from typing import Optional, Dict, Any, Set
from redis import Redis
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import date, datetime
from decimal import Decimal

_NUMBER_WORDS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

_SYNONYMS = {
    "spender": "customer",
    "spenders": "customers",
    "buyer": "customer",
    "buyers": "customers",
    "purchaser": "customer",
    "purchasers": "customers",
    "client": "customer",
    "clients": "customers",
    "expenditure": "spending",
    "expenditures": "spending",
    "expense": "spending",
    "expenses": "spending",
    "spent": "spending",
    "spend": "spending",
}

_STOPWORDS = {
    "a", "an", "and", "along", "are", "based", "be", "by", "find", "for", "from",
    "give", "in", "is", "list", "me", "most", "my", "name", "names", "of", "on",
    "our", "please", "show", "the", "their", "to", "top", "total", "was", "were",
    "what", "which", "who", "with",
}


def normalize_cache_query(text: str) -> str:
    """Fold number words and a few synonyms so paraphrases embed closer together."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    words = []
    for word in cleaned.split():
        word = _NUMBER_WORDS.get(word, word)
        word = _SYNONYMS.get(word, word)
        words.append(word)
    return " ".join(words)


def _query_numbers(text: str) -> Set[str]:
    return set(re.findall(r"\d+", text or ""))


def _content_tokens(text: str) -> Set[str]:
    return {
        word for word in (text or "").split()
        if word not in _STOPWORDS and not word.isdigit() and len(word) > 2
    }


def queries_compatible(left: str, right: str, similarity: float, threshold: float) -> bool:
    """Accept a paraphrase only when the numbers and the subject still agree."""
    if similarity < threshold:
        return False
    if _query_numbers(left) != _query_numbers(right):
        return False
    left_tokens = _content_tokens(left)
    right_tokens = _content_tokens(right)
    if left_tokens and right_tokens and left_tokens.isdisjoint(right_tokens):
        return False
    return True

class CustomJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle dates and decimals from the database."""
    def default(self, obj):
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        if isinstance(obj, Decimal):
            return float(obj)
        return super().default(obj)

class SemanticCache:
    """
    Semantic cache that stores query embeddings and returns cached answers
    if similarity exceeds threshold.
    """

    def __init__(
        self,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        redis_db: int = 0,
        ttl_seconds: int = 3600,
        similarity_threshold: float = 0.80,
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize the semantic cache.

        Args:
            redis_host: Redis server host
            redis_port: Redis server port
            redis_db: Redis database number
            ttl_seconds: Time-to-live for cached entries
            similarity_threshold: Minimum cosine similarity to return cached result
            embedding_model: Sentence transformer model name
        """
        self.redis_client = Redis(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            decode_responses=False  # We need bytes for numpy arrays
        )
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self.model = SentenceTransformer(embedding_model)

    def _embed(self, text: str) -> np.ndarray:
        """Generate embedding for text using sentence transformers."""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding

    def _cache_key(self, query: str, scope: Optional[str] = None) -> str:
        """Build a Redis key. A scope keeps one user's files separate from another's."""
        import hashlib
        digest = hashlib.md5(query.encode()).hexdigest()
        if not scope:
            return f"cache:{digest}"
        scope_digest = hashlib.md5(scope.encode()).hexdigest()
        return f"cache:{scope_digest}:{digest}"

    def _key_prefix(self, scope: Optional[str]) -> str:
        import hashlib
        if not scope:
            return "cache:"
        return f"cache:{hashlib.md5(scope.encode()).hexdigest()}:"

    def _compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """Compute cosine similarity between two embeddings."""
        embedding1 = embedding1.reshape(1, -1)
        embedding2 = embedding2.reshape(1, -1)
        return cosine_similarity(embedding1, embedding2)[0][0]

    def get(self, query: str, scope: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Return the closest cached answer in this scope when it is the same request.

        Args:
            query: The user query to check
            scope: User and selected files. Entries outside this scope are ignored.
        """
        normalized = normalize_cache_query(query)
        query_embedding = self._embed(normalized)
        best = None
        best_similarity = -1.0
        best_key = None

        for key in self.redis_client.scan_iter(match=self._key_prefix(scope) + "*"):
            cached_data = self.redis_client.get(key)
            if not cached_data:
                continue
            try:
                cached = json.loads(cached_data)
                if "embedding" not in cached:
                    continue
                similarity = float(self._compute_similarity(
                    query_embedding,
                    np.array(cached["embedding"]),
                ))
                if not queries_compatible(
                    normalized,
                    cached.get("query", ""),
                    similarity,
                    self.similarity_threshold,
                ):
                    continue
                if similarity > best_similarity:
                    best = cached
                    best_similarity = similarity
                    best_key = key
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue

        if best is None or best_key is None:
            return None

        self.redis_client.expire(best_key, self.ttl_seconds)
        best["cache_hit"] = True
        best["similarity"] = best_similarity
        return best

    def get_exact(self, query: str) -> Optional[Dict[str, Any]]:
        """Get a cached response by exact query token match (no semantic similarity)."""
        cache_key = self._cache_key(query)
        cached_data = self.redis_client.get(cache_key)
        if not cached_data:
            return None

        try:
            cached = json.loads(cached_data)
            cached["cache_hit"] = True
            cached["similarity"] = 1.0
            self.redis_client.expire(cache_key, self.ttl_seconds)
            return cached
        except (json.JSONDecodeError, KeyError):
            return None

    def set(
        self,
        query: str,
        answer: str,
        metadata: Optional[Dict[str, Any]] = None,
        scope: Optional[str] = None,
    ) -> bool:
        """
        Store a query-answer pair in the cache.

        Args:
            query: The user query
            answer: The generated answer
            metadata: Optional additional metadata to store
            scope: User and selected files this answer belongs to

        Returns:
            True if stored successfully
        """
        normalized = normalize_cache_query(query)
        embedding = self._embed(normalized)

        cache_entry = {
            "query": normalized,
            "original_query": query,
            "answer": answer,
            "embedding": embedding.tolist(),
            "metadata": metadata or {}
        }

        cache_key = self._cache_key(normalized, scope)

        self.redis_client.setex(
            cache_key,
            self.ttl_seconds,
            json.dumps(cache_entry, cls=CustomJSONEncoder)
        )
        return True

    def set_exact(
        self,
        query: str,
        answer: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Store a cache entry by exact token match without embedding generation."""
        cache_entry = {
            "query": query,
            "answer": answer,
            "metadata": metadata or {},
        }

        cache_key = self._cache_key(query)
        self.redis_client.setex(
            cache_key,
            self.ttl_seconds,
            json.dumps(cache_entry, cls=CustomJSONEncoder)
        )
        return True

    def clear(self) -> int:
        """Clear all cached entries. Returns count of deleted keys."""
        count = 0
        for key in self.redis_client.scan_iter("cache:*"):
            self.redis_client.delete(key)
            count += 1
        return count

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        keys = list(self.redis_client.scan_iter("cache:*"))
        return {
            "total_entries": len(keys),
            "ttl_seconds": self.ttl_seconds,
            "similarity_threshold": self.similarity_threshold
        }

    def is_healthy(self) -> bool:
        """Check if Redis connection is healthy."""
        try:
            self.redis_client.ping()
            return True
        except Exception:
            return False


# Factory function for creating cache from config
def create_semantic_cache(config: Dict[str, Any]) -> SemanticCache:
    """Create a SemanticCache instance from configuration."""
    cache_config = config.get("semantic_cache", {})
    return SemanticCache(
        redis_host=config.get("redis_host", "localhost"),
        redis_port=config.get("redis_port", 6379),
        redis_db=config.get("redis_db", 0),
        ttl_seconds=cache_config.get("ttl_seconds", 3600),
        similarity_threshold=cache_config.get("similarity_threshold", 0.80),
        embedding_model=cache_config.get("embedding_model", "all-MiniLM-L6-v2")
    )


if __name__ == "__main__":
    # Example usage
    cache = SemanticCache()

    # Test connectivity
    if cache.is_healthy():
        print("Redis connection: OK")
        print(f"Cache stats: {cache.get_stats()}")
    else:
        print("Warning: Redis not connected. Run: docker run -d -p 6379:6379 redis")
