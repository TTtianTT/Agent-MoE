"""
L4 Cache for Agent-MoE.

Caches tool results, sandbox executions, and embeddings for
reproducibility and cost control.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


# =============================================================================
# Cache Entry
# =============================================================================


@dataclass
class CacheEntry(Generic[T]):
    """A single cache entry.

    Attributes:
        key: Cache key
        value: Cached value
        timestamp: When entry was created
        ttl: Time-to-live in seconds (None = no expiry)
        metadata: Additional metadata
    """

    key: str
    value: T
    timestamp: float = field(default_factory=time.time)
    ttl: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_expired(self, current_time: Optional[float] = None) -> bool:
        """Check if entry has expired."""
        if self.ttl is None:
            return False
        current_time = current_time or time.time()
        return (current_time - self.timestamp) > self.ttl


# =============================================================================
# In-Memory Cache
# =============================================================================


class InMemoryCache(Generic[T]):
    """Simple in-memory LRU cache."""

    def __init__(
        self,
        max_size: int = 1000,
        default_ttl: Optional[float] = None,
    ):
        """Initialize the cache.

        Args:
            max_size: Maximum number of entries
            default_ttl: Default TTL for entries
        """
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._cache: dict[str, CacheEntry[T]] = {}
        self._access_order: list[str] = []
        self._hits = 0
        self._misses = 0

    def _make_key(self, key_data: Any) -> str:
        """Create a cache key from data."""
        if isinstance(key_data, str):
            return hashlib.sha256(key_data.encode()).hexdigest()[:16]
        return hashlib.sha256(
            json.dumps(key_data, sort_keys=True).encode()
        ).hexdigest()[:16]

    def get(self, key: str) -> Optional[T]:
        """Get value from cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None
        """
        entry = self._cache.get(key)

        if entry is None:
            self._misses += 1
            return None

        if entry.is_expired():
            self._cache.pop(key, None)
            if key in self._access_order:
                self._access_order.remove(key)
            self._misses += 1
            return None

        # Update access order (LRU)
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)

        self._hits += 1
        return entry.value

    def set(
        self,
        key: str,
        value: T,
        ttl: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Set value in cache.

        Args:
            key: Cache key
            value: Value to cache
            ttl: TTL override
            metadata: Additional metadata
        """
        # Evict if at capacity
        while len(self._cache) >= self.max_size and self._access_order:
            oldest_key = self._access_order.pop(0)
            self._cache.pop(oldest_key, None)

        entry = CacheEntry(
            key=key,
            value=value,
            ttl=ttl if ttl is not None else self.default_ttl,
            metadata=metadata or {},
        )

        self._cache[key] = entry

        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)

    def clear(self) -> None:
        """Clear all entries."""
        self._cache.clear()
        self._access_order.clear()

    @property
    def size(self) -> int:
        """Get number of entries."""
        return len(self._cache)

    @property
    def hit_rate(self) -> float:
        """Get cache hit rate."""
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        return {
            "size": self.size,
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self.hit_rate,
        }


# =============================================================================
# Embedding Cache
# =============================================================================


class EmbeddingCache:
    """On-disk cache for embeddings.

    Uses SQLite for persistent storage with optional in-memory caching.
    """

    def __init__(
        self,
        cache_dir: str = ".cache/embeddings",
        in_memory_size: int = 500,
    ):
        """Initialize the embedding cache.

        Args:
            cache_dir: Directory for cache files
            in_memory_size: Size of in-memory cache
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._db_path = self.cache_dir / "embeddings.db"
        self._in_memory = InMemoryCache[list[float]](max_size=in_memory_size)

        self._init_db()

    def _init_db(self) -> None:
        """Initialize the SQLite database."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    key TEXT PRIMARY KEY,
                    embedding BLOB,
                    timestamp REAL,
                    model TEXT
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp
                ON embeddings(timestamp)
            """)
            conn.commit()

    def _text_to_key(self, text: str) -> str:
        """Convert text to cache key."""
        return hashlib.sha256(text.encode()).hexdigest()[:32]

    def get(self, text: str) -> Optional[list[float]]:
        """Get embedding from cache.

        Args:
            text: Text that was embedded

        Returns:
            Embedding vector or None
        """
        key = self._text_to_key(text)

        # Check in-memory first
        result = self._in_memory.get(key)
        if result is not None:
            return result

        # Check disk
        try:
            with sqlite3.connect(self._db_path) as conn:
                cursor = conn.execute(
                    "SELECT embedding FROM embeddings WHERE key = ?",
                    (key,),
                )
                row = cursor.fetchone()

                if row is not None:
                    embedding = pickle.loads(row[0])
                    # Add to in-memory cache
                    self._in_memory.set(key, embedding)
                    return embedding

        except Exception as e:
            logger.warning(f"Error reading from embedding cache: {e}")

        return None

    def set(
        self,
        text: str,
        embedding: list[float],
        model: str = "",
    ) -> None:
        """Store embedding in cache.

        Args:
            text: Text that was embedded
            embedding: Embedding vector
            model: Model used for embedding
        """
        key = self._text_to_key(text)

        # Store in-memory
        self._in_memory.set(key, embedding)

        # Store on disk
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO embeddings
                    (key, embedding, timestamp, model)
                    VALUES (?, ?, ?, ?)
                    """,
                    (key, pickle.dumps(embedding), time.time(), model),
                )
                conn.commit()

        except Exception as e:
            logger.warning(f"Error writing to embedding cache: {e}")

    def clear(self) -> None:
        """Clear all cached embeddings."""
        self._in_memory.clear()

        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute("DELETE FROM embeddings")
                conn.commit()
        except Exception as e:
            logger.warning(f"Error clearing embedding cache: {e}")

    @property
    def size(self) -> int:
        """Get total number of cached embeddings."""
        try:
            with sqlite3.connect(self._db_path) as conn:
                cursor = conn.execute("SELECT COUNT(*) FROM embeddings")
                return cursor.fetchone()[0]
        except Exception:
            return 0

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        return {
            "disk_size": self.size,
            "in_memory": self._in_memory.get_stats(),
        }


# =============================================================================
# Tool Result Cache
# =============================================================================


class ToolResultCache:
    """Cache for tool execution results.

    Supports caching of sandbox executions, web search results, etc.
    """

    def __init__(
        self,
        cache_dir: str = ".cache/tools",
        max_memory_entries: int = 200,
        default_ttl: Optional[float] = 3600.0,  # 1 hour default
    ):
        """Initialize the tool cache.

        Args:
            cache_dir: Directory for cache files
            max_memory_entries: Max in-memory entries
            default_ttl: Default TTL for entries
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._db_path = self.cache_dir / "tools.db"
        self._in_memory = InMemoryCache[dict[str, Any]](
            max_size=max_memory_entries,
            default_ttl=default_ttl,
        )
        self.default_ttl = default_ttl

        self._init_db()

    def _init_db(self) -> None:
        """Initialize the SQLite database."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tool_results (
                    key TEXT PRIMARY KEY,
                    tool_name TEXT,
                    result BLOB,
                    timestamp REAL,
                    ttl REAL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_tool_name
                ON tool_results(tool_name)
            """)
            conn.commit()

    def _make_key(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        """Create cache key from tool call."""
        content = json.dumps(
            {"tool": tool_name, "args": arguments},
            sort_keys=True,
        )
        return hashlib.sha256(content.encode()).hexdigest()[:32]

    def get(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        """Get cached tool result.

        Args:
            tool_name: Name of the tool
            arguments: Tool arguments

        Returns:
            Cached result or None
        """
        key = self._make_key(tool_name, arguments)

        # Check in-memory
        result = self._in_memory.get(key)
        if result is not None:
            return result

        # Check disk
        try:
            with sqlite3.connect(self._db_path) as conn:
                cursor = conn.execute(
                    "SELECT result, timestamp, ttl FROM tool_results WHERE key = ?",
                    (key,),
                )
                row = cursor.fetchone()

                if row is not None:
                    result_blob, timestamp, ttl = row

                    # Check if expired
                    if ttl is not None and (time.time() - timestamp) > ttl:
                        # Remove expired entry
                        conn.execute(
                            "DELETE FROM tool_results WHERE key = ?",
                            (key,),
                        )
                        conn.commit()
                        return None

                    result = pickle.loads(result_blob)
                    # Add to in-memory cache
                    self._in_memory.set(key, result)
                    return result

        except Exception as e:
            logger.warning(f"Error reading from tool cache: {e}")

        return None

    def set(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        ttl: Optional[float] = None,
    ) -> None:
        """Store tool result in cache.

        Args:
            tool_name: Name of the tool
            arguments: Tool arguments
            result: Result to cache
            ttl: TTL override
        """
        key = self._make_key(tool_name, arguments)
        ttl = ttl if ttl is not None else self.default_ttl

        # Store in-memory
        self._in_memory.set(key, result, ttl=ttl)

        # Store on disk
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO tool_results
                    (key, tool_name, result, timestamp, ttl)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (key, tool_name, pickle.dumps(result), time.time(), ttl),
                )
                conn.commit()

        except Exception as e:
            logger.warning(f"Error writing to tool cache: {e}")

    def clear(self, tool_name: Optional[str] = None) -> None:
        """Clear cached results.

        Args:
            tool_name: If provided, only clear results for this tool
        """
        self._in_memory.clear()

        try:
            with sqlite3.connect(self._db_path) as conn:
                if tool_name:
                    conn.execute(
                        "DELETE FROM tool_results WHERE tool_name = ?",
                        (tool_name,),
                    )
                else:
                    conn.execute("DELETE FROM tool_results")
                conn.commit()
        except Exception as e:
            logger.warning(f"Error clearing tool cache: {e}")

    def cleanup_expired(self) -> int:
        """Remove expired entries from disk.

        Returns:
            Number of entries removed
        """
        try:
            with sqlite3.connect(self._db_path) as conn:
                current_time = time.time()
                cursor = conn.execute(
                    """
                    DELETE FROM tool_results
                    WHERE ttl IS NOT NULL AND (? - timestamp) > ttl
                    """,
                    (current_time,),
                )
                conn.commit()
                return cursor.rowcount
        except Exception as e:
            logger.warning(f"Error cleaning up tool cache: {e}")
            return 0

    @property
    def size(self) -> int:
        """Get total number of cached results."""
        try:
            with sqlite3.connect(self._db_path) as conn:
                cursor = conn.execute("SELECT COUNT(*) FROM tool_results")
                return cursor.fetchone()[0]
        except Exception:
            return 0

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        return {
            "disk_size": self.size,
            "in_memory": self._in_memory.get_stats(),
        }
