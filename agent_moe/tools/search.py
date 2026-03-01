"""
Web search interface for Agent-MoE.

Web search is disabled by default in V0 but interfaces exist for future enabling.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# =============================================================================
# Result Types
# =============================================================================


@dataclass
class SearchResult:
    """A single search result.

    Attributes:
        title: Title of the result
        url: URL of the result
        snippet: Text snippet/description
        rank: Position in search results
        metadata: Additional metadata
    """

    title: str
    url: str
    snippet: str
    rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "rank": self.rank,
            "metadata": self.metadata,
        }


@dataclass
class SearchResponse:
    """Response from a search query.

    Attributes:
        query: The original query
        results: List of search results
        total_results: Total number of results (if available)
        search_time_ms: Search time in milliseconds
        error: Error message if search failed
    """

    query: str
    results: list[SearchResult] = field(default_factory=list)
    total_results: Optional[int] = None
    search_time_ms: float = 0.0
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        """Check if search was successful."""
        return self.error is None

    def get_snippets(self, max_results: int = 5) -> str:
        """Get formatted snippets from results.

        Args:
            max_results: Maximum number of results to include

        Returns:
            Formatted string of snippets
        """
        if not self.results:
            return "No results found."

        parts = []
        for result in self.results[:max_results]:
            parts.append(f"[{result.rank}] {result.title}")
            parts.append(f"    {result.snippet}")
            parts.append(f"    Source: {result.url}")
            parts.append("")

        return "\n".join(parts)


# =============================================================================
# Search Backend Protocol
# =============================================================================


@runtime_checkable
class SearchBackend(Protocol):
    """Protocol for search backend implementations."""

    def search(
        self,
        query: str,
        num_results: int = 10,
    ) -> SearchResponse:
        """Execute a search query."""
        ...


# =============================================================================
# Disabled Search Backend
# =============================================================================


class DisabledSearchBackend:
    """Search backend that returns graceful errors when disabled.

    This is the default backend in V0 where web search is disabled.
    """

    def search(
        self,
        query: str,
        num_results: int = 10,
    ) -> SearchResponse:
        """Return a disabled message.

        Args:
            query: Search query
            num_results: Number of results (ignored)

        Returns:
            SearchResponse with disabled message
        """
        logger.debug(f"Web search disabled, query ignored: {query}")
        return SearchResponse(
            query=query,
            results=[],
            error="Web search is disabled in V0. Enable via config to use.",
        )


# =============================================================================
# Mock Search Backend (for testing)
# =============================================================================


class MockSearchBackend:
    """Mock search backend for testing."""

    def __init__(self, mock_results: Optional[list[SearchResult]] = None):
        """Initialize with optional mock results."""
        self.mock_results = mock_results or [
            SearchResult(
                title="Mock Result 1",
                url="https://example.com/1",
                snippet="This is a mock search result for testing.",
                rank=1,
            ),
            SearchResult(
                title="Mock Result 2",
                url="https://example.com/2",
                snippet="Another mock result with relevant information.",
                rank=2,
            ),
        ]

    def search(
        self,
        query: str,
        num_results: int = 10,
    ) -> SearchResponse:
        """Return mock results.

        Args:
            query: Search query
            num_results: Number of results to return

        Returns:
            SearchResponse with mock results
        """
        results = self.mock_results[:num_results]
        return SearchResponse(
            query=query,
            results=results,
            total_results=len(results),
            search_time_ms=50.0,
        )


# =============================================================================
# Serper API Backend (for future use)
# =============================================================================


class SerperBackend:
    """Serper.dev API backend for web search.

    This backend is available but disabled by default in V0.
    To enable, set SERPER_API_KEY environment variable and
    enable web_search in config.
    """

    API_URL = "https://google.serper.dev/search"

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: float = 30.0,
    ):
        """Initialize the Serper backend.

        Args:
            api_key: Serper API key (defaults to SERPER_API_KEY env var)
            timeout: Request timeout in seconds
        """
        self.api_key = api_key or os.environ.get("SERPER_API_KEY", "")
        self.timeout = timeout

        if not self.api_key:
            logger.warning("SERPER_API_KEY not set. Search calls will fail.")

    def search(
        self,
        query: str,
        num_results: int = 10,
    ) -> SearchResponse:
        """Execute a search using Serper API.

        Args:
            query: Search query
            num_results: Number of results to return

        Returns:
            SearchResponse with results
        """
        import time
        import httpx

        if not self.api_key:
            return SearchResponse(
                query=query,
                error="SERPER_API_KEY not configured",
            )

        start_time = time.time()

        try:
            headers = {
                "X-API-KEY": self.api_key,
                "Content-Type": "application/json",
            }
            payload = {
                "q": query,
                "num": num_results,
            }

            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    self.API_URL,
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()

            search_time = (time.time() - start_time) * 1000

            # Parse organic results
            results: list[SearchResult] = []
            for i, item in enumerate(data.get("organic", [])[:num_results]):
                results.append(
                    SearchResult(
                        title=item.get("title", ""),
                        url=item.get("link", ""),
                        snippet=item.get("snippet", ""),
                        rank=i + 1,
                        metadata={
                            "position": item.get("position"),
                            "date": item.get("date"),
                        },
                    )
                )

            return SearchResponse(
                query=query,
                results=results,
                total_results=data.get("searchParameters", {}).get("numResults"),
                search_time_ms=search_time,
            )

        except httpx.HTTPStatusError as e:
            return SearchResponse(
                query=query,
                error=f"HTTP error: {e.response.status_code}",
                search_time_ms=(time.time() - start_time) * 1000,
            )

        except Exception as e:
            return SearchResponse(
                query=query,
                error=f"Search error: {e}",
                search_time_ms=(time.time() - start_time) * 1000,
            )


# =============================================================================
# Web Search Client
# =============================================================================


class WebSearchClient:
    """Web search client for Agent-MoE.

    Provides a unified interface for web search with configurable backends.
    Disabled by default in V0.
    """

    def __init__(
        self,
        enabled: bool = False,
        backend: Optional[SearchBackend] = None,
        cache_results: bool = True,
    ):
        """Initialize the web search client.

        Args:
            enabled: Whether web search is enabled
            backend: Custom search backend
            cache_results: Whether to cache results
        """
        self.enabled = enabled
        self.cache_results = cache_results
        self._cache: dict[str, SearchResponse] = {}

        if backend is not None:
            self.backend = backend
        elif enabled:
            # Use Serper if API key is available
            if os.environ.get("SERPER_API_KEY"):
                self.backend = SerperBackend()
            else:
                logger.warning(
                    "Web search enabled but SERPER_API_KEY not set. "
                    "Using disabled backend."
                )
                self.backend = DisabledSearchBackend()
        else:
            self.backend = DisabledSearchBackend()

    def search(
        self,
        query: str,
        num_results: int = 10,
        use_cache: bool = True,
    ) -> SearchResponse:
        """Execute a web search.

        Args:
            query: Search query
            num_results: Number of results to return
            use_cache: Whether to use cached results

        Returns:
            SearchResponse with results or error
        """
        if not self.enabled:
            return SearchResponse(
                query=query,
                error="Web search is disabled. Enable via config.",
            )

        # Check cache
        cache_key = f"{query}:{num_results}"
        if self.cache_results and use_cache and cache_key in self._cache:
            logger.debug(f"Search cache hit for: {query}")
            return self._cache[cache_key]

        # Execute search
        response = self.backend.search(query, num_results)

        # Cache successful results
        if self.cache_results and use_cache and response.success:
            self._cache[cache_key] = response

        return response

    def is_available(self) -> bool:
        """Check if web search is available.

        Returns:
            True if search is enabled and backend is configured
        """
        return self.enabled and not isinstance(self.backend, DisabledSearchBackend)

    def clear_cache(self) -> None:
        """Clear the search cache."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        """Get the number of cached results."""
        return len(self._cache)


# =============================================================================
# Factory Function
# =============================================================================


def create_search_client(
    enabled: bool = False,
    use_mock: bool = False,
) -> WebSearchClient:
    """Create a web search client.

    Args:
        enabled: Whether web search is enabled
        use_mock: Whether to use mock backend

    Returns:
        Configured WebSearchClient instance
    """
    if use_mock:
        return WebSearchClient(enabled=True, backend=MockSearchBackend())

    return WebSearchClient(enabled=enabled)
