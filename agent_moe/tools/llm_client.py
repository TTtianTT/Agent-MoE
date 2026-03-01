"""
Unified LLM client wrapper for Agent-MoE.

Model-agnostic interface that supports multiple backends. Default model: gpt-5-mini.
API keys should be provided via environment variables.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

import httpx

from agent_moe.core.types import LLMConfig

logger = logging.getLogger(__name__)


# =============================================================================
# Response Types
# =============================================================================


@dataclass
class LLMResponse:
    """Response from an LLM call.

    Attributes:
        content: The generated text content
        model: Model name that generated the response
        prompt_tokens: Number of prompt tokens
        completion_tokens: Number of completion tokens
        total_tokens: Total tokens used
        latency_ms: Request latency in milliseconds
        estimated_cost: Estimated cost in USD
        finish_reason: Why generation stopped
        raw_response: Raw response from the API
    """

    content: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost: float = 0.0
    finish_reason: str = "stop"
    raw_response: Optional[dict[str, Any]] = None

    @property
    def is_complete(self) -> bool:
        """Check if generation completed normally."""
        return self.finish_reason == "stop"


@dataclass
class Message:
    """A chat message.

    Attributes:
        role: Message role (system, user, assistant)
        content: Message content
    """

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        """Convert to dictionary for API calls."""
        return {"role": self.role, "content": self.content}


# =============================================================================
# LLM Backend Protocol
# =============================================================================


@runtime_checkable
class LLMBackend(Protocol):
    """Protocol for LLM backend implementations."""

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
    ) -> LLMResponse:
        """Generate a completion for the given messages."""
        ...


# =============================================================================
# OpenAI-Compatible Backend
# =============================================================================


class OpenAIBackend:
    """OpenAI-compatible API backend.

    Works with OpenAI, Azure OpenAI, and compatible APIs.
    """

    # Approximate costs per 1K tokens (USD)
    COST_PER_1K_TOKENS: dict[str, tuple[float, float]] = {
        "gpt-5-mini": (0.001, 0.002),
        "gpt-4": (0.03, 0.06),
        "gpt-4-turbo": (0.01, 0.03),
        "gpt-3.5-turbo": (0.0005, 0.0015),
    }

    def __init__(
        self,
        model_name: str = "gpt-5-mini",
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
        retry_attempts: int = 3,
    ):
        """Initialize the OpenAI backend.

        Args:
            model_name: Model name to use
            api_base: API base URL (defaults to OPENAI_API_BASE env var)
            api_key: API key (defaults to OPENAI_API_KEY env var)
            timeout: Request timeout in seconds
            retry_attempts: Number of retry attempts
        """
        self.model_name = model_name
        self.api_base = api_base or os.environ.get(
            "OPENAI_API_BASE", "https://api.openai.com/v1"
        )
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout
        self.retry_attempts = retry_attempts

        if not self.api_key:
            logger.warning(
                "OPENAI_API_KEY not set. LLM calls will fail without a valid API key."
            )

    def _estimate_cost(
        self, prompt_tokens: int, completion_tokens: int
    ) -> float:
        """Estimate cost based on token usage."""
        costs = self.COST_PER_1K_TOKENS.get(self.model_name, (0.001, 0.002))
        prompt_cost = (prompt_tokens / 1000) * costs[0]
        completion_cost = (completion_tokens / 1000) * costs[1]
        return prompt_cost + completion_cost

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
    ) -> LLMResponse:
        """Generate a completion using the OpenAI API.

        Args:
            messages: List of chat messages
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stop: Stop sequences

        Returns:
            LLMResponse with the generated content
        """
        start_time = time.time()

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model_name,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            payload["stop"] = stop

        last_error: Optional[Exception] = None
        for attempt in range(self.retry_attempts):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        f"{self.api_base}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    response.raise_for_status()
                    data = response.json()

                latency_ms = (time.time() - start_time) * 1000
                usage = data.get("usage", {})
                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)

                content = ""
                finish_reason = "stop"
                if data.get("choices"):
                    choice = data["choices"][0]
                    content = choice.get("message", {}).get("content", "")
                    finish_reason = choice.get("finish_reason", "stop")

                return LLMResponse(
                    content=content,
                    model=self.model_name,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    latency_ms=latency_ms,
                    estimated_cost=self._estimate_cost(prompt_tokens, completion_tokens),
                    finish_reason=finish_reason,
                    raw_response=data,
                )

            except httpx.HTTPStatusError as e:
                last_error = e
                logger.warning(
                    f"HTTP error on attempt {attempt + 1}/{self.retry_attempts}: {e}"
                )
                if e.response.status_code == 429:  # Rate limit
                    time.sleep(2 ** attempt)  # Exponential backoff
                elif e.response.status_code >= 500:  # Server error
                    time.sleep(1)
                else:
                    break  # Don't retry client errors

            except httpx.RequestError as e:
                last_error = e
                logger.warning(
                    f"Request error on attempt {attempt + 1}/{self.retry_attempts}: {e}"
                )
                time.sleep(1)

        # All retries failed
        latency_ms = (time.time() - start_time) * 1000
        return LLMResponse(
            content=f"Error: {last_error}",
            model=self.model_name,
            latency_ms=latency_ms,
            finish_reason="error",
        )


# =============================================================================
# Mock Backend for Testing
# =============================================================================


class MockLLMBackend:
    """Mock LLM backend for testing without API calls."""

    def __init__(self, default_response: str = "This is a mock response."):
        """Initialize the mock backend.

        Args:
            default_response: Default response to return
        """
        self.default_response = default_response
        self.call_count = 0
        self.last_messages: list[Message] = []

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: Optional[list[str]] = None,
    ) -> LLMResponse:
        """Return a mock response.

        Args:
            messages: List of chat messages
            temperature: Sampling temperature (ignored)
            max_tokens: Maximum tokens (ignored)
            stop: Stop sequences (ignored)

        Returns:
            Mock LLMResponse
        """
        self.call_count += 1
        self.last_messages = messages

        # Estimate tokens based on content length
        prompt_chars = sum(len(m.content) for m in messages)
        prompt_tokens = prompt_chars // 4
        completion_tokens = len(self.default_response) // 4

        return LLMResponse(
            content=self.default_response,
            model="mock",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=10.0,
            estimated_cost=0.0,
            finish_reason="stop",
        )


# =============================================================================
# Main LLM Client
# =============================================================================


class LLMClient:
    """Unified LLM client with caching and response management.

    This is the main interface for LLM interactions in Agent-MoE.
    It provides a model-agnostic API with optional response caching.
    """

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        backend: Optional[LLMBackend] = None,
        enable_cache: bool = True,
    ):
        """Initialize the LLM client.

        Args:
            config: LLM configuration (uses defaults if not provided)
            backend: Custom backend (creates OpenAI backend if not provided)
            enable_cache: Whether to enable response caching
        """
        self.config = config or LLMConfig()
        self.enable_cache = enable_cache
        self._cache: dict[str, LLMResponse] = {}

        if backend is not None:
            self.backend = backend
        else:
            self.backend = OpenAIBackend(
                model_name=self.config.model_name,
                api_base=self.config.api_base,
                timeout=self.config.timeout,
                retry_attempts=self.config.retry_attempts,
            )

    def _cache_key(
        self,
        messages: list[Message],
        temperature: float,
        max_tokens: int,
        stop: Optional[list[str]],
    ) -> str:
        """Generate a cache key for a request."""
        content = json.dumps(
            {
                "messages": [m.to_dict() for m in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stop": stop,
                "model": self.config.model_name,
            },
            sort_keys=True,
        )
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def chat(
        self,
        messages: list[Message],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[list[str]] = None,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Generate a chat completion.

        Args:
            messages: List of chat messages
            temperature: Sampling temperature (uses config default if None)
            max_tokens: Maximum tokens (uses config default if None)
            stop: Stop sequences
            use_cache: Whether to use caching for this request

        Returns:
            LLMResponse with the generated content
        """
        temperature = temperature if temperature is not None else self.config.temperature
        max_tokens = max_tokens if max_tokens is not None else self.config.max_tokens

        # Check cache
        if self.enable_cache and use_cache:
            cache_key = self._cache_key(messages, temperature, max_tokens, stop)
            if cache_key in self._cache:
                logger.debug(f"Cache hit for key {cache_key}")
                return self._cache[cache_key]

        # Make the request
        response = self.backend.complete(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
        )

        # Cache the response
        if self.enable_cache and use_cache and response.finish_reason != "error":
            self._cache[cache_key] = response

        return response

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[list[str]] = None,
    ) -> LLMResponse:
        """Generate a completion from a simple prompt.

        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            stop: Stop sequences

        Returns:
            LLMResponse with the generated content
        """
        messages: list[Message] = []
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        messages.append(Message(role="user", content=prompt))

        return self.chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
        )

    def clear_cache(self) -> None:
        """Clear the response cache."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        """Get the number of cached responses."""
        return len(self._cache)


# =============================================================================
# Factory Functions
# =============================================================================


def create_llm_client(
    config: Optional[LLMConfig] = None,
    use_mock: bool = False,
    mock_response: str = "Mock response",
) -> LLMClient:
    """Create an LLM client.

    Args:
        config: LLM configuration
        use_mock: Whether to use a mock backend (for testing)
        mock_response: Default response for mock backend

    Returns:
        Configured LLMClient instance
    """
    if use_mock:
        backend = MockLLMBackend(default_response=mock_response)
        return LLMClient(config=config, backend=backend)

    return LLMClient(config=config)
