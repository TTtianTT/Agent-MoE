"""
Web Search Expert for Agent-MoE.

Focuses on information retrieval from the web.
Disabled by default in V0 but provides graceful degradation.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from agent_moe.core.types import (
    AgentState,
    ExpertConfig,
    ExpertOutput,
    ExpertType,
    ToolCall,
)
from agent_moe.experts.base import BaseExpert, ExpertRegistry
from agent_moe.tools.llm_client import LLMClient, Message
from agent_moe.tools.search import WebSearchClient

logger = logging.getLogger(__name__)


SEARCH_SYSTEM_PROMPT = """You are a research expert. Your task is to find and synthesize information to answer questions.

Based on the search results provided, analyze the information and provide a comprehensive answer.

If no search results are available, provide the best answer you can from your knowledge, but note that you couldn't verify with current sources."""


QUERY_GENERATION_PROMPT = """Generate a search query to find information to answer this question.

Question: {query}

Context: {context}

Generate a concise, effective search query (just the query, nothing else):"""


SYNTHESIS_PROMPT = """Based on the following search results, answer the question.

Question: {query}

Search Results:
{search_results}

Provide a comprehensive answer based on these results:

ANSWER:"""


@ExpertRegistry.register(ExpertType.WEBSEARCH)
class WebSearchExpert(BaseExpert):
    """Web search expert for information retrieval.

    Searches the web and synthesizes information from results.
    Disabled by default in V0 - returns graceful error/fallback.
    """

    expert_type = ExpertType.WEBSEARCH

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
        search_client: Optional[WebSearchClient] = None,
        num_searches: int = 2,
        results_per_search: int = 3,
    ):
        """Initialize the web search expert.

        Args:
            llm_client: LLM client for generation
            config: Expert configuration
            search_client: Web search client
            num_searches: Number of search queries to generate
            results_per_search: Results per search
        """
        super().__init__(llm_client=llm_client, config=config)

        self.search_client = search_client or WebSearchClient(
            enabled=config.web_search_enabled if config else False
        )
        self.num_searches = num_searches
        self.results_per_search = results_per_search

    def _generate_search_query(
        self,
        state: AgentState,
        context: str = "",
    ) -> str:
        """Generate a search query for the question.

        Args:
            state: Agent state
            context: Additional context

        Returns:
            Generated search query
        """
        prompt = QUERY_GENERATION_PROMPT.format(
            query=state.query,
            context=context[:200] if context else "None",
        )

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=0.3,
            max_tokens=50,
        )

        return response.content.strip().strip('"').strip("'")

    def _synthesize_results(
        self,
        query: str,
        search_results: str,
    ) -> str:
        """Synthesize search results into an answer.

        Args:
            query: Original query
            search_results: Formatted search results

        Returns:
            Synthesized answer
        """
        prompt = SYNTHESIS_PROMPT.format(
            query=query,
            search_results=search_results,
        )

        response = self.llm_client.chat(
            messages=[
                Message(role="system", content=SEARCH_SYSTEM_PROMPT),
                Message(role="user", content=prompt),
            ],
            temperature=0.5,
            max_tokens=1024,
        )

        content = response.content
        if "ANSWER:" in content:
            content = content.split("ANSWER:", 1)[1].strip()

        return content

    def generate(self, state: AgentState) -> ExpertOutput:
        """Generate a response using web search.

        Args:
            state: Current agent state

        Returns:
            ExpertOutput with search-based answer
        """
        start_time = time.time()
        total_tokens = 0
        total_cost = 0.0

        tool_calls: list[ToolCall] = []
        observations: list[str] = []

        # Check if search is available
        if not self.search_client.is_available():
            # Graceful degradation: answer from knowledge
            context = self._create_context(state)

            response = self.llm_client.chat(
                messages=[
                    Message(
                        role="system",
                        content=SEARCH_SYSTEM_PROMPT,
                    ),
                    Message(
                        role="user",
                        content=f"Answer this question from your knowledge (web search unavailable):\n\n{context}",
                    ),
                ],
                temperature=0.7,
                max_tokens=1024,
            )

            return ExpertOutput(
                final_answer=response.content,
                scratchpad="Web search disabled - answered from knowledge",
                tool_calls=[],
                observations=["Web search is disabled in V0"],
                metadata=self._track_metadata(
                    start_time=start_time,
                    token_count=response.total_tokens,
                    estimated_cost=response.estimated_cost,
                    model=response.model,
                ),
            )

        try:
            # Generate search queries
            all_results: list[str] = []

            for i in range(self.num_searches):
                # Generate query (with context from previous results)
                context = "\n".join(all_results[:2]) if all_results else ""
                search_query = self._generate_search_query(state, context)

                # Execute search
                tool_call = ToolCall(
                    tool_name="web_search",
                    arguments={"query": search_query},
                )
                tool_calls.append(tool_call)

                search_response = self.search_client.search(
                    search_query,
                    num_results=self.results_per_search,
                )

                if search_response.success:
                    results_text = search_response.get_snippets(self.results_per_search)
                    all_results.append(f"Query '{search_query}':\n{results_text}")
                    observations.append(f"Search {i + 1}: Found {len(search_response.results)} results")
                else:
                    observations.append(f"Search {i + 1}: {search_response.error}")

            # Synthesize results
            if all_results:
                combined_results = "\n\n".join(all_results)
                final_answer = self._synthesize_results(state.query, combined_results)
            else:
                final_answer = "Unable to find relevant search results."

            return ExpertOutput(
                final_answer=final_answer,
                scratchpad=f"Performed {len(tool_calls)} searches\n" + "\n".join(all_results[:1000]),
                tool_calls=tool_calls,
                observations=observations,
                metadata=self._track_metadata(
                    start_time=start_time,
                    token_count=total_tokens,
                    estimated_cost=total_cost,
                ),
            )

        except Exception as e:
            logger.error(f"Web search generation failed: {e}")
            return ExpertOutput(
                final_answer="",
                tool_calls=tool_calls,
                observations=observations,
                error=f"Web search failed: {e}",
                metadata=self._track_metadata(start_time),
            )
