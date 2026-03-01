"""
Code Testing Expert for Agent-MoE.

Generates code solutions and validates them through execution.
"""

from __future__ import annotations

import logging
import re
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
from agent_moe.tools.sandbox import SecureSandbox

logger = logging.getLogger(__name__)


CODE_GENERATION_PROMPT = """You are a Python programming expert. Generate code to solve the given problem.

Problem: {query}

{context}

Write clean, efficient Python code. The code should:
1. Be self-contained and runnable
2. Include a print statement with the final answer
3. Handle edge cases appropriately

```python
# Your code here
```"""


CODE_FIX_PROMPT = """The code had an error. Fix it.

Original code:
```python
{code}
```

Error:
{error}

Provide fixed code:
```python
"""


TEST_GENERATION_PROMPT = """Generate test cases for this code.

Problem: {query}

Code:
```python
{code}
```

Generate 2-3 test assertions:
```python
# Test cases
"""


@ExpertRegistry.register(ExpertType.CODETESTING)
class CodeTestingExpert(BaseExpert):
    """Code generation and testing expert.

    Generates Python code solutions and validates them through
    execution in a secure sandbox.
    """

    expert_type = ExpertType.CODETESTING

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
        sandbox: Optional[SecureSandbox] = None,
        max_fix_attempts: int = 2,
    ):
        """Initialize the code testing expert.

        Args:
            llm_client: LLM client for code generation
            config: Expert configuration
            sandbox: Secure sandbox for execution
            max_fix_attempts: Max attempts to fix failing code
        """
        super().__init__(llm_client=llm_client, config=config)

        self.sandbox = sandbox or SecureSandbox(
            timeout=config.code_sandbox_timeout if config else 30.0
        )
        self.max_fix_attempts = max_fix_attempts

    def _extract_code(self, response: str) -> str:
        """Extract Python code from response.

        Args:
            response: LLM response text

        Returns:
            Extracted code
        """
        # Try to find code blocks
        code_blocks = re.findall(r"```python\n(.*?)```", response, re.DOTALL)
        if code_blocks:
            return code_blocks[0].strip()

        code_blocks = re.findall(r"```\n(.*?)```", response, re.DOTALL)
        if code_blocks:
            return code_blocks[0].strip()

        # If no code blocks, return the whole response
        return response.strip()

    def _generate_code(self, state: AgentState) -> str:
        """Generate code to solve the problem.

        Args:
            state: Agent state

        Returns:
            Generated code
        """
        context = self._create_context(state)
        prompt = CODE_GENERATION_PROMPT.format(
            query=state.query,
            context=context[:500],
        )

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=0.3,
            max_tokens=1024,
        )

        return self._extract_code(response.content)

    def _fix_code(self, code: str, error: str) -> str:
        """Attempt to fix code that produced an error.

        Args:
            code: Original code
            error: Error message

        Returns:
            Fixed code
        """
        prompt = CODE_FIX_PROMPT.format(
            code=code,
            error=error[:500],
        )

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=0.2,
            max_tokens=1024,
        )

        return self._extract_code(response.content)

    def _extract_answer(self, output: str) -> str:
        """Extract final answer from code output.

        Args:
            output: Execution output

        Returns:
            Extracted answer
        """
        if not output:
            return ""

        # Get the last non-empty line
        lines = [line.strip() for line in output.strip().split("\n") if line.strip()]
        if lines:
            return lines[-1]

        return output.strip()

    def generate(self, state: AgentState) -> ExpertOutput:
        """Generate a response by executing code.

        Args:
            state: Current agent state

        Returns:
            ExpertOutput with code execution result
        """
        start_time = time.time()
        total_tokens = 0
        total_cost = 0.0

        tool_calls: list[ToolCall] = []
        observations: list[str] = []

        try:
            # Generate initial code
            code = self._generate_code(state)
            observations.append(f"Generated {len(code)} chars of code")

            # Try to execute
            final_code = code
            result = None

            for attempt in range(self.max_fix_attempts + 1):
                tool_call = ToolCall(
                    tool_name="execute_python",
                    arguments={"code": final_code[:1000]},  # Truncate for logging
                )
                tool_calls.append(tool_call)

                result = self.sandbox.execute(final_code)

                if result.success:
                    observations.append(f"Code executed successfully (attempt {attempt + 1})")
                    break
                else:
                    observations.append(f"Execution failed (attempt {attempt + 1}): {result.error[:100]}")

                    if attempt < self.max_fix_attempts:
                        final_code = self._fix_code(final_code, result.error or "Unknown error")
                        observations.append("Generated fix")

            # Extract answer
            if result and result.success:
                final_answer = self._extract_answer(result.output)
            else:
                final_answer = ""

            # Build scratchpad
            scratchpad = f"""Generated code:
```python
{code[:500]}{'...' if len(code) > 500 else ''}
```

Execution output:
{result.output[:300] if result else 'No output'}"""

            return ExpertOutput(
                final_answer=final_answer,
                scratchpad=scratchpad,
                tool_calls=tool_calls,
                observations=observations,
                metadata=self._track_metadata(
                    start_time=start_time,
                    token_count=total_tokens,
                    estimated_cost=total_cost,
                ),
                error=result.error if result and not result.success else None,
            )

        except Exception as e:
            logger.error(f"Code testing generation failed: {e}")
            return ExpertOutput(
                final_answer="",
                tool_calls=tool_calls,
                observations=observations,
                error=f"Code testing failed: {e}",
                metadata=self._track_metadata(start_time),
            )
