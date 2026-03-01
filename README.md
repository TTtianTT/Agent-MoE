# Agent-MoE

**Automated Agentic Architecture Search via Sparse Mixture-of-Experts**

Agent-MoE is a modular framework for multi-expert agent routing with memory-augmented reasoning. It dynamically routes queries to specialized expert modules using a learnable Mixture-of-Experts (MoE) router.

## Features

- **Noisy Top-K Router**: Learnable expert selection with exploration noise
- **Expert Pool**: 8 specialized experts (CoT, Debate, ReAct, Reflexion, WebSearch, CodeTesting, EarlyExit, Ensemble)
- **Plan A Memory**: Non-routed memory subsystem running every step
- **LLM-as-a-Fuser**: Synthesizes outputs when K > 1 experts are selected
- **Offline Supervised Training**: Default training mode with counterfactual expert evaluation
- **Benchmark Evaluation**: GSM8K and HotpotQA support

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Running a Query

```bash
# Using the CLI
python -m agent_moe.cli run "What is 25 * 4 + 10?"

# Or programmatically
from agent_moe.core.engine import create_engine

engine = create_engine()
result = engine.run("What is 25 * 4 + 10?")
print(result.final_answer)
```

### Evaluation

```bash
# Evaluate on GSM8K
python -m agent_moe.cli eval --dataset gsm8k --samples 100

# Evaluate on HotpotQA
python -m agent_moe.cli eval --dataset hotpotqa --samples 100
```

### Training

```bash
# Train with collected data
python -m agent_moe.cli train --data training_samples.json --output checkpoints/
```

## Configuration

Configuration files are in `agent_moe/configs/`. The default configuration uses:

- **Model**: `gpt-5-mini` (configurable via `OPENAI_API_KEY` env var)
- **Embedding**: Local `sentence-transformers/all-MiniLM-L6-v2`
- **Top-K**: 1 (single expert selection)
- **Web Search**: Disabled by default

### Environment Variables

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_API_BASE="https://api.openai.com/v1"  # Optional
export SERPER_API_KEY="your-serper-key"  # Optional, for web search
```

## Architecture

### Directory Structure

```
agent_moe/
├── configs/          # YAML configuration files
├── core/
│   ├── types.py      # Typed dataclasses
│   ├── embedder.py   # State embedder
│   ├── router.py     # Noisy Top-K router
│   ├── fuser.py      # LLM-as-a-Fuser
│   └── engine.py     # Main engine loop
├── memory/           # Plan A memory subsystem
│   ├── base.py       # Base interfaces
│   ├── episodic.py   # L1 episodic buffer
│   ├── compressor.py # L2 compression
│   └── cache.py      # L4 caching
├── experts/          # Expert implementations
│   ├── base.py       # Base expert class
│   ├── cot.py        # Chain-of-Thought
│   ├── debate.py     # Multi-perspective debate
│   ├── react.py      # ReAct (Reasoning + Acting)
│   ├── reflexion.py  # Self-reflection
│   ├── websearch.py  # Web search (disabled by default)
│   ├── codetesting.py # Code execution
│   ├── early_exit.py # Quick direct answers
│   └── ensemble.py   # Self-consistency ensemble
├── tools/
│   ├── llm_client.py # Unified LLM wrapper
│   ├── sandbox.py    # Secure code execution
│   └── search.py     # Web search interface
├── train/
│   ├── offline_supervised.py  # Default training
│   └── reinforce.py           # REINFORCE stub
├── eval/
│   ├── runner.py     # Evaluation runner
│   └── metrics/      # Benchmark metrics
└── cli.py            # Command-line interface
```

### Memory System (Plan A)

Memory is a first-class subsystem but **NOT** routed by the MoE router. It runs every step:

1. **L0 Working/Scratchpad**: Stored in `AgentState.scratchpad` + trajectory
2. **L1 Episodic Buffer**: Append-only task memory with importance scoring
3. **L2 Compressed Summary**: Task-level summary when budget exceeded
4. **L4 Tool/Embedding Cache**: Cached tool results and embeddings

### Training Modes

1. **Offline Supervised (Default)**: Run all experts on each query, compute rewards, train router via cross-entropy
2. **REINFORCE (Stub)**: Policy gradient training (stub implementation in V0)
3. **PPO (Interface only)**: Not implemented in V0

### Reward Computation

```
reward = correctness - lambda_cost * cost_proxy - mu_verbosity * verbosity + early_exit_bonus
```

## Experts

| Expert | Description | Status |
|--------|-------------|--------|
| CoT | Chain-of-thought reasoning | Active |
| Debate | Multi-perspective debate | Active |
| ReAct | Reasoning + tool use | Active |
| Reflexion | Self-reflection | Active |
| WebSearch | Web information retrieval | Disabled (V0) |
| CodeTesting | Secure code execution | Active |
| EarlyExit | Quick direct answers | Active |
| Ensemble | Self-consistency voting | Active |

## API Reference

### Core Types

```python
from agent_moe.core.types import (
    AgentState,      # Main state container
    ExpertOutput,    # Expert response
    RouteDecision,   # Routing result
    EngineConfig,    # Configuration
    MemoryView,      # Memory snapshot
)
```

### Engine

```python
from agent_moe.core.engine import create_engine, AgentEngine

# Create engine with default config
engine = create_engine()

# Run on a query
result = engine.run("Your query here")

# Access results
print(result.final_answer)
print(result.trajectory)
print(result.total_cost)
```

### Custom Expert

```python
from agent_moe.experts.base import BaseExpert, ExpertRegistry
from agent_moe.core.types import AgentState, ExpertOutput, ExpertType

@ExpertRegistry.register(ExpertType.COT)
class MyExpert(BaseExpert):
    expert_type = ExpertType.COT

    def generate(self, state: AgentState) -> ExpertOutput:
        # Your implementation
        return ExpertOutput(
            final_answer="...",
            metadata={"expert_type": self.expert_type.value},
        )
```

## V0 Limitations

- Web search disabled by default
- PPO training not implemented
- Async evaluation is synchronous wrapper
- No LLM-as-a-judge (metric-only correctness)

## License

MIT License

## Citation

```bibtex
@software{agent_moe,
  title = {Agent-MoE: Automated Agentic Architecture Search via Sparse Mixture-of-Experts},
  year = {2024},
  url = {https://github.com/your-repo/agent-moe}
}
```
