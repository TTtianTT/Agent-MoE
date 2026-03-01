"""
Command-line interface for Agent-MoE.

Usage:
    python -m agent_moe.cli run "Your query here"
    python -m agent_moe.cli eval --dataset gsm8k --samples 100
    python -m agent_moe.cli train --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import yaml

from agent_moe.core.engine import AgentEngine, create_engine
from agent_moe.core.types import EngineConfig
from agent_moe.eval.runner import EvalRunner, create_eval_runner


def setup_logging(verbose: bool = False) -> None:
    """Configure logging.

    Args:
        verbose: Whether to use verbose logging
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_config(config_path: Optional[str]) -> EngineConfig:
    """Load configuration from file.

    Args:
        config_path: Path to config file

    Returns:
        EngineConfig instance
    """
    if config_path is None:
        return EngineConfig()

    path = Path(config_path)
    if not path.exists():
        # Try in configs directory
        path = Path(__file__).parent / "configs" / f"{config_path}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    return EngineConfig.from_dict(data)


def cmd_run(args: argparse.Namespace) -> None:
    """Run the agent on a query.

    Args:
        args: Command line arguments
    """
    config = load_config(args.config)
    engine = create_engine(config=config)

    print(f"\nQuery: {args.query}")
    print("-" * 50)

    result = engine.run(args.query)

    print(f"\nAnswer: {result.final_answer}")
    print(f"\nSteps: {result.total_steps}")
    print(f"Experts used: {[s.expert_type.value for s in result.trajectory]}")
    print(f"Total tokens: {result.total_tokens}")
    print(f"Estimated cost: ${result.total_cost:.4f}")
    print(f"Latency: {result.total_latency_ms:.0f}ms")

    if args.output:
        output_path = Path(args.output)
        with open(output_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f"\nSaved result to {output_path}")


def cmd_eval(args: argparse.Namespace) -> None:
    """Run evaluation on a dataset.

    Args:
        args: Command line arguments
    """
    config = load_config(args.config)

    # Override config with CLI args
    if args.dataset:
        config.eval.dataset_name = args.dataset
    if args.samples:
        config.eval.num_samples = args.samples
    if args.split:
        config.eval.split = args.split

    engine = create_engine(config=config)
    runner = create_eval_runner(engine=engine, config=config.eval)

    print(f"\nEvaluating on {config.eval.dataset_name} ({config.eval.split})")
    print(f"Samples: {config.eval.num_samples or 'all'}")
    print("-" * 50)

    result = runner.run()

    print(f"\nResults:")
    print(f"  Accuracy: {result.accuracy:.2%}")
    print(f"  Samples: {result.num_samples}")
    print(f"  Total cost: ${result.total_cost:.4f}")
    print(f"  Total time: {result.total_time_ms / 1000:.1f}s")
    print(f"\nExpert usage:")
    for expert, count in sorted(result.expert_usage.items(), key=lambda x: -x[1]):
        print(f"  {expert}: {count}")

    if args.output:
        output_path = Path(args.output)
        result.save(output_path)
        print(f"\nSaved results to {output_path}")


def cmd_train(args: argparse.Namespace) -> None:
    """Run training.

    Args:
        args: Command line arguments
    """
    from agent_moe.core.embedder import create_embedder
    from agent_moe.core.engine import TrainingEngine
    from agent_moe.core.router import create_router
    from agent_moe.train.offline_supervised import (
        OfflineDataCollector,
        OfflineSupervisedTrainer,
        SupervisedSample,
    )

    config = load_config(args.config)

    print(f"\nTraining mode: {config.train.mode}")
    print(f"Learning rate: {config.train.learning_rate}")
    print(f"Epochs: {config.train.num_epochs}")
    print("-" * 50)

    # Create components
    router = create_router(config=config.router)
    trainer = OfflineSupervisedTrainer(
        router=router,
        config=config.train,
        device=args.device,
    )

    if args.data:
        # Load pre-collected training data
        data_path = Path(args.data)
        with open(data_path) as f:
            raw_samples = json.load(f)

        import torch

        samples = [
            SupervisedSample(
                state_embedding=torch.tensor(s["state_embedding"], dtype=torch.float32),
                target_expert=s["target_expert"],
                soft_targets=torch.tensor(s["soft_targets"], dtype=torch.float32),
            )
            for s in raw_samples
        ]

        print(f"Loaded {len(samples)} training samples")

        # Train
        history = trainer.train(
            train_samples=samples,
            save_dir=args.output or "checkpoints",
        )

        print(f"\nTraining complete!")
        print(f"Final loss: {history['train_loss'][-1]:.4f}")
        print(f"Final accuracy: {history['train_accuracy'][-1]:.2%}")

    else:
        print("No training data provided. Use --data to specify training samples.")
        print("To collect training data, use the OfflineDataCollector.")


def cmd_info(args: argparse.Namespace) -> None:
    """Show information about the framework.

    Args:
        args: Command line arguments
    """
    from agent_moe import __version__
    from agent_moe.core.types import ExpertType

    print(f"\nAgent-MoE v{__version__}")
    print("=" * 50)

    print("\nAvailable Experts:")
    for expert_type in ExpertType:
        print(f"  - {expert_type.value}")

    print("\nDefault Model: gpt-5-mini")
    print("Embedding Backend: sentence-transformers (local)")
    print("Memory Architecture: Plan A (non-routed, every step)")

    print("\nConfiguration Files:")
    config_dir = Path(__file__).parent / "configs"
    if config_dir.exists():
        for config_file in config_dir.glob("*.yaml"):
            print(f"  - {config_file.name}")

    print("\nEnvironment Variables:")
    print("  - OPENAI_API_KEY: API key for LLM")
    print("  - OPENAI_API_BASE: API base URL (optional)")
    print("  - SERPER_API_KEY: Web search API key (optional)")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Agent-MoE: Automated Agentic Architecture Search via Sparse Mixture-of-Experts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run agent on a query")
    run_parser.add_argument("query", type=str, help="Query to process")
    run_parser.add_argument("-c", "--config", type=str, help="Config file path")
    run_parser.add_argument("-o", "--output", type=str, help="Output file path")

    # Eval command
    eval_parser = subparsers.add_parser("eval", help="Evaluate on a dataset")
    eval_parser.add_argument("-d", "--dataset", type=str, help="Dataset name")
    eval_parser.add_argument("-s", "--samples", type=int, help="Number of samples")
    eval_parser.add_argument("--split", type=str, help="Dataset split")
    eval_parser.add_argument("-c", "--config", type=str, help="Config file path")
    eval_parser.add_argument("-o", "--output", type=str, help="Output file path")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the router")
    train_parser.add_argument("-c", "--config", type=str, help="Config file path")
    train_parser.add_argument("--data", type=str, help="Training data file")
    train_parser.add_argument("-o", "--output", type=str, help="Checkpoint directory")
    train_parser.add_argument("--device", type=str, default="cpu", help="Device")

    # Info command
    info_parser = subparsers.add_parser("info", help="Show framework information")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.command == "run":
        cmd_run(args)
    elif args.command == "eval":
        cmd_eval(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "info":
        cmd_info(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
