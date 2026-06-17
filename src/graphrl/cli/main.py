"""``graphrl`` command-line shell — argument parsing only.

Every subcommand delegates straight to :class:`graphrl.sdk.GraphRLSDK` or the
pipeline orchestrator; there is deliberately no business logic here, satisfying
the SDK-gatekeeper rule.
"""

from __future__ import annotations

import argparse

from graphrl.sdk.facade import GraphRLSDK
from graphrl.sdk.pipeline import run_full_pipeline
from graphrl.shared.logging_setup import configure_logging, get_logger

logger = get_logger("graphrl.cli")


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser with one sub-command per stage."""
    parser = argparse.ArgumentParser(prog="graphrl", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    full = sub.add_parser("all", help="Run the entire pipeline and write README.")
    full.add_argument("--iters", type=int, default=None, help="PPO training iterations.")
    full.add_argument("--eval-steps", type=int, default=400)
    full.add_argument("--restarts", type=int, default=6)
    full.add_argument("--seed", type=int, default=0)
    full.add_argument("--perturb", type=float, default=0.15)

    sub.add_parser("graphify", help="Static-analyse the Skills module → graph.json.")
    sub.add_parser("vault", help="Export the full Obsidian vault from graph.json.")
    train = sub.add_parser("train", help="Train a PPO+GAE agent on the member graph.")
    train.add_argument("--iters", type=int, default=None)
    sub.add_parser("tokens", help="Print the Stage-4 token/resource analysis.")
    return parser


def _cmd_graphify(sdk: GraphRLSDK) -> None:
    graph = sdk.build_graph()
    print(f"GRAPHIFY: {len(graph.nodes)} nodes, {len(graph.edges)} edges saved to graph.json")


def _cmd_vault(sdk: GraphRLSDK) -> None:
    stats = sdk.export_full_vault(sdk.load_graph())
    print(f"Vault: {stats['notes']} notes across {stats['communities']} communities")


def _cmd_train(sdk: GraphRLSDK, iters: int | None) -> None:
    member_graph = sdk.member_graph(sdk.build_graph())
    trainer = sdk.train(sdk.make_env(member_graph), iterations=iters)
    print(f"Trained {len(trainer.history['iteration'])} iterations; "
          f"final return {trainer.history['mean_return'][-1]:.3f}")


def _cmd_tokens(sdk: GraphRLSDK) -> None:
    report = sdk.token_report()
    print(f"Skills source: {report['source']['tokens']:,} tokens across "
          f"{report['source']['files']} files; progressive-disclosure saving "
          f"{report['tiers']['progressive_saving_pct']:.1f}%")


def _cmd_all(args: argparse.Namespace) -> None:
    from graphrl.report.builder import render_readme

    results = run_full_pipeline(
        train_iters=args.iters, eval_steps=args.eval_steps,
        restarts=args.restarts, seed=args.seed, perturb=args.perturb,
    )
    render_readme(results)
    imp = results["improvements"]
    print(f"Done. modularity {imp['modularity_delta']:+.4f}, coupling "
          f"-{imp['coupling_reduction']:.0f} edges. README + results.json written.")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (see ``[project.scripts]`` in pyproject)."""
    configure_logging()
    args = build_parser().parse_args(argv)
    sdk = GraphRLSDK()
    dispatch = {
        "graphify": lambda: _cmd_graphify(sdk),
        "vault": lambda: _cmd_vault(sdk),
        "train": lambda: _cmd_train(sdk, args.iters),
        "tokens": lambda: _cmd_tokens(sdk),
        "all": lambda: _cmd_all(args),
    }
    dispatch[args.command]()


if __name__ == "__main__":
    main()
