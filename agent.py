#!/usr/bin/env python
"""CLI for the Single Agent with basic + RAG tools.

Examples:
    python agent.py --list-tools
    python agent.py --offline-demo "Calculate sqrt(144) * 25 and convert 5 km to mi"
    python agent.py "What is 18% of 2450 and what day of the week is today?" --trace
    python agent.py --interactive --trace
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from rag.agent import AgentStep, RuleBasedDemoClient, SingleAgent
from rag.config import Settings
from rag.gemini_client import create_client, redact_secrets
from rag.store import VectorStore
from rag.tools import build_default_registry


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for single-agent execution and tool inspection."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?", help="Task or question for the single agent")
    ap.add_argument("--list-tools", action="store_true", help="List available tools and parameter schemas")
    ap.add_argument("--tools", nargs="+", default=None, help="Restrict to specific tool names")
    ap.add_argument("--no-rag", action="store_true", help="Disable RAG tools (basic utility tools only)")
    ap.add_argument("--max-steps", type=int, default=None, help="Max reasoning/tool steps [1..20]")
    ap.add_argument("--max-tool-calls", type=int, default=None, help="Max total tool calls [1..50]")
    ap.add_argument("--trace", action="store_true", help="Print step-by-step tool calls and observations")
    ap.add_argument(
        "--offline-demo",
        action="store_true",
        help="Run with deterministic offline RuleBasedDemoClient (zero API keys required)",
    )
    ap.add_argument("--interactive", action="store_true", help="Start an interactive multi-turn CLI session")
    return ap


def _print_step(step: AgentStep) -> None:
    """Print one formatted tool-execution step and truncated observation to stdout."""
    status = "OK" if step.ok else "ERR"
    args_str = json.dumps(step.arguments, ensure_ascii=False)
    print(f"  [step {step.step}] {step.tool_name}({args_str}) -> {status} ({step.duration_ms:.1f}ms)", flush=True)
    obs = step.observation.replace("\n", " ")
    print(f"      obs: {obs[:240]}{'...' if len(obs) > 240 else ''}", flush=True)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for listing tools, offline demos, and single/interactive agent queries."""
    ap = _build_parser()
    args = ap.parse_args(argv)

    s: Optional[Settings] = None
    try:
        s = Settings.from_env()
        if args.list_tools:
            reg = build_default_registry(
                store=None,
                client=None,
                settings=s,
                include_rag=not args.no_rag,
                enabled_tools=args.tools,
            )
            # Show RAG schemas too when store is absent by passing a lightweight note or listing registered
            if not args.no_rag and not reg.get("rag_search"):
                print("Basic tools (RAG tools attach automatically when VectorStore is active):")
            for t in reg.list_tools():
                req = t.parameters.get("required") or []
                props = list((t.parameters.get("properties") or {}).keys())
                print(f"- {t.name:18s} params={props} required={req}\n    {t.description}")
            return 0

        if not args.interactive and not (args.query and args.query.strip()):
            ap.print_help()
            return 1

        if args.offline_demo:
            client = RuleBasedDemoClient()
        else:
            client = create_client(s)

        if args.no_rag:
            reg = build_default_registry(
                store=None,
                client=client,
                settings=s,
                include_rag=False,
                enabled_tools=args.tools,
            )
            agent = SingleAgent(
                client,
                reg,
                s,
                max_steps=args.max_steps,
                max_tool_calls=args.max_tool_calls,
            )
            return _run_session(agent, args)

        with VectorStore(s.index_dir, s.embed_dim) as store:
            reg = build_default_registry(
                store=store,
                client=client,
                settings=s,
                include_rag=True,
                enabled_tools=args.tools,
            )
            agent = SingleAgent(
                client,
                reg,
                s,
                max_steps=args.max_steps,
                max_tool_calls=args.max_tool_calls,
            )
            return _run_session(agent, args)
    except Exception as exc:
        secrets = (s.api_key, s.spark_api_key) if s is not None else ()
        print(f"Error: {redact_secrets(str(exc), *secrets)}", file=sys.stderr)
        return 1


def _run_session(agent: SingleAgent, args: argparse.Namespace) -> int:
    """Run either a single-turn query or an interactive multi-turn REPL loop."""
    cb = _print_step if args.trace else None
    if not args.interactive:
        res = agent.run(args.query, on_step=cb)
        print("\n--- Answer ---")
        print(res.answer)
        print(
            f"\n[agent] steps={res.total_steps}  tool_calls={res.total_tool_calls}  "
            f"status={res.stopped_reason}  duration={res.total_duration_ms:.1f}ms"
        )
        return 0

    print("SingleAgent interactive mode (type 'exit' or 'quit' to stop).")
    history: list[dict[str, str]] = []
    while True:
        try:
            user_q = input("\nYou> ").strip()
        except EOFError:
            break
        if not user_q:
            continue
        if user_q.lower() in ("exit", "quit", ":q"):
            break
        res = agent.run(user_q, history=history, on_step=cb)
        print(f"\nAgent> {res.answer}")
        history.append({"role": "user", "content": user_q})
        history.append({"role": "assistant", "content": res.answer})
    return 0


if __name__ == "__main__":
    sys.exit(main())
