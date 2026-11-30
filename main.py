"""CLI Entrypoint for the Autonomous Research Agent."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent.agent import ResearchAgent
from agent.llm import LLMClient

# Initialize Rich console
console = Console()


def format_step_event(event: Dict[str, Any]) -> None:
    """Pretty-print agent execution events to the terminal using Rich.

    Args:
        event: Dictionary representing the emitted lifecycle or step event.
    """
    event_type = event.get("event")

    if event_type == "planning_start":
        console.print(Panel(f"[bold cyan]Research Goal:[/bold cyan] {event.get('goal')}", title="🎯 Mission Initiated", border_style="cyan"))

    elif event_type == "planning_complete":
        plan_table = Table(title="📋 Research Plan Decomposed", show_header=True, header_style="bold magenta", border_style="dim")
        plan_table.add_column("#", style="dim", width=4)
        plan_table.add_column("Sub-Question to Investigate", style="bold white")
        for i, q in enumerate(event.get("plan", []), start=1):
            plan_table.add_row(str(i), q)
        console.print(plan_table)
        console.print()

    elif event_type == "step_start":
        step_num = event.get("step")
        thought = event.get("thought", "")
        tool = event.get("tool", "")
        args = event.get("args", {})

        content = Text()
        content.append("Thought: ", style="bold yellow")
        content.append(f"{thought}\n\n", style="italic")
        content.append("Action: ", style="bold green")
        content.append(f"{tool} ", style="bold bright_green")
        content.append(f"args={args}", style="dim")

        console.print(Panel(content, title=f"🔄 Step {step_num}", border_style="blue", expand=False))

    elif event_type == "step_complete":
        obs = event.get("observation", "")
        # Shorten observation preview if overly verbose
        preview = obs[:400] + ("..." if len(obs) > 400 else "")
        console.print(f"  [bold dim]Result:[/bold dim] [dim]{preview}[/dim]\n")

    elif event_type == "reflection_start":
        console.print(Panel(f"Agent signaled completion. Initiating Coverage Review #{event.get('attempt')}...", title="🔍 Reflection & Quality Gate", border_style="yellow"))

    elif event_type == "reflection_complete":
        decision = event.get("decision")
        critique = event.get("critique")
        style = "bold green" if decision == "ACCEPT" else "bold red"
        console.print(f"  [bold]Reviewer Decision:[/bold] [{style}]{decision}[/{style}]")
        console.print(f"  [bold]Critique:[/bold] {critique}\n")

    elif event_type == "report_start":
        console.print("[bold cyan]📝 Synthesizing comprehensive sourced Markdown report from verified notes...[/bold cyan]")

    elif event_type == "report_complete":
        console.print(f"[bold green]✓ Sourced report successfully written to:[/bold green] {event.get('report_path')}\n")


def parse_arguments() -> argparse.Namespace:
    """Parse command line flags and options."""
    parser = argparse.ArgumentParser(
        description="Autonomous AI Research Agent: Investigates topics and writes sourced markdown reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "goal",
        nargs="?",
        default="Compare Chroma, Qdrant and Pinecone for a small startup",
        help="The high-level research question or objective to investigate.",
    )
    parser.add_argument(
        "--goal",
        dest="flag_goal",
        help="Optional explicit flag for research goal (overrides positional goal if supplied).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=15,
        help="Maximum number of autonomous perception-reasoning-action steps.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Custom destination directory to save trace.jsonl and report.md.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["gemini", "openai", "anthropic", "mock"],
        help="Override LLM provider (defaults to LLM_PROVIDER in .env or 'gemini').",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override LLM model name (defaults to LLM_MODEL in .env).",
    )
    parser.add_argument(
        "--vector-memory",
        action="store_true",
        default=os.getenv("USE_VECTOR_MEMORY", "false").lower() in ("true", "1", "yes"),
        help="Enable Chroma vector store for semantic retrieval of relevant notes.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI execution entrypoint."""
    load_dotenv()
    args = parse_arguments()

    goal = args.flag_goal or args.goal
    if not goal or not goal.strip():
        console.print("[bold red]Error:[/bold red] Research goal cannot be empty.", style="red")
        sys.exit(1)

    console.print(
        Panel.fit(
            "[bold white]Autonomous AI Research Agent[/bold white]\n"
            "[dim]Perceives environment, reasons with LLM, acts via tools, reflects, and cites sources.[/dim]",
            border_style="magenta",
        )
    )

    try:
        llm = LLMClient(provider=args.provider, model=args.model)
    except Exception as e:
        console.print(
            Panel(
                f"[bold red]Failed to initialize LLM Client:[/bold red]\n{str(e)}\n\n"
                "[yellow]Troubleshooting Tip:[/yellow]\n"
                "1. Copy [bold].env.example[/bold] to [bold].env[/bold]\n"
                "2. Provide your [bold]GEMINI_API_KEY[/bold] (or OPENAI_API_KEY / ANTHROPIC_API_KEY)\n"
                "3. Ensure dependencies are installed via [bold]pip install -r requirements.txt[/bold]",
                title="Configuration Error",
                border_style="red",
            )
        )
        sys.exit(1)

    run_dir = Path(args.out) if args.out else None

    agent = ResearchAgent(
        llm=llm,
        run_dir=run_dir,
        max_steps=args.max_steps,
        use_chroma=args.vector_memory,
        step_callback=format_step_event,
    )

    try:
        summary = agent.run(goal)
    except KeyboardInterrupt:
        console.print("\n[yellow]Execution interrupted by user.[/yellow]")
        sys.exit(130)
    except Exception as e:
        console.print(f"\n[bold red]Fatal Agent Error:[/bold red] {str(e)}", style="red")
        sys.exit(1)

    # Print summary
    summary_table = Table(title="✨ Mission Complete", show_header=False, border_style="green")
    summary_table.add_row("Total Steps Executed", str(summary["total_steps"]))
    summary_table.add_row("Notes Captured", str(summary["total_notes"]))
    summary_table.add_row("Vector Store (Chroma)", "Enabled" if args.vector_memory else "Disabled (Linear)")
    summary_table.add_row("Reflection Iterations", str(summary["reflections_triggered"]))
    summary_table.add_row("Trace Log", summary["trace_path"])
    summary_table.add_row("Final Report", summary["report_path"])
    console.print(summary_table)


if __name__ == "__main__":
    main()
