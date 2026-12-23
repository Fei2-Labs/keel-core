"""Main TUI application loop."""
from __future__ import annotations

import re

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from core.approval import visible_text

from .input import get_user_input, make_session
from .renderer import TuiRenderer

_HELP = """\
[cyan]/help[/]        Show this message
[cyan]/compact[/]     Toggle compact tool output
[cyan]/clear[/]       Clear screen
[cyan]/quit[/]        Exit
[cyan]/llms[/]        List LLM backends
[cyan]/status[/]      Show role, LLM and session cost
[cyan]/pending[/]     Show exactly what is held for approval
[cyan]/approve <id>[/] Allow the held action once ([cyan]/deny[/] drops it)
[cyan]/role[/]        List roles or select one
[cyan]/tools[/]       List available tools
[cyan]/models[/]      Show model routing
[cyan]/mcp[/]         Show MCP server status
[cyan]/onboarding[/]  Rerun setup wizard
[cyan]/doctor[/]      Check for errors"""


def print_output(console: Console, text: str) -> None:
    """Show runtime output literally: no markup, and no control / invisible characters."""
    console.print(Text(visible_text(text)), highlight=False)


def run_tui(runtime, project: str | None = None):
    from .renderer import KEEL_THEME
    console = Console(highlight=False, theme=KEEL_THEME)
    renderer = TuiRenderer(console)
    session = make_session()

    # Banner
    model = runtime.client.backend.model
    subtitle = f"[dim]{model}[/dim]"
    if project:
        subtitle += f" │ [cyan]{project}[/cyan]"
    console.print(Panel(
        "[bold]Keel[/bold] — PM Assistant\n[dim]Type /help for commands[/dim]",
        subtitle=subtitle,
        border_style="cyan",
        expand=False,
        padding=(0, 2),
    ))
    console.print()

    while True:
        raw = get_user_input(session)
        if raw is None:
            break
        if not raw:
            continue
        if raw.lower() in ("quit", "exit", "q"):
            break

        # Slash commands
        if raw.startswith("/") and raw.split()[0] != "/approve":  # /approve resumes the agent, so it streams like a task
            if raw == "/help":
                console.print(Panel(_HELP, title="Commands", border_style="dim", expand=False))
                continue
            if raw == "/clear":
                console.clear()
                continue
            if raw == "/compact":
                renderer.compact = not renderer.compact
                console.print(f"[dim]Compact mode: {'on' if renderer.compact else 'off'}[/dim]")
                continue
            if raw == "/quit":
                break
            if raw == "/onboarding":
                from keel_cli import _run_onboarding
                _run_onboarding()
                continue
            if raw == "/doctor":
                from keel_cli import cmd_doctor
                cmd_doctor(None)
                continue
            # Pass other slash commands to runtime
            output_queue = runtime.put_task(raw, source="user")
            item = output_queue.get(timeout=30)
            if "done" in item:
                print_output(console, item["done"])
            continue

        # Agent task
        query = f"[project:{project}] {raw}" if project and raw.split()[0] != "/approve" else raw
        console.print(f"[dim]{'─' * 40}[/dim]")
        output_queue = runtime.put_task(query, source="user")
        renderer.show_spinner()
        try:
            while True:
                item = output_queue.get(timeout=300)
                if "next" in item:
                    renderer.render_chunk(item["next"])
                if "done" in item:
                    renderer.flush()
                    break
        except KeyboardInterrupt:
            renderer.hide_spinner()
            runtime.abort()
            console.print("\n[dim][Interrupted][/dim]")

    console.print("[dim]Bye.[/dim]")
