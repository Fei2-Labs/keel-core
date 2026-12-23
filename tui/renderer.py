"""Rich renderer for agent loop output chunks — streaming with colors."""
from __future__ import annotations

import re

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.status import Status
from rich.syntax import Syntax
from rich.text import Text
from rich.theme import Theme

from core.approval import visible_text

KEEL_THEME = Theme({
    "keel.agent": "bright_white",
    "keel.turn": "bold cyan",
    "keel.tool": "bold bright_cyan",
    "keel.tool.args": "dim cyan",
    "keel.tool.result": "dim",
    "keel.code": "bright_green",
    "keel.fence": "dim green",
    "keel.heading": "bold bright_magenta",
    "keel.bold": "bold bright_white",
    "keel.link": "underline bright_blue",
    "keel.bullet": "yellow",
    "keel.success": "bold green",
    "keel.error": "bold red",
    "keel.warning": "bold yellow",
    "keel.muted": "dim",
})

_TURN_RE = re.compile(r"\*\*LLM Running \(Turn (\d+)\).*\*\*")
_TOOL_RE = re.compile(r"🛠️\s*(?:Tool:\s*`?([^`\n(]+)`?|(\S+)\((.*))")
_FENCE_START_RE = re.compile(r"^(`{3,})(\w*)")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_BULLET_RE = re.compile(r"^(\s*[-*•])\s+(.+)")
_NUMBERED_RE = re.compile(r"^(\s*\d+[.)]\s+)(.+)")
_RESULT_RE = re.compile(r"^(✅|❌|⚠️)\s*(.*)")


class TuiRenderer:
    def __init__(self, console: Console | None = None):
        self.console = console or Console(highlight=False, theme=KEEL_THEME)
        self.compact = False
        self._line_buf = ""
        self._in_fence = False
        self._fence_lang = ""
        self._fence_lines: list[str] = []
        self._status: Status | None = None

    def show_spinner(self):
        if not self._status:
            self._status = self.console.status("[keel.muted]Thinking...[/]", spinner="dots")
            self._status.start()

    def hide_spinner(self):
        if self._status:
            self._status.stop()
            self._status = None

    def render_chunk(self, chunk: str):
        """Process streaming chunk — buffer until newlines, then render lines."""
        self.hide_spinner()
        self._line_buf += visible_text(chunk)  # model/tool text: no ESC, bidi or zero-width tricks reach the terminal
        while "\n" in self._line_buf:
            line, self._line_buf = self._line_buf.split("\n", 1)
            self._render_line(line)

    def _render_line(self, line: str):
        stripped = line.strip()

        # Turn header
        m = _TURN_RE.match(stripped)
        if m:
            self.console.print()
            self.console.rule(f"[keel.turn]Turn {m.group(1)}[/]", style="dim cyan")
            return

        # Fence toggle
        m = _FENCE_START_RE.match(stripped)
        if m and not self._in_fence:
            self._in_fence = True
            self._fence_lang = m.group(2) or "text"
            self._fence_lines = []
            return
        if self._in_fence and stripped.startswith("```"):
            self._in_fence = False
            code = "\n".join(self._fence_lines)
            if code.strip():
                try:
                    syn = Syntax(code, self._fence_lang, theme="monokai", line_numbers=False, padding=(0, 1))
                    self.console.print(syn)
                except Exception:
                    self.console.print(Text(code, style="keel.code"))
            self._fence_lines = []
            return
        if self._in_fence:
            self._fence_lines.append(line)
            return

        # Tool call
        m = _TOOL_RE.match(stripped)
        if m:
            tool_name = (m.group(1) or m.group(2) or "tool").strip().strip("`")
            args_text = m.group(3) or ""
            if self.compact:
                self.console.print(f"  [keel.tool]⚡ {escape(tool_name)}[/] [keel.tool.args]{escape(args_text[:80])}[/]")
            else:
                self.console.print(f"  [keel.tool]🛠️  {escape(tool_name)}[/] [keel.tool.args]{escape(args_text[:100])}[/]")
            return

        # Result indicators
        m = _RESULT_RE.match(stripped)
        if m:
            icon, msg = m.group(1), m.group(2)
            style = {"✅": "keel.success", "❌": "keel.error", "⚠️": "keel.warning"}.get(icon, "")
            self.console.print(f"[{style}]{icon} {escape(msg)}[/]")
            return

        # Heading
        m = _HEADING_RE.match(stripped)
        if m:
            self.console.print(f"[keel.heading]{escape(m.group(2))}[/]")
            return

        # Empty line
        if not stripped:
            self.console.print()
            return

        # Colorize inline elements
        rendered = self._colorize_inline(line)
        self.console.print(rendered, highlight=False)

    def _colorize_inline(self, text: str) -> Text:
        """Apply colors to inline markdown elements."""
        result = Text()
        pos = 0

        # Combined pattern for all inline elements
        combined = re.compile(
            r"(\*\*(.+?)\*\*)"        # bold
            r"|(`([^`]+)`)"            # inline code
            r"|(\[([^\]]+)\]\(([^)]+)\))"  # link
            r"|(^\s*[-*•]\s+)"         # bullet prefix
            r"|(^\s*\d+[.)]\s+)"       # numbered prefix
        )

        for m in combined.finditer(text):
            # Add text before match
            if m.start() > pos:
                result.append(text[pos:m.start()], style="keel.agent")

            if m.group(2):  # bold
                result.append(m.group(2), style="keel.bold")
            elif m.group(4):  # inline code
                result.append(m.group(4), style="keel.code")
            elif m.group(6):  # link
                result.append(m.group(6), style="keel.link")
            elif m.group(8):  # bullet
                result.append(m.group(8), style="keel.bullet")
            elif m.group(9):  # numbered
                result.append(m.group(9), style="keel.bullet")

            pos = m.end()

        # Remaining text
        if pos < len(text):
            result.append(text[pos:], style="keel.agent")

        return result

    def flush(self):
        """Flush any remaining buffered content."""
        if self._line_buf.strip():
            self._render_line(self._line_buf)
        self._line_buf = ""
        if self._in_fence and self._fence_lines:
            code = "\n".join(self._fence_lines)
            self.console.print(Text(code, style="keel.code"))
            self._fence_lines = []
            self._in_fence = False
        self.console.print()
