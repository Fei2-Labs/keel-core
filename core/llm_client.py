"""Provider-backed LLM client abstraction and history helpers.

Model transports come from `fei2_agent_core.llm`. The backends below are thin adapters
from Keel's message/tool shape (OpenAI-style messages with a `tool_results` side list,
`FakeResponse` back) onto an `LLMProvider`. Kiro ACP has no core equivalent and lives in
`core.kiro_acp` behind the same protocol.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from fei2_agent_core.llm import (
    AnthropicProvider,
    EchoProvider,
    LLMProvider,
    OpenAICompatibleProvider,
    ProviderRequest,
    ToolSpec,
)

from .kiro_acp import KiroAcpProvider, KiroSessionError

REQUEST_TIMEOUT_SECONDS = 300
NO_TOOL_OUTPUT = "(no output)"
CONTINUE_PROMPT = "(continue)"
# Per request, system prompt and tool schemas included: sized for 128k-context models, leaving room for
# the reply and for the estimate being off by ~25% (CJK-heavy text is the hard case).
DEFAULT_CONTEXT_BUDGET_TOKENS = 80_000
OLD_RESULT_CHARS = 800
RECENT_MESSAGES_KEPT_WHOLE = 6


@dataclass
class FakeToolFunction:
    name: str
    arguments: str


@dataclass
class FakeToolCall:
    id: str
    function: FakeToolFunction


@dataclass
class FakeResponse:
    content: str
    tool_calls: list[FakeToolCall] = field(default_factory=list)
    thinking: str = ""
    # What the provider reported for this call; `provider` stays empty when no model call happened.
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type", "text") == "text")
    return ""


class ProviderBackend:
    """Adapts an `LLMProvider` to Keel's `create_response(messages, tools)` backend shape.

    The agent loop sends only the new turn each call, so for providers with native tool use
    the backend replays the running conversation (including each provider-native assistant
    turn) itself; a message list containing a system message starts a fresh conversation.
    Calls without tools are one-shot and leave that conversation alone.
    """
    model = ""
    tool_result_style = "openai"  # how tool results are wired into the next user turn

    def __init__(self, provider: LLMProvider):
        self.provider = provider
        self.history: list[dict] = []
        self.extra_sys_prompt = ""
        self._system = ""
        self._conversation: list[dict] = []
        self._pending_tool_ids: list[str] = []

    def _model(self) -> str:
        return self.model

    def _max_tokens(self) -> int:
        return 4096

    def create_response(self, messages, tools=None):
        if tools:
            return self._with_tools(messages, tools)
        return self._one_shot(messages)

    def _one_shot(self, messages) -> FakeResponse:
        system = "\n\n".join(_text(m.get("content", "")) for m in messages if m.get("role") == "system")
        turns = [m for m in messages if m.get("role") != "system"]
        if len(turns) == 1:
            prompt = _text(turns[0].get("content", ""))
        else:
            prompt = "\n\n".join(f"[{m.get('role', 'user')}]\n{_text(m.get('content', ''))}" for m in turns)
        response = self.provider.complete(ProviderRequest(
            model=self._model(), system=system, prompt=prompt, max_tokens=self._max_tokens(),
        ))
        return self._reply(response, content=response.text)

    def _reply(self, response, **fields) -> FakeResponse:
        return FakeResponse(
            provider=self.provider.name, model=response.model,
            input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens, **fields,
        )

    def _with_tools(self, messages, tools) -> FakeResponse:
        if any(m.get("role") == "system" for m in messages):
            self._conversation = []
            self._pending_tool_ids = []
            self._system = "\n\n".join(_text(m.get("content", "")) for m in messages if m.get("role") == "system")
        added = self._to_native(messages)
        specs = [
            ToolSpec(fn["name"], fn.get("description", ""), fn.get("parameters") or {"type": "object", "properties": {}})
            for fn in (t["function"] for t in tools if t.get("type") == "function")
        ]
        budget, max_chars = _context_budget()
        fixed = estimate_tokens(self._system) + estimate_tokens(json.dumps([vars(t) for t in specs], ensure_ascii=False))
        self._conversation = bound_conversation(self._conversation + added, budget, fixed, max_chars, len(self._system))
        try:
            response = self.provider.complete_with_tools(ProviderRequest(
                model=self._model(),
                system=self._system,
                max_tokens=self._max_tokens(),
                messages=list(self._conversation),
                tools=specs,
            ))
        except Exception:
            del self._conversation[len(self._conversation) - len(added):]
            raise
        assistant = _clean_assistant(response.raw_assistant_message)
        if assistant is not None:
            self._conversation.append(assistant)
        self._pending_tool_ids = [call.call_id for call in response.tool_calls]
        return self._reply(
            response,
            content=response.text,
            tool_calls=[
                FakeToolCall(call.call_id, FakeToolFunction(call.name, json.dumps(call.arguments, ensure_ascii=False)))
                for call in response.tool_calls
            ],
        )

    def _to_native(self, messages) -> list[dict]:
        """Convert Keel messages to provider-native turns, answering every pending tool call.

        Providers reject whitespace-only text, so a bare "\\n" next prompt never becomes a block.
        """
        turns: list[dict] = []
        for message in messages:
            role = message.get("role", "user")
            if role == "system":
                continue
            content = _non_blank(message.get("content", ""))
            results = list(message.get("tool_results") or [])
            if role == "user" and self._pending_tool_ids:
                answered = {r.get("tool_use_id") for r in results}
                results += [{"tool_use_id": i, "content": NO_TOOL_OUTPUT} for i in self._pending_tool_ids if i not in answered]
                self._pending_tool_ids = []
            results = [
                {"tool_use_id": r.get("tool_use_id", ""), "content": r.get("content") if _non_blank(r.get("content", "")) else NO_TOOL_OUTPUT}
                for r in results
            ]
            if self.tool_result_style == "anthropic":
                if results:
                    blocks = [{"type": "tool_result", "tool_use_id": r["tool_use_id"], "content": r["content"]} for r in results]
                    if isinstance(content, str):
                        if content:
                            blocks.append({"type": "text", "text": content})
                    else:
                        blocks.extend(content)
                    content = blocks
                if content:
                    turns.append({"role": role, "content": content})
                elif role == "user":
                    turns.append({"role": role, "content": CONTINUE_PROMPT})
            else:
                turns.extend({"role": "tool", "tool_call_id": r["tool_use_id"], "content": r["content"]} for r in results)
                if content or not results:
                    turns.append({"role": role, "content": content or CONTINUE_PROMPT})
        return turns


def _non_blank(content):
    """Content with whitespace-only text removed ("" / [] when nothing is left)."""
    if isinstance(content, str):
        return content if content.strip() else ""
    if isinstance(content, list):
        return [b for b in content if not (isinstance(b, dict) and b.get("type") == "text" and not str(b.get("text", "")).strip())]
    return content or ""


def _clean_assistant(message):
    """The assistant turn to replay, or None when it is empty (providers reject empty turns)."""
    if not isinstance(message, dict):
        return message
    content = _non_blank(message.get("content", ""))
    if not content and not message.get("tool_calls"):
        return None
    return {**message, "content": content}


_CJK = re.compile("[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef\U00020000-\U0002fa1f]")


def estimate_tokens(text: str) -> int:
    """Cheap token estimate: CJK characters ~1 token each, everything else ~4 characters per token."""
    cjk = len(_CJK.findall(text))
    return cjk + (len(text) - cjk + 3) // 4


def _context_budget() -> tuple[int, int | None]:
    """(token budget for one request, optional legacy cap in characters).

    `KEEL_CONTEXT_BUDGET_TOKENS` / `context_budget_tokens` in the config set the tokens. The older
    `KEEL_CONTEXT_BUDGET_CHARS` / `context_budget_chars` still work as an additional hard cap in characters.
    """
    try:
        from .config import load_config
        cfg = load_config()
    except Exception:
        cfg = {}

    def number(env, key):
        raw = os.environ.get(env, cfg.get(key))
        try:
            return int(raw) if raw not in (None, "") else None
        except (TypeError, ValueError):
            return None

    tokens = number("KEEL_CONTEXT_BUDGET_TOKENS", "context_budget_tokens")
    chars = number("KEEL_CONTEXT_BUDGET_CHARS", "context_budget_chars")
    return (max(tokens, 5_000) if tokens else DEFAULT_CONTEXT_BUDGET_TOKENS), (max(chars, 20_000) if chars else None)


def _measure(message) -> tuple[int, int]:
    text = json.dumps(message, ensure_ascii=False, default=str)
    return estimate_tokens(text), len(text)


def _shrink(value, limit=OLD_RESULT_CHARS):
    if isinstance(value, str) and len(value) > limit:
        return value[: limit // 2] + "\n...[older output truncated]...\n" + value[-limit // 2:]
    return value


def bound_conversation(
    messages: list[dict], budget_tokens: int, fixed_tokens: int = 0, max_chars: int | None = None, fixed_chars: int = 0,
) -> list[dict]:
    """Keep what is sent per call under the token budget without breaking tool_use/tool_result pairs.

    `fixed_tokens` is what the request carries besides these messages (system prompt, tool schemas).
    First shrink old tool output and old prompts (the working-memory anchor in the newest turn
    carries their summary); if that is not enough, drop the oldest assistant+result groups whole.
    The first user turn and the latest group (an assistant turn and the results answering it)
    are always kept.
    """
    sizes = [_measure(m) for m in messages]

    def over(sizes) -> bool:
        tokens = fixed_tokens + sum(t for t, _ in sizes)
        return tokens > budget_tokens or (max_chars is not None and fixed_chars + sum(c for _, c in sizes) > max_chars)

    if not over(sizes):
        return messages
    keep = min(len(messages), RECENT_MESSAGES_KEPT_WHOLE)
    out = []
    for index, message in enumerate(messages):
        if index == 0 or index >= len(messages) - keep:
            out.append(message)
            continue
        message = dict(message)
        content = message.get("content")
        if isinstance(content, str) and message.get("role") != "assistant":
            message["content"] = _shrink(content)
        elif isinstance(content, list):
            message["content"] = [
                {**b, "content": _shrink(b.get("content"))} if isinstance(b, dict) and b.get("type") == "tool_result"
                else {**b, "text": _shrink(b.get("text"))} if isinstance(b, dict) and b.get("type") == "text" and message.get("role") != "assistant"
                else b
                for b in content
            ]
        out.append(message)
        sizes[index] = _measure(message)
    starts = [i for i, m in enumerate(out) if m.get("role") == "assistant"]
    while len(starts) > 1 and over(sizes):
        del out[starts[0]:starts[1]]
        del sizes[starts[0]:starts[1]]
        starts = [i for i, m in enumerate(out) if m.get("role") == "assistant"]
    return out


class EchoBackend(ProviderBackend):
    model = "echo-backend"

    def __init__(self):
        super().__init__(EchoProvider())

    def create_response(self, messages, tools=None):
        user_message = messages[-1].get("content", "") if messages else ""
        reply = self.provider.complete(ProviderRequest(model=self.model, prompt=str(user_message)))
        return self._reply(reply, content=f"{reply.text}\n<summary>Responded without tool use.</summary>")


class AnthropicBackend(ProviderBackend):
    model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    tool_result_style = "anthropic"

    def __init__(self, api_key: str, api_base: str | None = None):
        import anthropic

        self.api_key = api_key
        self.api_base = (api_base or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        client = anthropic.Anthropic(api_key=api_key, base_url=self.api_base, timeout=REQUEST_TIMEOUT_SECONDS)
        super().__init__(AnthropicProvider(client=client))

    def _model(self) -> str:
        return os.environ.get("ANTHROPIC_MODEL", self.model)

    def _max_tokens(self) -> int:
        return int(os.environ.get("ANTHROPIC_MAX_TOKENS", "4096"))


def _openai_client(api_key: str, base_url: str):
    import openai

    return openai.OpenAI(api_key=api_key, base_url=base_url, timeout=REQUEST_TIMEOUT_SECONDS)


class OpenAIBackend(ProviderBackend):
    model = os.environ.get("OPENAI_MODEL", "gpt-4o")

    def __init__(self, api_key: str, api_base: str | None = None):
        self.api_key = api_key
        self.api_base = (api_base or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com").rstrip("/")
        # Keel's base URL has never included the /v1 the SDK expects.
        base_url = self.api_base if self.api_base.endswith("/v1") else self.api_base + "/v1"
        super().__init__(OpenAICompatibleProvider(api_key=api_key, base_url=base_url, client=_openai_client(api_key, base_url)))

    def _model(self) -> str:
        return os.environ.get("OPENAI_MODEL", self.model)

    def _max_tokens(self) -> int:
        return int(os.environ.get("OPENAI_MAX_TOKENS", "4096"))


class KiroAcpBackend(ProviderBackend):
    """Kiro ACP backend over `KiroAcpProvider` (JSON-RPC to `kiro-cli acp`).

    Embeds tool schemas in the prompt so the LLM can emit <tool_call> blocks,
    which are parsed into FakeToolCall objects for the agent loop.
    """
    model = "kiro"

    def __init__(self, kiro_bin: str = "kiro-cli", kiro_model: str | None = None):
        super().__init__(KiroAcpProvider(kiro_bin, kiro_model))
        self.kiro_bin = kiro_bin
        self.kiro_model = kiro_model

    @staticmethod
    def _build_tools_prompt(tools: list[dict] | None) -> str:
        if not tools:
            return ""
        lines = ["\n## Available Tools\n",
                 "When you need to use a tool, output EXACTLY this format:\n",
                 "<tool_call>",
                 '{"name": "tool_name", "arguments": {"param": "value"}}',
                 "</tool_call>\n",
                 "You may output multiple tool_call blocks. Tools:\n"]
        for tool in tools:
            fn = tool.get("function", tool)
            name = fn.get("name", "")
            desc = fn.get("description", "")
            params = fn.get("parameters", {})
            required = params.get("required", [])
            props = params.get("properties", {})
            prop_strs = []
            for pname, pdef in props.items():
                req = " (required)" if pname in required else ""
                prop_strs.append(f"    {pname}: {pdef.get('type', 'string')}{req}")
            lines.append(f"### {name}\n{desc}")
            if prop_strs:
                lines.append("  Parameters:\n" + "\n".join(prop_strs))
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _parse_tool_calls(text: str) -> tuple[str, list[FakeToolCall]]:
        calls: list[FakeToolCall] = []
        clean = text
        for match in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL):
            try:
                data = json.loads(match.group(1))
                name = data.get("name", "")
                args = data.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append(FakeToolCall(
                    id=f"tc_{len(calls)}",
                    function=FakeToolFunction(name=name, arguments=json.dumps(args, ensure_ascii=False)),
                ))
            except (json.JSONDecodeError, KeyError):
                continue
        if calls:
            clean = re.sub(r"<tool_call>\s*\{.*?\}\s*</tool_call>", "", text, flags=re.DOTALL).strip()
        return clean, calls

    def _build_prompt(self, messages: list[dict], tools: list[dict] | None = None) -> str:
        parts: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
            if content:
                parts.append(f"[{role}]\n{content}")
        prompt = "\n\n".join(parts)
        tools_section = self._build_tools_prompt(tools)
        if tools_section:
            prompt = tools_section + "\n\n" + prompt
        return prompt

    def create_response(self, messages, tools=None):
        try:
            prompt = self._build_prompt(messages, tools)
            reply = self.provider.complete(ProviderRequest(model=self.kiro_model or self.model, prompt=prompt))
            text = reply.text
        except KiroSessionError:
            return FakeResponse(content="[Error] Kiro ACP session failed.")
        except Exception as exc:
            return FakeResponse(content=f"[Kiro ACP error: {exc}]")

        if not text:
            return self._reply(reply, content="[Kiro ACP returned no output]")
        clean_text, tool_calls = self._parse_tool_calls(text)
        return self._reply(reply, content=clean_text, tool_calls=tool_calls)


def _find_kiro_cli() -> str | None:
    import shutil
    kiro_bin = os.environ.get("KIRO_BIN", "kiro-cli")
    if shutil.which(kiro_bin):
        return kiro_bin
    for candidate in ("kiro-cli", "kiro"):
        if shutil.which(candidate):
            return candidate
    return None


class LLMClient:
    def __init__(self, backend=None):
        self.backend = backend or EchoBackend()
        self.last_tools = ""
        self.on_call = None  # called with every FakeResponse (cost accounting)

    def chat(self, messages, tools=None):
        self.backend.history.extend(messages)
        response = self.backend.create_response(messages, tools=tools)
        if self.on_call:
            try:
                self.on_call(response)
            except Exception:
                pass  # accounting must never break a model call
        if response.content:
            yield response.content
        return response


def compress_history_tags(messages, keep_recent=10, max_len=800, force=False):
    patterns = {tag: re.compile(rf"(<{tag}>)([\s\S]*?)(</{tag}>)") for tag in ("thinking", "think", "tool_use", "tool_result")}
    history_pattern = re.compile(r"<(history|key_info)>[\s\S]*?</\1>")

    def truncate_str(value):
        if isinstance(value, str) and len(value) > max_len:
            return value[: max_len // 2] + "\n...[Truncated]...\n" + value[-max_len // 2 :]
        return value

    def truncate(text):
        text = history_pattern.sub(lambda match: f"<{match.group(1)}>[...]</{match.group(1)}>", text)
        for pattern in patterns.values():
            text = pattern.sub(lambda match: match.group(1) + truncate_str(match.group(2)) + match.group(3), text)
        return text

    for index, message in enumerate(messages):
        if index >= len(messages) - keep_recent and not force:
            break
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = truncate(content)
    return messages


def trim_messages_history(history, context_win):
    compress_history_tags(history)
    cost = sum(len(json.dumps(message, ensure_ascii=False)) for message in history)
    if cost <= context_win * 3:
        return history
    target = context_win * 3 * 0.6
    while len(history) > 5 and cost > target:
        history.pop(0)
        while history and history[0].get("role") != "user":
            history.pop(0)
        cost = sum(len(json.dumps(message, ensure_ascii=False)) for message in history)
    return history


def make_client_for_model(model_name: str) -> LLMClient | None:
    """Create a KiroAcpBackend client targeting a specific model, or None if kiro-cli is missing."""
    kiro_bin = _find_kiro_cli()
    if not kiro_bin:
        return None
    return LLMClient(KiroAcpBackend(kiro_bin, kiro_model=model_name))


def load_clients_from_env() -> list[LLMClient]:
    clients: list[LLMClient] = []
    kiro_bin = _find_kiro_cli()
    if kiro_bin:
        clients.append(LLMClient(KiroAcpBackend(kiro_bin, os.environ.get("KIRO_MODEL"))))
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key:
        clients.append(LLMClient(AnthropicBackend(anthropic_key)))
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        clients.append(LLMClient(OpenAIBackend(openai_key)))
    clients.append(LLMClient())
    return clients
