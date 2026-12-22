"""
LangChain integration.

Three pieces, each a plain Runnable or wrapper, composable with `|`:

    from llm_security_pipeline.contrib.langchain import (
        GuardedChatModel, guard_retriever, guard_tool,
    )

    model     = GuardedChatModel(pipeline, ChatOpenAI())      # pre_process + post_process, streaming too
    retriever = guard_retriever(pipeline, vector_store.as_retriever())   # pre_process_external_batch
    tool      = guard_tool(pipeline, my_tool, scopes=["crm:read"])       # authorized_tool_call

    chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | model

--- What is guarded where --------------------------------------------------

`GuardedChatModel` sits in front of any chat model. The last human
message goes through `pre_process`; if it is blocked the model is never
called and the reply is the refusal. The system message is replaced by
the pipeline's *planted* system prompt when a canary is configured. The
model's reply goes through `post_process` (or `guard_stream` when
streamed), so secrets, the canary and cross-tenant identifiers are caught
on the way out. Session and principal come from the call's `config`
(`configurable.session_id`, `configurable.principal`), which is how
LangChain threads per-request identity through a chain.

With `SecurityPipeline(masking=...)`, personal data is replaced in every
message before the model sees it: the history, documents put in a system
message, tool results and the arguments of earlier tool calls. Only the
planted system prompt is sent as it is. The data is put back in the reply,
streamed or not. If it cannot be looked for, `MaskingUnavailable` is raised
and the model is not called. Images, files and reasoning signed by the
provider are sent as they are.

`guard_retriever` wraps a retriever: every returned document goes through
`pre_process_external_batch`, blocked documents are dropped, and — when
documents carry a `document_id` in metadata and a provenance store is
configured — `verify_retrieved` drops the ones that do not verify. The
surviving page content is wrapped as data, which is the structural
defence. In shadow mode no document is dropped: the verdicts are in the
audit log and the score in the document's metadata. A `closed` failure
policy still applies there.

`guard_tool` wraps a tool so every invocation runs behind
`authorized_tool_call` with a token issued for exactly that action and
principal: budget, scope, replay, and the result scanned on its way back.

--- Why not a callback handler --------------------------------------------

LangChain callbacks observe; they cannot rewrite an input or withhold an
output. A guard that can only watch is an audit log, and the pipeline
already has one of those. These wrappers sit *in* the chain, where a
blocked input stops the model from being called at all.
"""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

try:
    from langchain_core.documents import Document
    from langchain_core.language_models import BaseChatModel, LanguageModelInput
    from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.runnables import RunnableConfig, RunnableLambda, ensure_config
except ImportError as exc:  # pragma: no cover - depends on the extra
    raise ImportError(
        "llm_security_pipeline.contrib.langchain needs langchain-core. Install it with "
        "pip install 'llm-security-pipeline[langchain]'."
    ) from exc

from ..pipeline import SecurityPipeline, ToolResultBlocked
from ..services.masking import Masked
from ..services.rate_limiter import RateLimitExceeded
from ..services.sanitizer import normalize_text, wrap_as_data

BLOCKED_REPLY = "I can't help with that request."


def _identity(config: RunnableConfig | None) -> tuple[str | None, str | None]:
    """session_id and principal from the run's `configurable` block."""
    conf = (config or {}).get("configurable", {}) or {}
    return conf.get("session_id"), conf.get("principal")


# In a block of content, what is not text: a provider matches a tool's result
# to its call by some of these, and refuses the message if others change.
_NOT_TEXT = frozenset({
    "type", "id", "name", "url", "mime_type", "media_type", "data", "base64", "file_data",
    "signature", "thought_signature", "thoughtSignature", "cache_control",
})
# Shorter whole numbers are amounts and counts, not cards or phones.
_MIN_NUMBER = 10**7


def _arguments(value: Any, change: Callable[[str], str]) -> Any:
    """The arguments of a tool call: any part may be personal data."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) >= _MIN_NUMBER:
        written = str(value)
        changed = change(written)
        return value if changed == written else changed
    if isinstance(value, list):
        return [_arguments(item, change) for item in value]
    if isinstance(value, dict):
        return {key: _arguments(item, change) for key, item in value.items()}
    return value


def _json_arguments(value: Any, change: Callable[[str], str]) -> Any:
    """The same when they may be JSON in a string, where a name can be hidden
    by the escapes around and inside it."""
    if not isinstance(value, str):
        return _arguments(value, change)
    try:
        parsed = json.loads(value)
    except ValueError:
        return change(value)
    if not isinstance(parsed, (dict, list)):
        return change(value)
    changed = _arguments(parsed, change)
    return value if changed == parsed else json.dumps(changed, ensure_ascii=False)


def _content(content: Any, change: Callable[[str], str]) -> Any:
    """Every text in a message's content. Blocks of a kind not known here are
    read as well: what is left out is listed, not what is let in."""
    if isinstance(content, str):
        return content if content.startswith("data:") else change(content)
    if isinstance(content, list):
        return [_content(block, change) for block in content]
    if not isinstance(content, dict):
        return content
    if "signature" in content or content.get("type") == "redacted_thinking":
        # Signed by the provider, which refuses it if it changes.
        return content
    block = {}
    for key, value in content.items():
        if key in ("input", "args", "arguments", "json"):
            block[key] = _json_arguments(value, change)
        elif key == "data" and content.get("type") == "text":
            block[key] = _content(value, change)
        elif key in _NOT_TEXT or key.endswith("_id") or key.startswith("encrypted"):
            block[key] = value
        else:
            block[key] = _content(value, change)
    return block


def _with_text(message: BaseMessage, change: Callable[[str], str]) -> BaseMessage:
    """A copy of `message` with `change` applied to every text the model reads."""
    update: dict[str, Any] = {"content": _content(message.content, change)}
    for field in ("tool_calls", "invalid_tool_calls"):
        if calls := getattr(message, field, None):
            update[field] = [{**call, "args": _json_arguments(call["args"], change)} for call in calls]
    # The same calls as the provider wrote them, which some integrations send
    # back instead.
    extra = dict(message.additional_kwargs)
    if calls := extra.get("tool_calls"):
        extra["tool_calls"] = [{**call, "function": _content(call.get("function"), change)} for call in calls]
    if "function_call" in extra:
        extra["function_call"] = _content(extra["function_call"], change)
    if message.name and not isinstance(message, ToolMessage):
        # Who wrote it. Providers do not allow "<" and ">" there.
        name = change(message.name)
        update["name"] = name if name == message.name else re.sub(r"[^\w-]+", "_", name).strip("_")
    return message.model_copy(update={**update, "additional_kwargs": extra})


def _text(content: Any) -> str:
    """What a reply says: its text blocks, without reasoning or tool calls."""
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else block.get("text") or ""
        for block in content if isinstance(block, str) or block.get("type") == "text"
    )


def _wrapped_blocks(content: list[Any]) -> list[Any]:
    """A message made of blocks, with its text marked as data."""
    def wrapped(text: str) -> str:
        return wrap_as_data(normalize_text(text))

    return [
        wrapped(block) if isinstance(block, str)
        else {**block, "text": wrapped(block["text"])} if block.get("type") == "text"
        else block
        for block in content
    ]


class GuardedChatModel(BaseChatModel):
    """A chat model with the pipeline in front of and behind it.

    Subclassing BaseChatModel rather than wrapping with a RunnableLambda
    keeps the result a chat model for every consumer that checks
    `isinstance(x, BaseChatModel)`. The reply is its text: tool calls are not
    passed on, and `.bind_tools` and `.with_structured_output` are not
    available. Only the async paths are guarded — the pipeline is async —
    and the sync ones raise, loudly, rather than run unguarded.
    """

    pipeline: Any
    model: Any

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return f"guarded({getattr(self.model, '_llm_type', type(self.model).__name__)})"

    # -- sync: refused, not silently unguarded ---------------------------

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise RuntimeError(
            "GuardedChatModel guards the async paths only (the pipeline is async). "
            "Use ainvoke/astream, or asyncio.run(...) around a sync call site."
        )

    # -- async ------------------------------------------------------------

    def _prepare(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], HumanMessage | None]:
        """Swap in the planted system prompt; find the message to scan."""
        planted = self.pipeline.planted_system_prompt
        out: list[BaseMessage] = []
        saw_system = False
        for message in messages:
            if isinstance(message, SystemMessage) and planted is not None and not saw_system:
                out.append(SystemMessage(content=planted))
                saw_system = True
            else:
                out.append(message)
        if planted is not None and not saw_system:
            out.insert(0, SystemMessage(content=planted))
        last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        return out, last_human

    async def _pre(self, messages: list[BaseMessage], config: RunnableConfig | None):
        session_id, principal = _identity(config)
        prepared, last_human = self._prepare(messages)
        if last_human is None:
            prepared, masked = await self._mask(prepared, session_id, principal)
            return prepared, None, principal, masked
        content = last_human.content
        texts: list[str] = []
        _content(content, lambda text: texts.append(text) or text)  # type: ignore[func-returns-value]
        text = content if isinstance(content, str) else "\n".join(texts)
        pre = await self.pipeline.pre_process(text, session_id=session_id, principal=principal)
        if pre.blocked:
            return prepared, pre, principal, None
        # The model sees the sanitized, data-wrapped text, not the raw one.
        sent = pre.sanitized.wrapped_text if isinstance(content, str) else _wrapped_blocks(content)
        prepared = [last_human.model_copy(update={"content": sent}) if m is last_human else m for m in prepared]
        prepared, masked = await self._mask(prepared, session_id, principal)
        return prepared, pre, principal, masked

    async def _mask(
        self, messages: list[BaseMessage], session_id: str | None, principal: str | None,
    ) -> tuple[list[BaseMessage], Masked | None]:
        if self.pipeline.masking is None:
            return messages, None
        planted = self.pipeline.planted_system_prompt
        open_to_masking = [
            not (planted is not None and isinstance(m, SystemMessage) and m.content == planted) for m in messages
        ]
        texts: list[str] = []

        def collect(text: str) -> str:
            texts.append(text)
            return text

        for message, masks in zip(messages, open_to_masking, strict=True):
            if masks:
                _with_text(message, collect)
        masked = await self.pipeline.mask(texts, session_id=session_id, principal=principal)
        # The same walk again, in the same order.
        replaced = iter(masked.texts)
        return [
            _with_text(message, lambda _text: next(replaced)) if masks else message
            for message, masks in zip(messages, open_to_masking, strict=True)
        ], masked

    async def _agenerate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs,
    ) -> ChatResult:
        # Also what LangChain carries along inside a chain or graph.
        config = ensure_config(kwargs.pop("config", None))
        prepared, pre, principal, masked = await self._pre(messages, config)
        if pre is not None and pre.blocked:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=BLOCKED_REPLY))])
        reply = await self.model.ainvoke(prepared, config=config, stop=stop, **kwargs)
        text = _text(reply.content)
        post = await self.pipeline.post_process(text, principal=principal, masked=masked)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=post.safe_text))])

    async def _astream(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs,
    ) -> AsyncIterator[ChatGenerationChunk]:
        # Also what LangChain carries along inside a chain or graph.
        config = ensure_config(kwargs.pop("config", None))
        prepared, pre, principal, masked = await self._pre(messages, config)
        if pre is not None and pre.blocked:
            yield ChatGenerationChunk(message=AIMessageChunk(content=BLOCKED_REPLY))
            return

        async def source() -> AsyncIterator[str]:
            async for chunk in self.model.astream(prepared, config=config, stop=stop, **kwargs):
                content = _text(chunk.content)
                if content:
                    yield content

        guarded = self.pipeline.guard_stream(source(), principal=principal, masked=masked)
        async for text in guarded:
            yield ChatGenerationChunk(message=AIMessageChunk(content=text))
        if guarded.blocked:
            # The replace-on-block contract cannot be expressed in a token
            # stream: what was streamed is out. The refusal is appended and
            # the block is flagged in response metadata, so a UI that
            # renders metadata can replace, and one that cannot at least
            # shows the refusal.
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=f"\n{guarded.replacement_text}",
                    response_metadata={"llm_security_blocked": True, "llm_security_reason": guarded.reason},
                )
            )

    # LangChain calls _generate/_agenerate through generate_prompt with
    # the config already consumed; ainvoke on a chat model goes via
    # agenerate_prompt(..., **kwargs) where the run config is not passed
    # down. Override ainvoke/astream so the config reaches _pre.
    async def ainvoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        messages = self._convert_input(input).to_messages()
        result = await self._agenerate(messages, stop=stop, config=config, **kwargs)
        message = result.generations[0].message
        return message if isinstance(message, AIMessage) else AIMessage(content=str(message.content))

    async def astream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessageChunk]:
        messages = self._convert_input(input).to_messages()
        async for chunk in self._astream(messages, stop=stop, config=config, **kwargs):
            message = chunk.message
            yield message if isinstance(message, AIMessageChunk) else AIMessageChunk(content=str(message.content))


def guard_retriever(pipeline: SecurityPipeline, retriever: BaseRetriever):
    """A retriever whose documents are scanned, verified and data-wrapped."""

    async def guarded(query: str, config: RunnableConfig | None = None) -> list[Document]:
        session_id, principal = _identity(config)
        documents = await retriever.ainvoke(query, config=config)
        if not documents:
            return []
        chunks = [
            (doc.page_content, str(doc.metadata.get("document_id") or doc.metadata.get("source") or f"doc:{i}"))
            for i, doc in enumerate(documents)
        ]
        scans = await pipeline.pre_process_external_batch(chunks, session_id=session_id, principal=principal)
        enforcing = pipeline.enforcement == "enforce"
        kept: list[Document] = []
        for doc, scan in zip(documents, scans, strict=True):
            if scan.blocked and enforcing:
                continue
            document_id = doc.metadata.get("document_id")
            if document_id and pipeline.ingest_guard.provenance_store is not None:
                verdict = await pipeline.verify_retrieved(doc.page_content, document_id=str(document_id))
                if not verdict.trusted and enforcing:
                    continue
            kept.append(Document(
                # An oversized document has no normalized text, and only
                # gets this far in shadow mode.
                page_content=wrap_as_data(
                    scan.original_text if scan.oversized else scan.normalized_text,
                    tag="RETRIEVED_DOCUMENT",
                ),
                metadata={**doc.metadata, "llm_security_risk_score": scan.risk_score},
            ))
        return kept

    return RunnableLambda(guarded)


def guard_tool(pipeline: SecurityPipeline, tool: Any, scopes: list[str], action: str | None = None):
    """A tool that runs behind authorized_tool_call.

    `tool` is anything with a name and an `ainvoke`/`arun`/callable; the
    action defaults to its name. A token is issued per invocation for that
    action and the caller's principal, so a leaked token buys one call of
    one tool for one user.
    """
    name = action or getattr(tool, "name", None) or getattr(tool, "__name__", "tool")
    if name not in scopes:
        raise ValueError(f"action {name!r} must be one of the scopes the token is issued with: {scopes}")

    async def call(tool_input: Any) -> Any:
        if hasattr(tool, "ainvoke"):
            return await tool.ainvoke(tool_input)
        outcome = tool(tool_input)
        return await outcome if inspect.isawaitable(outcome) else outcome

    async def guarded(tool_input: Any, config: RunnableConfig | None = None) -> Any:
        session_id, principal = _identity(config)
        token = pipeline.scope_guard.issue_token("langchain", scopes, subject=principal)
        try:
            return await pipeline.authorized_tool_call(
                token, name, call, tool_input, session_id=session_id, principal=principal,
            )
        except ToolResultBlocked as exc:
            return {"error": "tool result withheld by the security layer", "action": exc.action}
        except RateLimitExceeded:
            return {"error": "tool call budget exceeded", "action": name}

    return RunnableLambda(guarded)

