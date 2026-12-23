"""What leaves for the provider with masking on, read from the HTTP request.

`test_masking_langchain.py` stops at the messages a model is given. A real
client then rewrites them into the provider's format, and that is the last
place where a value could still get out. Here the client is a real one and
only the network is not.
"""

from __future__ import annotations

import json
import re

import pytest

pytest.importorskip("langchain_openai")

import httpx2  # what the OpenAI client sends requests with
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from llm_security_pipeline import Entity, Masking, SecurityPipeline
from llm_security_pipeline.contrib.langchain import GuardedChatModel

IBAN = "IT60X0542811101000000123456"
TAX_CODE = "MRTMTT91D08F205J"
EMAIL = "anna@example.com"
VALUES = ("Anna", "José", IBAN, TAX_CODE, EMAIL)

REPLY = "Scrivo a <PERSON_1> e <PERSON_2>, IBAN <IBAN_1>"
RESTORED = f"Scrivo a Anna e José, IBAN {IBAN}"


class Names:
    name = "names"

    def find(self, text):
        return [Entity(m.start(), m.end(), "person") for m in re.finditer(r"\b(?:Anna|José)\b", text)]


def conversation():
    """A value in every place a client copies into the request."""
    return [
        SystemMessage(f"Documento: Anna, codice fiscale {TAX_CODE}"),
        HumanMessage("Sono José", name="José"),
        AIMessage("Cerco Anna", tool_calls=[
            {"name": "find", "id": "call_1", "type": "tool_call", "args": {"who": ["José", {"iban": IBAN}]}},
        ]),
        ToolMessage(json.dumps({"mail": EMAIL, "name": "José", "text": "Saluti,\nAnna"}), tool_call_id="call_1"),
        HumanMessage([{"type": "text", "text": f"Scrivi a Anna, IBAN {IBAN}"}]),
    ]


def chat_reply(streamed):
    head = {"id": "x", "created": 1, "model": "m"}
    if not streamed:
        choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": REPLY}}
        return httpx2.Response(200, json={**head, "object": "chat.completion", "choices": [choice]})
    pieces = [{"content": REPLY[i:i + 4]} for i in range(0, len(REPLY), 4)]
    events = [
        {**head, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": end}]}
        for delta, end in [*((piece, None) for piece in pieces), ({}, "stop")]
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)


def responses_reply():
    return httpx2.Response(200, json={
        "id": "resp_1", "object": "response", "created_at": 1, "model": "m", "status": "completed",
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "output": [{
            "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": REPLY, "annotations": []}],
        }],
    })


def strings(value):
    """Every string in a request, also in JSON written inside a string, where
    "José" is spelled with an escape."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value
        try:
            inner = json.loads(value)
        except ValueError:
            return
        if isinstance(inner, (dict, list)):
            yield from strings(inner)


@pytest.mark.parametrize("api, streamed", [("chat", False), ("chat", True), ("responses", False)])
async def test_no_value_is_in_the_request_and_the_user_reads_them_all(api, streamed):
    requests = []

    def provider(request):
        requests.append(request)
        return responses_reply() if api == "responses" else chat_reply(streamed)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as client:
        model = ChatOpenAI(
            model="m", api_key="not-a-key", base_url="http://provider.invalid/v1", max_retries=0,
            use_responses_api=api == "responses", http_async_client=client,
        )
        pipeline = SecurityPipeline(session_identity="untrusted", masking=Masking(Names()))
        guarded = GuardedChatModel(pipeline=pipeline, model=model)
        if streamed:
            answer = "".join([chunk.content async for chunk in guarded.astream(conversation())])
        else:
            answer = (await guarded.ainvoke(conversation())).content

    [request] = requests
    assert request.url.path == ("/v1/responses" if api == "responses" else "/v1/chat/completions")
    body = json.loads(request.content)
    assert body.get("stream", False) is streamed
    sent = "\n".join([str(request.url), *request.headers.values(), *strings(body)])
    assert [value for value in VALUES if value in sent] == []
    # Not because the client left the text out.
    for placeholder in ("<PERSON_1>", "<PERSON_2>", "<IBAN_1>", "<IT_CODICE_FISCALE_1>", "<EMAIL_1>"):
        assert placeholder in sent
    assert answer == RESTORED
