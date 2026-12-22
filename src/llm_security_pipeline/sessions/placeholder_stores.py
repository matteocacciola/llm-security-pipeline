"""
placeholder_stores.py
A masking table that outlives the request.

Not needed when one process masks, calls the model and puts the data back,
and the application sends the history again each turn. Needed when an agent
stops and resumes on another server, when a queue worker handles the reply,
or when the provider keeps the conversation.

It means keeping personal data, so: values are encrypted with a key Redis
never sees, neither the names nor the user can be read from the keys, and
everything expires.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from redis.asyncio import Redis

_NONCE_BYTES = 12
MIN_ENCRYPTION_KEY_BYTES = 32


@runtime_checkable
class PlaceholderStore(Protocol):
    """Where a conversation's placeholders are kept. Numbers have to be given
    out atomically: two requests of one conversation can overlap, and one
    placeholder must never stand for two values."""

    async def assign(
        self, conversation: str, values: Sequence[tuple[str, str]], taken: Collection[str],
    ) -> dict[str, str]:
        """Give each (label, value) a placeholder, the one it already has if
        any and never one that was in `taken`, in this call or an earlier one.
        A conversation whose table was lost must not get the same numbers
        again for other values. Returns the whole conversation's table,
        value by placeholder."""
        ...

    async def load(self, conversation: str) -> dict[str, str]:
        """The conversation's table, empty if there is none."""
        ...


# One hash per conversation: d:<digest> is the placeholder of a value,
# v:<placeholder> the encrypted value, n:<label> the last number given out,
# x:<placeholder> one the user wrote. Numbering starts at a random point: when
# a table expires or the key changes, the provider still has the placeholders
# of the old one, and they must not come to mean somebody else.
_ASSIGN = """
redis.call('HSETNX', KEYS[1], 'start', ARGV[2])
local start = redis.call('HGET', KEYS[1], 'start')
local count = tonumber(ARGV[3])
for i = 1, count do redis.call('HSET', KEYS[1], 'x:' .. ARGV[3 + i], '') end
for i = 4 + count, #ARGV, 3 do
  local digest, label, sealed = ARGV[i], ARGV[i + 1], ARGV[i + 2]
  if redis.call('HEXISTS', KEYS[1], 'd:' .. digest) == 0 then
    local name
    redis.call('HSETNX', KEYS[1], 'n:' .. label, start)
    repeat
      name = '<' .. label .. '_' .. redis.call('HINCRBY', KEYS[1], 'n:' .. label, 1) .. '>'
    until redis.call('HEXISTS', KEYS[1], 'x:' .. name) == 0
    redis.call('HSET', KEYS[1], 'd:' .. digest, name, 'v:' .. name, sealed)
  end
end
redis.call('EXPIRE', KEYS[1], ARGV[1])
return redis.call('HGETALL', KEYS[1])
"""


class RedisPlaceholderStore:
    """`encryption_key` comes from your secret manager, the same in every
    process, at least 32 random bytes. With a different key a conversation
    starts from an empty table, as after expiry: placeholders in answers to
    older messages are no longer replaced.

    `ttl_seconds` runs from the last message masked. The client is yours to
    close, and must not have `decode_responses=True`.
    """

    def __init__(
        self,
        redis_client: "Redis",
        encryption_key: bytes,
        *,
        ttl_seconds: int = 24 * 3600,
        key_prefix: str = "sentinel:masking:",
    ):
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as exc:
            raise RuntimeError(
                "RedisPlaceholderStore needs the 'cryptography' package. Install with: "
                "pip install 'llm-security-pipeline[redis-masking]'"
            ) from exc
        if len(encryption_key) < MIN_ENCRYPTION_KEY_BYTES:
            raise ValueError(f"encryption_key must be at least {MIN_ENCRYPTION_KEY_BYTES} bytes.")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        self._redis = redis_client
        self._ttl = ttl_seconds
        self._prefix = key_prefix
        self._digest_key = hmac.digest(encryption_key, b"placeholder digests", "sha256")
        self._cipher = AESGCM(hmac.digest(encryption_key, b"placeholder values", "sha256"))

    def _digest(self, *parts: str) -> str:
        # Keyed: a plain hash of a name is found by trying names.
        message = b"".join(len(p.encode()).to_bytes(8, "big") + p.encode() for p in parts)
        return hmac.new(self._digest_key, message, hashlib.sha256).hexdigest()

    def _open(self, conversation: str, fields: Mapping[Any, Any]) -> dict[str, str]:
        return {
            name[2:].decode(): self._cipher.decrypt(
                sealed[:_NONCE_BYTES], sealed[_NONCE_BYTES:], conversation.encode(),
            ).decode()
            for name, sealed in fields.items() if name.startswith(b"v:")
        }

    async def assign(
        self, conversation: str, values: Sequence[tuple[str, str]], taken: Collection[str],
    ) -> dict[str, str]:
        arguments: list[str | bytes | int] = [
            self._ttl, 100_000 + secrets.randbelow(900_000), len(taken), *taken,
        ]
        for label, value in values:
            nonce = os.urandom(_NONCE_BYTES)
            sealed = nonce + self._cipher.encrypt(nonce, value.encode(), conversation.encode())
            arguments += [self._digest(conversation, label, value), label, sealed]
        flat = await self._redis.eval(  # type: ignore[misc]
            _ASSIGN, 1, self._prefix + self._digest(conversation), *arguments,  # type: ignore[arg-type]
        )
        # RESP3 answers with a mapping, RESP2 with a flat list.
        fields = flat if isinstance(flat, dict) else dict(zip(flat[::2], flat[1::2], strict=True))
        return self._open(conversation, fields)

    async def load(self, conversation: str) -> dict[str, str]:
        fields = await self._redis.hgetall(self._prefix + self._digest(conversation))  # type: ignore[misc]
        return self._open(conversation, fields)
