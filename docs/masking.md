# Masking personal data

Hiding personal data from the model, and putting it back in the answer.

[← Back to README](../README.md)

## How it works

```python
from llm_security_pipeline import Masking, SecurityPipeline
from llm_security_pipeline.contrib.onnx_models import GlinerRecognizer

pipeline = SecurityPipeline(
    session_identity="authenticated",
    masking=Masking(GlinerRecognizer()),
)

pre = await pipeline.pre_process(message, session_id=session_id, principal=user)
if pre.blocked:
    ...
masked = await pipeline.mask([*history, pre.sanitized.wrapped_text])
reply = await call_the_model(masked.texts)
result = await pipeline.post_process(reply, principal=user, masked=masked)
```

"Mario Rossi, m.rossi@example.com" is sent as `<PERSON_1>, <EMAIL_1>`. The
model answers about `<PERSON_1>`, and `result.safe_text` says "Mario Rossi".

Mask everything you send in one call, history included: the same value gets
the same placeholder throughout, and with the same history it gets it again at
the next turn. Leave your own system prompt out of it.

A name recognized in one message is hidden in the others too, even where the
recognizer misses it, and a full name also in other capitals.

A streamed answer works the same way:

```python
guarded = pipeline.guard_stream(model_stream, principal=user, masked=masked)
async for text in guarded:
    await websocket.send(text)
if guarded.blocked:
    await websocket.replace(guarded.replacement_text)
```

With LangChain there is nothing to call: `GuardedChatModel` masks the whole
conversation, tool results and earlier tool calls included, and puts the data
back in the reply. Images, files and reasoning blocks signed by the provider
are sent as they are.

## What is masked

| | Found by |
|---|---|
| Credentials, email addresses, phone numbers, IBANs, cards, tax codes and your own patterns | The same rules as the output guard. Nothing to install |
| People, places, organizations | A recognizer. `GlinerRecognizer` needs the `models` extra; anything with a `find(text)` that returns `Entity` objects will do |
| Dates | Nothing, by default, so that the model can reason about them. `Masking(also=["date"])` masks dates in digits, such as 12/03/1980. "12 March 1980" stays, unless your recognizer reports it as `date` |

A recognizer is a model and makes mistakes both ways. Some names will be
missed, more of them in some languages than in others, and some ordinary words
masked: they come back in the answer, but the model does not see them.

A text that is JSON, alone or wrapped as data, is read without its escapes:
`Jos\u00e9` is sent as `José`, and a space is added after `\n`, so that a name
on a new line is seen. It stays valid JSON. JSON in the middle of other text is
read as it is written, and a name next to an escape can be missed there: pass
it as a text of its own.

### Choosing the model files

`GlinerRecognizer` downloads its model the first time it is created;
`model_dir=` uses files you have already. `weights=` chooses between three
versions of it:

| `weights=` | Download | Memory | Per sentence | Names found, Italian / English | Right among those reported |
|---|---|---|---|---|---|
| `"fp32"` (default) | 1.2 GB | about 2 GB | 50 to 60 ms | 91% / 90% | 91% / 90% |
| `"fp16"` | 0.6 GB | about 1.1 GB | about 160 ms | the same | the same |
| `"uint8"` | 0.35 GB | about 0.9 GB | about 40 ms | 84% / 85% | 93% / 94% |

On a server with little memory use `"fp16"`: same names, more time. On long
texts the default is about 1.6 times as fast as `"fp16"`, not three times.
`"uint8"` was also weaker in Chinese and Japanese.

Measured on a laptop processor without a GPU, on 60 Italian and 60 English
sentences from Wikipedia: people, places and organizations together. The
sample is small and the English pronoun rule was written after seeing it, so
take the figures as an indication and measure on your own texts. A higher
`threshold` reports fewer ordinary words and misses more names.

### Measuring a recognizer

`EntityEvaluator` tells how many names a recognizer finds in your texts, and how
many of those it reports are names. You need some texts where they are marked,
one per line in a file:

```json
{"text": "Sono Mario Rossi", "entities": [{"start": 5, "end": 16, "category": "person"}], "group": "it"}
```

```python
from llm_security_pipeline import EntityEvaluator, load_texts

evaluator = EntityEvaluator(GlinerRecognizer(), categories=["person", "location", "organization"])
scores = await evaluator.score(load_texts("texts.jsonl"))
print(scores.report())        # by group and category
for text, entity in scores.missed:
    print(text.text[entity.start:entity.end])
```

- **Found means all of it.** Of "Mario Rossi", finding "Mario" lets "Rossi" out,
  so it counts as missed. `min_coverage=0.75` accepts three quarters.
- **What is reported is right** if at least half of it is personal data.
- **A wrong category does not matter**, because the name is hidden anyway. The
  exception is `date`: dates are let through, so a name taken for one counts as
  missed. If you use `Masking(also=["date"])`, pass `also=["date"]` here too.
  `match_category=True` makes every category count; their names in your texts
  then have to be those of the recognizer.
- **A text the recognizer failed on is in `scores.errors`** and in no other
  figure. In an automatic check look at that too, not only at the recall. If no
  text could be read, or none has the `categories` you asked for, `score` raises
  `ValueError`.

It measures the recognizer alone. Email addresses, account numbers and the rest
of what the rules find are not in the figures, and neither is what masking adds:
a name found in one sentence and hidden in the others too.

## When something goes wrong

If the text cannot be checked, `mask` raises `MaskingUnavailable` and there is
nothing to send. Answer with a 503. There is no setting to let it through.
`Masking(timeout_seconds=...)`, 30 by default, bounds the wait.

Without a GPU, `GlinerRecognizer` reads about 1,500 characters a second. Each
text is read once and its findings remembered, as positions, so a turn costs
the new message and not the history. The first call for a long history or a
long document pays for all of it: raise the timeout if you send those.

In shadow mode `mask` returns the texts as they are and never raises. The
audit log and the metrics say how many values it would have masked.

## What is not put back

- **Anything inside a link**, because it would be sent to whoever owns the
  address. A link that contained a masked address stays with the placeholder.
- **Placeholders the user wrote.** `<PERSON_1>` in a message is text, and that
  number is not used for anybody.

The answer is checked first and the data put back afterwards, so an address
the model made up is still redacted.

## When one process is not enough

The table is in the `Masked` you get back and disappears with it. Keep it in
Redis if:

- an agent stops, for example to wait for an approval, and resumes on another
  server;
- a queue worker handles the reply;
- the provider keeps the conversation and you send only the new message.

```python
from llm_security_pipeline import RedisPlaceholderStore

masking = Masking(
    GlinerRecognizer(),
    store=RedisPlaceholderStore(redis_client, encryption_key, ttl_seconds=24 * 3600),
)

masked = await pipeline.mask([message], session_id=session_id, principal=user)
# elsewhere
masked = await pipeline.recall_masked(session_id, principal=user)
result = await pipeline.post_process(reply, principal=user, masked=masked)
```

It needs the `redis-masking` extra and a key of at least 32 random bytes from
your secret manager, the same in every process. Values are encrypted, neither
the user nor the values can be read from the Redis keys, and a table expires
`ttl_seconds` after the last message. There is one per session and principal.
If Redis does not answer, `mask` raises. After changing the key, conversations
start from an empty table. The same goes for one that expired: placeholders in
replies to older messages stay as they are, and their numbers do not come back
for somebody else, because each table starts from a random one.
