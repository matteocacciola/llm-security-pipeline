# Changelog

All notable changes to this project are documented here. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project uses [Semantic Versioning](https://semver.org/) — with the caveat
that pre-1.0 minor releases may include breaking changes, called out below.

## [Unreleased]

## [0.5.0] — 2026-12-23

### Added

- **`TopicDetector`**, for texts about something they should not be about, such
  as acquisitions or forecasts. You give it example sentences for each topic
  and any function that turns texts into vectors; the library brings no model.
  `threshold` has no default, because models do not share a scale. See
  `docs/detection-and-tuning.md`.
- **`EntityEvaluator`**, to measure any recognizer on your own texts: precision,
  recall and F2 by category and by group, such as the language, and the lists of
  what was missed and what was reported by mistake. A name found only in part
  counts as missed. `load_texts` reads the marked texts from a file. See
  `docs/masking.md`.

### Fixed

- `load_samples` could not read a file with a text that contains one of the
  rarer line separators, such as U+2028.

## [0.4.1] — 2026-12-23

### Fixed

- **Masking let names through in JSON.** In a text that is JSON, such as most
  tool results, a name with an accent (`Jos\u00e9`) or at the start of a line
  (`\nAnna`) was not recognized and reached the model. An email address or
  account number at the start of a line was recognized with the `n` of the
  escape, or not at all, and could leave JSON that does not parse. `mask` now
  writes such letters as they are and adds a space after an escaped line break.

## [0.4.0] — 2026-12-22

### Added

- **Local models for any language**, behind the new `models` extra:
  `InjectionClassifier`, a detector for attacks the phrase lists do not have,
  and `GlinerRecognizer`, which finds people, places and organizations, with
  `weights=` to trade memory for speed (see `docs/masking.md`). Both
  run on the machine, are downloaded at a pinned revision, and refuse to start
  if they do not work on its processor.
- `Entity` and `EntityRecognizer`, the interface for anything that can say
  where personal data is in a text.
- **Reversible masking of personal data.** `SecurityPipeline(masking=Masking(...))`
  and `await pipeline.mask([...])` replace names, addresses, account numbers
  and credentials with placeholders such as `<PERSON_1>` before the model sees
  them; `post_process(reply, masked=masked)` puts them back after the answer
  has been checked, and never inside a link. `guard_stream(..., masked=masked)`
  does the same for a stream, and LangChain's `GuardedChatModel` for the whole
  conversation. If the text cannot be checked, `MaskingUnavailable` is raised
  and nothing is sent. See `docs/masking.md`.
- `RedisPlaceholderStore`, behind the `redis-masking` extra, for when the
  process that puts the data back is not the one that masked it. Encrypted,
  with an expiry.
- **Semantic detectors at ingest.** `ingest_document` and `ingest_batch` now ask
  the registered detectors, reading long documents in pieces. If an enforcing
  one does not answer, a document that would have been accepted is quarantined
  with the reason `detector_unavailable`; `unchecked_documents()` lists these,
  apart from the review queue, to be ingested again. One already accepted and
  unchanged stays accepted. If you have enforcing detectors, expect ingestion
  to take longer and to hold back more. The `ingest` audit event has a new
  `detectors` field.
- Metrics: `masking_errors_total`, and `findings_total` with `stage="masking"`.
- Audit: a `masking` event with how many values of each category, never which.
  `AUDIT_SCHEMA_VERSION` is now 7.

### Fixed

- **LangChain: replies and messages made of blocks.** `GuardedChatModel` showed
  the user the Python form of a reply that came as a list of blocks, as OpenAI's
  Responses API and Claude with thinking send it; it now shows its text. A user
  message with an image reached the model as text, image included; now only its
  text is wrapped and the image stays.
- **LangChain: session and principal inside a chain or graph.** Calling
  `GuardedChatModel` in a node without passing `config` on lost them.
- `ingest_batch` wrote its records outside the failure policy: no timeout, no
  circuit breaker, and the backend's own exception instead of
  `BackendUnavailable`. It now does as `ingest_document`.
- The documentation of `GuardedChatModel` said that `bind_tools` and
  `with_structured_output` work. They do not.
- The OpenTelemetry example in `PythonLoggingAuditLogger` imported
  `LoggingHandler` from a module that does not have it.

## [0.3.1] — 2026-12-22

### Fixed

- **The circuit breaker counted failures that were not consecutive.** A
  successful call was never recorded, so `failure_threshold` isolated
  failures over the life of a process were enough to open it, and after an
  outage a single failure reopened it. Successes now reset the count.
  Reads and writes of a store have separate breakers, so that a read-only
  replica answering reads does not hide failing writes; `open_breakers` in
  `health()` can now contain keys such as `token_replay:reads`.
- **After `recovery_seconds` every waiting request reached the backend**,
  not one. A single probe is now admitted; the others follow the failure
  policy until it answers. A cancelled probe gives its place to the next
  request.
- **`health()` closed an open breaker by reading it** once the recovery
  period was over. Reading the state no longer changes it.
- **Findings that overlap only in part were not fully redacted.** The longer
  one was redacted and the rest of the other reached the user. Overlapping
  findings are now redacted as one, labelled after the secret among them if
  there is one, otherwise after the longest.
- **Streaming could emit part of a finding that another one overlaps**, by
  moving the emission boundary out of one and into the other.
- **Streaming repeated raw text when a finding outgrew the hold-back**, just
  before its redaction.
- **A long enough URL passed through a stream unchecked.** Past the
  detection window its opening was no longer in sight when it closed. A
  link destination, image or fetching tag is now held until it closes,
  whatever its length, and so no longer leaks its front either.
- **With `exfil_allowed_hosts`, streaming could block an allowed image** whose
  host had only partly arrived. A URL is now judged once it is complete.
- **Streamed and buffered responses could treat the same URL differently**
  when it contained PII, or when a reference image was defined far from its
  use. Both now classify URLs as the model wrote them. In buffered responses
  this also ends a false positive: the redaction placeholder itself looked
  like an encoded payload, so a WhatsApp link lost its destination and an
  image with an order number in its path blocked the response. The other
  way round, personal data long enough to be a payload now counts as one: an
  image with a long email address in its path blocks a buffered response, as
  it already did a streamed one. The address of a `mailto:` link does not.
- **Brackets in the text of a link or image hid its URL** from `ExfilGuard`:
  `[![logo](a.png)](url)`, `[see [1]](url)` and `![a \] b](url)` were not
  checked.
- **Structured identifiers were redacted in part or not at all.** An IBAN
  was missed, or had only its digits redacted as a phone number: it now has
  its own category, `iban`, checked against the country's structure and
  the check digits, however it is spaced. An email address is redacted to the end
  of its domain (`.co.uk` was left visible), and an Italian tax code is found
  in lowercase too.
- **Dates were redacted as phone numbers.** A valid date written with hyphens
  or dots no longer is. Order numbers and IP addresses still are.
- **`generic_high_entropy_secret` depended on the rest of the line.** A
  lowercase hash blocked the response only if a capital letter came after it,
  and a stream could decide differently from a buffered response. The capital
  and the digit must now be in the token itself.
- **Nested suspicious URLs** damaged the text after them when neutralized.
- **A partial leak that did not block was not reported.**
  `leaked_before_holdback` in the audit event and `stream_leaks_total` now
  include PII whose front was emitted before it was recognized.
- **Error messages could carry user text into the audit log**, the
  application log and traces: the exceptions of detectors, extractors, stores
  and tools often quote what they were given. Only the type of the error is
  recorded now. The message is still in the exception, and on the results
  that have a place for it (see `docs/deployment.md`). Refusals by this
  library keep their reason in the audit log.
- **Batch scans ignored semantic detectors**, enforcing ones included, and
  so did `guard_retriever`. `pre_process_external_batch` now gives each chunk
  the verdict, metrics and audit event `pre_process_external` gives it. If
  you have detectors registered, expect their latency on retrieval, and
  chunks they block to be blocked. For a model that answers one text at a
  time set the new `Registration(max_concurrency=1)`, or a batch can make it
  time out.
- **`guard_retriever` dropped documents in shadow mode.** It keeps them all
  now, and blocked external content counts as `would_block_total` there
  rather than `blocks_total`.
- **A detector kept running after its request was refused** for being over
  budget. It is cancelled now.

### Changed

- `Registration` takes an optional `max_concurrency`. No limit by default,
  as before.
- `AUDIT_SCHEMA_VERSION` → 6: `reason` in `backend_degraded` and in denied
  `tool_call` events, `errors` under `detectors`, and `extractor_errors` in
  `media_scan` carry the type of an error instead of its message.

## [0.3.0] — 2026-09-04

The library has no external users yet, so this release squashes everything
done in one working session — a correctness review of the 0.2.0 codebase,
followed by five feature additions — into a single version rather than the
string of point releases it was actually built as. Test count over the
session: **234 → 474**.

### Fixed

Found by re-reading the library end to end and confirming each finding by
running it, not by inspection alone.

- **`OutputGuard.find_secrets` silently failed to redact every occurrence
  of a secret matched by a pattern with capture groups.** `findall()`
  returns capture groups instead of the whole match once a pattern has any;
  the old fallback resolved each group with `pattern.search(text)`, which
  restarts from position 0 and so returned the *first* match for every
  occurrence, leaving every occurrence after the first unredacted in the
  output. A pattern with exactly one group had a quieter version of the
  same bug: the bare group was replaced, but the identifying prefix (e.g.
  `key-`) survived. Custom patterns are the entire point of
  `pattern_config_path`, so this needed no exotic input to trigger — an
  ordinary regex with a group in it was enough. Rewritten around
  `finditer()`/span-based redaction throughout; see `test_redaction.py`.
- **`OutputGuard.redact` used `str.replace` per finding**, so a finding
  that was a substring of another corrupted the longer redaction depending
  on dict iteration order. Redaction is now computed from `(start, end,
  category)` spans, resolved by keeping the widest overlapping span and
  applying right-to-left in one pass, so ordering can no longer affect the
  result. Secrets outrank PII on an exact-position tie.
- **`ScopeGuard` generated a random per-process HMAC key when none was
  supplied**, so a capability token issued on one process failed
  verification — as "possible tampering" — on any other process sharing no
  key. Now logs an explicit warning at construction, and the signature
  error names the real cause (a process-local key) instead of accusing the
  token of forgery.
- **`CapabilityToken` had no `from_str()`** to pair with `to_str()`, so a
  token could be written down but never read back in another process —
  exactly the deployment this library targets. Added, with defensive
  parsing (16 KB size cap before touching untrusted input, `ScopeError` for
  every malformed shape rather than a raw `ValueError`/`JSONDecodeError`).
  The signature is verified over the exact bytes the token arrived as
  (`token.raw`), not a re-serialization of the parsed payload, removing an
  implicit dependency on the caller's JSON encoder producing byte-identical
  output to the issuer's.
- **`py.typed` was missing** from the package despite `pyproject.toml`
  declaring `Typing :: Typed`, so installed consumers received no type
  information. Added.

### Added — hardening

- **Input size caps.** `Sanitizer` and `OutputGuard` now refuse text over
  `max_scan_chars` (200,000 by default, both scanners) instead of scanning
  it, and mark the result `oversized`; `post_process` withholds an
  oversized model response instead of forwarding it unscanned. Refusing
  rather than truncating is deliberate: a truncated-but-reported-clean scan
  publishes an offset past which nothing is inspected. `max_scan_chars=None`
  opts out.
- **Bounded encoded-payload scanning.** `find_encoded_payloads` now caps
  the number of base64/hex-shaped candidates it decodes
  (`MAX_ENCODED_CANDIDATES = 256`), so a message built entirely of
  base64-shaped tokens can no longer turn into unbounded decode work.
- **External-content risk can be charged to a session, opt-in.**
  `pre_process_external`/`pre_process_external_batch` accept `session_id`
  (plus `principal`/`actor_id`); when given, the risk feeds the session's
  cumulative accumulator the same way `pre_process`/`pre_process_media` do.
  Off by default, preserving prior behaviour, because a poisoned page the
  user never chose is not evidence about the user while a user steering
  retrieval at a planted document is — only the caller knows which applies.
  A batch charges its worst chunk, not the sum, so a wide retrieval does
  not flag a session for being wide.
- **`ruff` and `mypy` configured as bug-finding gates**, not formatters:
  pyflakes/bugbear/bandit/comprehension families only, deliberately
  excluding the stylistic rule families that would rewrite the tree without
  catching anything executable. Both run clean with zero CLI flags. Two
  real `mypy` findings surfaced and were fixed along the way: a
  `None`-attribute risk in `IngestGuard.evaluate` masked by dataclass
  defaults, and a `zip()` without `strict=True` in `MediaScanner` where
  `gather()` already guarantees a 1:1 correspondence.
- **CI gained a dedicated `lint` job**, separate from `test`: no Docker, no
  database containers, so it reports a broken import in under a minute
  instead of waiting on the backend matrix.
- **`SECURITY.md`** — private disclosure channel, response-time
  expectations, and an explicit in-scope/out-of-scope list (the capture-
  group redaction bug is cited as the canonical in-scope example; jailbreak
  phrasings and threshold tuning are explicitly out of scope).
- **`Makefile`** gained `make lint` and `make format` targets matching CI.

### Added — key rotation

Capability tokens are signed once and verified later, possibly by another
process, and remain valid for their TTL — with a single key there is no way
to change it without a window in which every token in flight is rejected.

- **`SigningKeyring`**: holds several keys, signs with exactly one (`.active`),
  verifies against any it holds. Rotation is `with_key()` → `with_active()`
  → `without_key()`, three deploys and no downtime; the order is
  load-bearing (promoting or retiring out of order raises `UnknownKeyId`
  naming the key, not a generic signature error).
- Every token now carries `kid` inside its **signed** payload
  (`CapabilityToken.key_id`); verification looks the id up directly — never
  a try-every-key fallback, which would turn each verification into a
  keyring-wide search and let a retired key behave like a current one.
- `ScopeGuard(secret_key=...)` still works, as shorthand for
  `SigningKeyring.single(key, kid="default")`.
- Audit `tool_call` events now record `token_key_id`, which is how a
  deployment knows when retiring an old key is actually safe (no spent
  token has named it for longer than the longest TTL issued).
- Keys under 32 bytes are refused (HMAC-SHA256 floor), key ids are
  restricted to `[A-Za-z0-9._:-]` (≤64 chars — they end up in JSON
  payloads, error messages, and log lines), and `SigningKeyring` is
  picklable so it survives the process-pool workers `pre_process_media`
  already uses.

**⚠ Breaking:** `kid` is now a required field in a token's signed payload.
Tokens issued before this release do not verify after it. Irrelevant with
zero deployed users; called out for anyone who has since minted tokens
against a pre-release build.

### Added — backend failure policy (fail-open / fail-closed)

Every cross-process guarantee here is a round trip to a shared backend, and
until now an unreachable backend simply propagated a driver exception,
which made the fail-open/fail-closed decision by accident and made it the
same way for every operation.

- **`resilience.py`**: `FailurePolicy`, one decision per operation category
  (`token_replay`, `provenance`, `rate_limit`, `session_risk`, `audit`, and
  — added later in the same session — `detector`), each independently
  `"open"` or `"closed"`. Defaults are asymmetric on purpose: closed where
  refusing is bounded and letting through is not (`token_replay`,
  `provenance`), open where refusing would turn a dependency outage into a
  product outage (`rate_limit`, `session_risk`, `audit`, `detector`).
- **`ResilientBackend`** wraps every backend round trip with a timeout
  (`timeout_seconds`, default 2s — a hung backend never produces a failure
  to have a policy about) and a per-operation circuit breaker
  (`failure_threshold` consecutive failures trips it, `recovery_seconds`
  before one probe call is let through) so a dead backend does not keep
  paying its timeout on every request.
- **Fail-open is never silent.** Every degraded decision is logged, emitted
  as a `backend_degraded` audit event, and surfaced on the result the
  caller is holding (`PreProcessResult.degraded` /
  `PostProcessResult.degraded`, a tuple of `Degradation`). A caller who
  ignores this is running unguarded without knowing it.
- Wired into `ScopeGuard` (token replay), `SessionRateLimiter` (rate limit
  + session risk), `IngestGuard` (provenance), and the audit write path
  itself (a failing audit logger no longer refuses the request it was
  describing, unless `audit="closed"`).
- A guard supplied by the caller keeps its own `FailurePolicy` — that
  choice is the caller's — but the pipeline **adopts its reporting**, so a
  degraded check on a caller-supplied `SessionRateLimiter` still reaches
  `result.degraded` and not only the log.
- `BackendUnavailable` is the exception raised under a closed policy;
  carries `.operation`, documented as a 503 (not evaluated) rather than a
  403 (evaluated and denied).

### Added — streaming output guard

`OutputGuard.scan` needed the finished response; almost every deployed
chat surface streams instead.

- **`services/streaming_guard.py`**: `StreamingOutputGuard`, fed chunk by
  chunk via `.feed()`, finalized via `.finish()`. Scans over a sliding
  window (unemitted buffer + a tail of already-emitted text) so a secret
  split across a chunk boundary is still found, holds back the most recent
  `holdback_chars` (256 default) so a matched pattern is always seen whole
  *before* any of it is emitted, and defers the system-prompt overlap
  ratio until `min_chars_for_overlap` has arrived so a three-token prefix
  cannot trip it.
- **`leaked_before_holdback`**: the one limit that cannot be engineered
  away — a match longer than the hold-back has already had its prefix
  emitted by the time it is recognizable. Still detected (the detection
  tail is sized independently of the hold-back, `≥512` chars by default —
  tying the two together was an actual bug caught by this session's own
  tests: lowering the hold-back for latency silently stopped detecting
  long credentials instead of detecting-and-reporting a partial leak) and
  reported as a distinct incident from a clean block, extended to PII
  redaction crossing the boundary as well as secrets.
- **`SecurityPipeline.guard_stream()` / `GuardedStream`**: async-iterable
  wrapper so the verdict (`blocked`, `reason`, `replacement_text`) survives
  the loop for a caller who has already forwarded chunks. The refusal is
  never yielded as a final chunk — appending it would leave the offending
  text above it on screen; replacing the message is the caller's job.
  Shadow mode disables the hold-back entirely (chunks forward exactly as
  produced) so observing a stream cannot make it feel slower than the
  stream being measured.
- `output_scan` audit events gain `streamed`, `leaked_before_holdback`, and
  `emitted_chars`.

### Added — semantic detector seam

Every existing check decides by shape (a pattern matched, a codepoint was
invisible); paraphrased attacks are documented as bypassing all of it, and
closing that gap needs a model this library deliberately does not ship —
the same position `MediaScanner` already takes on OCR.

- **`services/detectors.py`**: `SemanticDetector` protocol (sync or async,
  returns a float in 0..1 or a `DetectorResult`), `CallableDetector`
  adapter for a plain function, `DetectorEnsemble` to run several
  concurrently — with each other and, at the pipeline level, with the
  lexical scan, since a network-backed judge would otherwise add its full
  latency to every turn.
- **Advisory by default.** `Registration(detector, mode=ADVISORY)` runs,
  scores, and is written to the audit record without changing any
  decision — a classifier's calibration is a property of the deployment's
  traffic, not the classifier, and the failure mode of trusting it too
  early is blocking real customers. `mode=ENFORCING` is opt-in per
  detector, the same shape as the pipeline's existing shadow mode.
- **Scores combine by `max`, not by sum** (`combine_max`, overridable via
  `combine=`): summing lets two weak, correlated detectors reach a
  threshold neither deserved on its own, and the drift compounds with
  every detector added.
- **A failed detector contributes nothing, not zero.** Excluded from the
  combination and recorded in `EnsembleResult.errors`; a model server going
  down cannot quietly lower every risk score in the system. Governed by the
  new `FailurePolicy.detector` category (default open).
- Wired into `pre_process` (`PreProcessResult.detectors`,
  `.combined_risk_score`, kept separate from `sanitized.risk_score` so the
  audit record can still say which signal fired) and
  `pre_process_external`/`_batch`.

### Added — metrics sink with Prometheus adapter

Shadow mode, advisory detectors, and every documented threshold in this
library produce numbers meant to be looked at before a decision is taken;
all of it previously only reached the audit log, which answers "what
happened to this request" and not "what is this week's risk-score
distribution."

- **`metrics.py`**: `MetricsSink` protocol (`increment`/`observe`,
  synchronous by design — it sits on the hot path of every request, and an
  awaitable sink would invite implementations that do network I/O there),
  `NullMetricsSink` (default, does nothing), `InMemoryMetricsSink` (tests,
  or metrics without a Prometheus server), `PrometheusMetricsSink` (needs
  the new `[metrics]` extra: `prometheus-client`).
- **A declared catalogue** (`METRICS`) of every metric this library emits —
  `requests_total`, `blocks_total`, `would_block_total`, `risk_score{kind}`
  (lexical vs. combined, so a threshold is never tuned against the wrong
  one), `detector_score{detector,mode}`, `detector_errors_total`,
  `degradations_total`, `rate_limited_total`, `scan_duration_seconds`,
  `stream_leaks_total` — each declared up front so a scrape before the
  first request returns zeros, not nothing (the difference between "no
  attacks" and "no data"). Risk histograms use 0..1-scale buckets rather
  than the client library's seconds-scale defaults.
- **`SafeMetricsSink`** wraps any sink: no failure policy exists for
  metrics (unlike every other backend in this library) because refusing a
  user's request over a broken counter is never the right call — a sink
  that raises is swallowed and logged once, not per request.
- **Identifying labels are refused, not discouraged.** `FORBIDDEN_LABELS`
  (`session_id`, `principal`, `email`, `token`, …) are dropped at the sink
  with a rate-limited warning; the measurement itself is kept, only the
  label is stripped. This is a mechanism, not documentation, because a
  label like `session_id` both makes a Prometheus series' cardinality
  unbounded and copies an identifier out of the access-controlled audit
  log into a metrics backend that usually is not.
- Wired into every entry point: `pre_process` (including the rate-limit
  exception path, which previously would have made a refused request
  invisible to `requests_total`), `post_process`, `guard_stream`,
  `pre_process_external`, and `authorized_tool_call` (labelled by exception
  *type*, never by message — the type is low-cardinality, the message may
  quote the input and stays in the audit log where identifiers already
  live).

### Added — follow-ups from the post-session review

- **System-prompt canary** (`Canary`, `SecurityPipeline(canary=True)`,
  `pipeline.planted_system_prompt`). An unguessable, letters-only marker
  planted in the system prompt and treated as a secret category, so its
  appearance in output blocks and redacts through the same path as a
  credential, buffered or streamed. Letters only so a leak does not also
  trip the phone-number detector.
- **`DetectorEvaluator`** in `evaluation.py`: scores a corpus through an
  ensemble once, sweeps every signal separately (each detector, lexical,
  combined), and `promotion_report()` answers whether a detector buys
  recall over the lexical scan at a stated false-positive budget. The
  shared confusion-matrix arithmetic was pulled out into `sweep_scores`,
  `recommend_from`, `format_sweep`; `Evaluator` delegates to them.
- **Per-instance circuit breakers.** `ResilientBackend.run()` gained an
  `instance` key; detectors use their name. Found by an evaluator smoke
  test: with one breaker per category, a detector that always failed
  opened the circuit for every healthy detector beside it.
- **Detector result cache** (`DetectorEnsemble(cache_size=, cache_ttl_seconds=)`),
  off by default, LRU keyed by a hash of text plus registration config,
  errors never cached.
- **`AUDIT_SCHEMA_VERSION`** (now `2`) stamped on every audit event.
  Version 1 is the 0.2.0 event shape; 2 adds `combined_risk_score`,
  `detectors`, `degraded`, `token_key_id`, `streamed`,
  `leaked_before_holdback`, `emitted_chars`, `oversized`.
- **`PipelineConfig`** (`config.py`): the pipeline's settings as grouped,
  validated, JSON/YAML-round-trippable dataclasses, separated from the
  per-process objects; `SecurityPipeline.from_config(config, **objects)`
  refuses a setting passed beside the config; `from_dict` refuses unknown
  keys; `pipeline.config_summary` returns the running posture as data.
- **Property-based tests** (`tests/test_properties.py`, Hypothesis, new
  dev dependency): parsers of untrusted input never raise anything but
  their documented error; streaming equals buffered for any text and any
  chunking.

### Added — loggers and integrations

- **`FileAuditLogger`**: JSON lines, size rotation with backups, `{pid}`
  path template (rotation is per process by design), optional `fsync`.
- **`PythonLoggingAuditLogger`**: audit events through `logging`, with
  event type and fields as record attributes — the bridge to
  OpenTelemetry logs via the OTel SDK's logging handler. Verified against
  the real SDK's in-memory exporter.
- **LangChain integration** (`contrib.langchain`, extra `langchain`):
  `GuardedChatModel` (a `BaseChatModel`), `guard_retriever`,
  `guard_tool`; identity from `configurable`; tested against
  langchain-core's fake chat model.
- **Per-extractor timeout** in `MediaScanner`
  (`extractor_timeout_seconds`, 30 s): a hanging extractor is an error on
  the result, not a hung request.
- **Ingest shadow mode**: `IngestVerdict.would_decide`; shadow records
  accept, audits and counts what enforcement would have done; batch path
  included.
- `AUDIT_SCHEMA_VERSION` → 5: `ingest` gains `would_decide`.
- Five new mutations in `tools/mutate.py` for the above.

### Added — mutation check of the security decisions

- `tools/mutate.py` / `make mutate`: 25 targeted mutations (expiry,
  scope, replay, signature, audience, revocation, attenuation, budgets,
  size caps, hold-back, fail-closed, detectors, tool results, canary,
  cross-tenant, exfil, provenance, sliding window, identifier guards,
  audit schema). All killed. One survived on the first run — the
  forbidden-label guard for custom (uncatalogued) metrics — and now has
  a test.

### Fixed — from a review pass over the files this session never touched

- **A malformed URL in model output crashed `post_process`.** `urlsplit`
  raises on an unclosed IPv6 bracket; the exfil guard now reports
  `malformed_url` (a hard finding: an unparseable URL is not one to
  forward) instead of propagating a `ValueError`.
- **`ExfilPolicy.host_allowed` was case-sensitive** when the policy was
  built directly rather than through `ExfilGuard(allowed_hosts=...)`.
- **No cap on media payload size.** `MediaScanner(max_payload_bytes=)`
  (32 MB default) refuses oversized payloads before any extractor runs,
  `MediaScanResult.oversized`, audited. Same principle as the text caps.
- **Duplicate pattern names in one category were silently dropped** by
  `config_loader`; refused at load.

### Fixed — from a review pass over block C

- **Redis revocation lost precision.** The first Lua version rendered the
  instant with `tostring()` — 14 significant digits, ~1e-4 s at current
  timestamps — so a token issued microseconds before the revocation
  landed past the rounded instant and was accepted. The script now
  stores the string it received and compares numerically; a test on
  every backend asserts the instant survives the round trip exactly.
- **Redis revocation raced.** GET-then-SET let an earlier instant land
  last; now one script, so "never moves backwards" holds under
  concurrency (tested with 40 shuffled concurrent revocations on every
  backend).
- **Redis review-queue index self-heals**: a ghost entry (document
  re-recorded under another decision, or deleted) is removed when found
  rather than filtered forever.

### Added — after revocation, attenuation, etc.

- **Redis Cluster verified.** A 3-master cluster was stood up and every
  test ran with zero skips (667). Two new `redis_cluster` tests pin the
  block C paths that use two keys per operation (review-queue index,
  revocation) as CROSSSLOT-safe.
- **`InMemoryNonceStore` evicts.** Same debt the session store had:
  spent nonces and revocations now carry the token's expiry and are
  swept; `tracked_entries`, `sweep_now()`.
- **Chunk coalescing in `guard_stream`** (`min_chunk_chars`, default
  48; off in shadow mode): bounded CPU per stream, and a long credential
  that would have leaked its prefix at token-sized chunks now blocks with
  nothing emitted.
- `PipelineConfig.key_reload_seconds`; the example's `/health` uses
  `pipeline.health()`; a Hypothesis property that attenuation can only
  shrink.

### Added — revocation, attenuation, confusables handling, tiered limits, reloadable keys, and health endpoint

Every store change below is implemented on the in-memory, Redis,
PostgreSQL and MySQL stores and tested against all three real backends.

- **Subject revocation** (`revoke_subject`, `NonceStore.revoke_subject`/
  `revoked_at`): tokens issued at or before the instant are refused, before
  the nonce is spent; fail-closed on the write; new `sentinel_revocations`
  table on SQL, `revoked:<subject>` key on Redis. Audited as
  `subject_revoked`.
- **Attenuation** (`attenuate`): derive a narrower token — subset of
  scopes, no later expiry, at most as many uses, constraints only added,
  subject and audience inherited — with `parent` and `depth` (capped at
  `MAX_DELEGATION_DEPTH`) in the signed payload.
- **Confusable folding** inside mixed-script words before pattern
  matching, reported as `mixed_script_homoglyphs` and weighted by
  `RiskWeights.homoglyphs`; `SanitizationResult.homoglyph_hits`.
- **Per-tier budgets** (`limits_for=`), threaded through request and
  tool-call budgets and risk thresholds.
- **Reloadable keyring** (`keyring_provider=` / `scope_keyring_provider=`,
  `reload_keys()`): rotation without a restart; a failing provider keeps
  the last good keyring and is logged once.
- **`health()`**: store probes under a timeout, open breakers across every
  guard (a caller-supplied guard's breakers were previously invisible —
  found and fixed while testing), and the posture.
- **Review queue** (`review_queue`, `approve_document`, `reject_document`;
  `ProvenanceStore.list_by_decision`/`set_decision`): a decision written
  over the provenance record, seen by the next retrieval. Redis keeps a
  per-decision sorted-set index; SQL gains an index on
  `(decision, recorded_at)`. Audited as `ingest_review`.
- **Cross-tenant identifiers** (`foreign_identifiers=`, `principal=` on
  `post_process` and `guard_stream`): matched as the secret category
  `cross_tenant_identifier`, buffered or streamed.
- `AUDIT_SCHEMA_VERSION` → 4: events `subject_revoked`, `ingest_review`.

### Added — observability and robustness

- **Example service** `examples/fastapi_chat/`: YAML config via
  `PipelineConfig`, the planted system prompt sent to a (stub) model,
  SSE streaming honouring the replace-on-block contract with a dedicated
  event, a tool behind `authorized_tool_call` with its result wrapped as
  data, `/metrics`, `/health`. Its tests run in CI (`make test-examples`).
- **Supply chain**: every action pinned to a commit SHA resolved from
  source (tag kept as a comment), Dependabot for actions and pip, PyPI
  trusted publishing with `id-token: write` and no stored token, a tag/
  version consistency check, a CycloneDX SBOM attached to each release,
  `pip-audit` in CI and as `make audit`.
- **Tracing** (`tracer=`, extra `tracing`): a span per guard under the
  application's tracer, verdicts as attributes, identifiers refused.
- **Performance gate** `tests/test_performance.py`: linearity of the
  sanitizer, output guard and streaming guard; bounded cost on an
  encoded-token flood. Marker `perf`.
- **Overlap over distinctive tokens**: `system_prompt_overlap` now
  ignores function words (multilingual list) and short fragments, so an
  ordinary reply no longer overlaps a prosaic prompt; streamed and
  buffered scores share the token set. Threshold semantics unchanged;
  scores for prosaic prompts will be lower than before.

### Fixed — gaps found reviewing every input surface after the feature work

- **Detectors did not run on media.** `pre_process_media` ran only the
  lexical scan over extracted text; a paraphrased instruction in a PDF
  went past the detector meant to catch it. Now scored like a message,
  with `MediaScanResult.combined_risk_score`/`.detectors`, audited, and
  the merged score charged to the session. The scanner also now uses the
  pipeline's `input_risk_threshold` instead of its own default.
- **Tokens had no audience.** Two services sharing a signing key accepted
  each other's tokens. `ScopeGuard(audience=...)` puts a signed `aud` in
  every token and verifies it before the subject; a guard without an
  audience is unchanged. `SecurityPipeline(scope_audience=)`,
  `PipelineConfig.audience`, `CapabilityToken.audience`.
- **Tool results returned to the model unscanned.** `authorized_tool_call`
  now scans every string in the return value as external content
  (`source_id="tool:<action>"`, detectors included, session charged) and
  raises `ToolResultBlocked` — carrying the scan and the raw output — when
  it trips the threshold. The call is still audited as allowed; the result
  is a separate `tool_result` event. Shadow mode passes it through with
  `would_block`. `scan_tool_results=False` disables it.
- **`InMemorySessionStore` never evicted and ignored `ttl_seconds`.** A
  long-running single process grew with every session id ever seen, and a
  flag set once was set forever where every shared store lets it expire.
  Entries now carry an expiry, expired entries read as absent, an
  opportunistic sweep (`sweep_interval_seconds`, `sweep_now()`) reclaims
  them, and `tracked_sessions` reports the footprint.
- `AUDIT_SCHEMA_VERSION` → 3: new `tool_result` event; `media_scan` gains
  `combined_risk_score` and `detectors`.

### Changed — session budget semantics

- **Sliding-window request and tool-call budgets** on every store (in-memory,
  Redis, PostgreSQL, MySQL). `increment_*` keeps its signature and meaning
  ("events in the current window including this one"), but the window
  is now the trailing `window_seconds` rather than a counter that resets
  at a boundary. Closes the burst-at-the-boundary case where a caller who
  knows the window spends the budget twice in a few seconds. Redis: a
  sorted set per key under one Lua script. SQL: a `sentinel_events` row
  per event plus a row lock on the existing `sentinel_counters` anchor,
  so the count stays exact across processes; `sentinel_counters.count`
  was dropped. **Existing SQL schemas need the new table**, which
  `CREATE TABLE IF NOT EXISTS` on startup handles.
- **`SessionStore.add_risk` returns `RiskUpdate(cumulative, flagged)`**
  instead of a float. `SessionRateLimiter.record_turn_risk_and_check()`
  uses it; `pre_process` no longer calls `is_session_flagged` after
  recording risk — one round trip fewer per turn with a session, two with
  an actor. `record_turn_risk()` still returns the float.

### Changed

- `README.md` rewritten alongside every feature above, then **split**: it
  had grown past 1,200 lines. The README is now ~150 lines — what the
  library is, install, quick start, threat coverage, a documentation index,
  and the three things people get wrong — and the rest lives in `docs/`
  as seven pages (architecture, installation, deployment, identity and
  tokens, guards, detection and tuning, testing). Every cross-reference is
  a link, and a check in the split script verified every link and anchor
  resolves.
- Package metadata: `dev` extra gained `mypy`, `ruff`, `prometheus-client`;
  a new `metrics` extra was added; `all` now includes it.

### Security

- The redaction and `ScopeGuard` fixes under **Fixed** above are the
  security-relevant entries in this release. Anyone who deployed 0.2.0
  with custom secret patterns containing capture groups should treat
  matched secrets as having been logged/forwarded unredacted, and rotate
  them.

[0.5.0]: https://github.com/matteocacciola/llm-security-pipeline/releases/tag/v0.5.0
[0.4.1]: https://github.com/matteocacciola/llm-security-pipeline/releases/tag/v0.4.1
[0.4.0]: https://github.com/matteocacciola/llm-security-pipeline/releases/tag/v0.4.0
[0.3.1]: https://github.com/matteocacciola/llm-security-pipeline/releases/tag/v0.3.1
[0.3.0]: https://github.com/matteocacciola/llm-security-pipeline/releases/tag/v0.3.0
