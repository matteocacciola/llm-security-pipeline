"""
Mutation check for the security decisions.

A test suite that is green proves nothing about what it would catch. This
breaks one security decision at a time — the expiry check, the scope
check, the hold-back, the fail-closed policy — runs the unit suite, and
reports whether any test noticed. A mutant that SURVIVES is a decision no
test protects, which for this library is a finding in its own right.

Not a CI gate: it runs the suite once per mutation (a couple of minutes),
and a green run is a floor, not a ceiling. Run it when you touch a guard:

    uv run python tools/mutate.py
    uv run python tools/mutate.py --only revocation   # substring filter

Each mutation names an exact source line, so a refactor that moves the
line shows up as ANCHOR-MISSING rather than as a silently skipped check;
update the anchor, do not delete the entry.
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = "src/llm_security_pipeline"

# (file, original line(s), mutated line(s), what the mutation breaks)
MUTATIONS: list[tuple[str, str, str, str]] = [
    (f"{SRC}/services/output_guard.py",
     "    merged = _resolve_overlaps(spans)\n", "    merged = []\n",
     "redaction does nothing"),
    (f"{SRC}/services/output_guard.py",
     "            spans.append(_Span(start, start + len(canary.token), CANARY_CATEGORY, priority=0))",
     "            pass", "canary never matched"),
    (f"{SRC}/services/output_guard.py",
     "                spans.append(_Span(start, start + len(literal), CROSS_TENANT_CATEGORY, priority=0))",
     "                pass", "cross-tenant literal never matched"),
    (f"{SRC}/services/output_guard.py",
     "            end = max(end, span.end)\n", "", "overlap chain cut short"),
    (f"{SRC}/resilience.py",
     '"reason": self.error_type or self.reason,', '"reason": self.reason,',
     "backend error text in the audit log"),
    (f"{SRC}/pipeline.py",
     "    return type(exc).__name__\n\n\nclass ToolResultBlocked", "    return str(exc)\n\n\nclass ToolResultBlocked",
     "tool error text in the audit log"),
    (f"{SRC}/resilience.py",
     "operation, event.error_type or reason, decision,", "operation, reason, decision,",
     "backend error text in the application log"),
    (f"{SRC}/pipeline.py",
     "        task.cancel()\n        await asyncio.gather(task, return_exceptions=True)", "        pass",
     "detector outlives a refused request"),
    (f"{SRC}/pipeline.py",
     "self._score_chunks([content for content, _ in chunks])", 'self._score_chunks([""] * len(chunks))',
     "batch chunks not scored by detectors"),
    (f"{SRC}/pipeline.py",
     "            async with slots:\n                return await self._score(text)", "            return await self._score(text)",
     "unbounded batch scoring"),
    (f"{SRC}/services/detectors.py",
     "        async with registration._slots:", "        if True:", "detector concurrency limit ignored"),
    (f"{SRC}/contrib/langchain.py",
     "if scan.blocked and enforcing:", "if scan.blocked:", "retriever drops documents in shadow mode"),
    (f"{SRC}/tracing.py",
     "            if isinstance(exc, Exception):", "            if False:", "error text in traces"),
    (f"{SRC}/services/output_guard.py",
     "% 97 == 1:", "% 97 >= 0:", "IBAN check digits ignored"),
    (f"{SRC}/services/output_guard.py",
     '            rest = rest[:start] + "\\0" * (end - start) + rest[end:]\n', "",
     "phone search runs over IBANs"),
    (f"{SRC}/services/output_guard.py",
     '            return "\\0" * len(match[0])\n', '            return match[0]\n', "dates taken for phone numbers"),
    (f"{SRC}/services/streaming_guard.py",
     "        for start, end in sorted(findings, reverse=True):",
     "        for start, end in findings:", "stream boundary left inside an overlapping finding"),
    (f"{SRC}/services/streaming_guard.py",
     "            if opened is not None:", "            if False:", "unclosed URL not held"),
    (f"{SRC}/services/streaming_guard.py",
     "(final or f.span[1] < len(window))", "True", "half a URL judged"),
    (f"{SRC}/services/streaming_guard.py",
     "self._leaked or (straddles", "(straddles", "earlier leak erased by a later block"),
    (f"{SRC}/services/streaming_guard.py",
     "self.exfil_guard.find_urls(window), self._image_labels,",
     "self.exfil_guard.find_urls(window), set(),", "distant reference image forgotten"),
    (f"{SRC}/services/exfil_guard.py",
     "        if groups and start < groups[-1][1]:", "        if False:",
     "nested URLs removed one by one"),
    (f"{SRC}/services/scope_guard.py",
     '        if now > token.payload["expires_at"]:\n            raise ScopeError("Token expired.")',
     '        if False:\n            raise ScopeError("Token expired.")', "expiry never checked"),
    (f"{SRC}/services/scope_guard.py",
     '        if action not in token.payload["scopes"]:',
     '        if False and action not in token.payload["scopes"]:', "scope never checked"),
    (f"{SRC}/services/scope_guard.py",
     '        if uses > token.payload["max_uses"]:',
     '        if False and uses > token.payload["max_uses"]:', "replay never checked"),
    (f"{SRC}/services/scope_guard.py",
     "        if not hmac.compare_digest(expected, str(token.signature)):",
     "        if False and not hmac.compare_digest(expected, str(token.signature)):",
     "signature never checked"),
    (f"{SRC}/services/scope_guard.py",
     '                and float(token.payload.get("issued_at", 0.0)) <= revoked',
     '                and float(token.payload.get("issued_at", 0.0)) > revoked', "revocation inverted"),
    (f"{SRC}/services/scope_guard.py",
     "        if widening:\n            raise ScopeError(",
     "        if False:\n            raise ScopeError(", "attenuation can widen scope"),
    (f"{SRC}/services/scope_guard.py",
     "            if not hmac.compare_digest(str(presented), self._audience):",
     "            if False:", "audience never checked"),
    (f"{SRC}/services/rate_limiter.py",
     "        if count > limits.max_requests_per_window:\n            raise RateLimitExceeded(",
     "        if False:\n            raise RateLimitExceeded(", "request budget never enforced"),
    (f"{SRC}/services/sanitizer.py",
     "        if self.max_scan_chars is not None and len(text) > self.max_scan_chars:",
     "        if False:", "input size cap off"),
    (f"{SRC}/services/sanitizer.py",
     "    return _WORD.sub(fix, text), folded", "    return text, 0", "confusables never folded"),
    (f"{SRC}/services/sanitizer.py",
     "        if hidden_hits:\n            # Weighted", "        if False:\n            # Weighted",
     "hidden text not weighted"),
    (f"{SRC}/services/streaming_guard.py",
     "        cut = len(window) if final else max(offset, len(window) - self.holdback_chars)",
     "        cut = len(window)", "streaming hold-back off"),
    (f"{SRC}/services/streaming_guard.py",
     "        self._leaked = self._leaked or (straddles and self._emitted_len > 0)",
     "        self._leaked = False", "partial leak never reported"),
    (f"{SRC}/resilience.py",
     "        if decision == FAIL_CLOSED:\n            raise BackendUnavailable(operation, cause)",
     "        if False:\n            raise BackendUnavailable(operation, cause)", "fail-closed becomes fail-open"),
    (f"{SRC}/resilience.py",
     "        breaker.record_success(probe)\n", "", "breaker never told of a success"),
    (f"{SRC}/resilience.py",
     "        self._refusing_since = time.monotonic()\n        return True",
     "        return True", "breaker lets every request probe at once"),
    (f"{SRC}/resilience.py",
     "            if probe:\n                self._refusing_since = time.monotonic()\n            return",
     "            return", "breaker period not restarted by a failed probe"),
    (f"{SRC}/services/scope_guard.py",
     "                instance=READS,\n", "", "breaker shared by nonce reads and writes"),
    (f"{SRC}/services/detectors.py",
     "            if registration.mode == ENFORCING:\n                result.enforcing_score = max(result.enforcing_score, contribution)",
     "            if registration.mode == ENFORCING:\n                result.advisory_score = max(result.advisory_score, contribution)",
     "enforcing detectors never enforce"),
    (f"{SRC}/pipeline.py",
     '            if self.enforcement == "enforce":\n                raise ToolResultBlocked(action, scan, output)',
     "            if False:\n                raise ToolResultBlocked(action, scan, output)", "tool results never blocked"),
    (f"{SRC}/pipeline.py",
     '        stamped = {"schema_version": AUDIT_SCHEMA_VERSION, **data}',
     "        stamped = dict(data)", "schema_version missing from audit"),
    (f"{SRC}/metrics.py",
     "        return {k: str(v) for k, v in labels.items() if k not in FORBIDDEN_LABELS}",
     "        return {k: str(v) for k, v in labels.items()}", "unknown-metric path lets identifiers through"),
    (f"{SRC}/tracing.py",
     "    if key in FORBIDDEN_LABELS:", "    if False:", "span attributes let identifiers through"),
    (f"{SRC}/services/exfil_guard.py",
     '        if auto_fetch and hard_hit:\n            severity = "block"',
     '        if False:\n            severity = "block"', "exfil beacons never block"),
    (f"{SRC}/services/ingest_guard.py",
     "        if record is None:", "        if False:", "missing provenance treated as present"),
    (f"{SRC}/sessions/stores.py",
     "        while events and events[0] <= cutoff:\n            events.popleft()",
     "        pass", "sliding window never slides"),
    (f"{SRC}/services/ingest_guard.py",
     "        if shadow:\n            verdict = self.shadowed(verdict)",
     "        if False:\n            verdict = self.shadowed(verdict)", "ingest shadow mode enforces anyway"),
    (f"{SRC}/contrib/langchain.py",
     "            if scan.blocked and enforcing:\n                continue", "            if False:\n                continue",
     "langchain retriever keeps poisoned documents"),
    (f"{SRC}/contrib/langchain.py",
     "        if pre is not None and pre.blocked:\n            return ChatResult(",
     "        if False:\n            return ChatResult(", "langchain model called on a blocked input"),
    (f"{SRC}/services/media_guard.py",
     "                return await asyncio.wait_for(run_unbounded(extractor), self.extractor_timeout_seconds)",
     "                return await run_unbounded(extractor)", "extractor timeout not applied"),
    (f"{SRC}/contrib/onnx_models.py",
     "            tokenizer.truncation = None\n", "", "local model reads only the start of a text"),
    (f"{SRC}/contrib/onnx_models.py",
     '        text = _SURROGATE_RE.sub("\\ufffd", text)\n', "", "half an emoji switches a local model off"),
    (f"{SRC}/contrib/onnx_models.py",
     'self._options["encode_special_tokens"] = True', "pass", "user text read as a model's own marks"),
    (f"{SRC}/contrib/onnx_models.py",
     "            first = last - min(_WINDOW_OVERLAP_WORDS, (last - first) // 4)", "            first = last",
     "name cut in two between windows"),
    (f"{SRC}/contrib/onnx_models.py",
     "range(0, len(tokens), room - _CLASSIFIER_OVERLAP)", "range(0, 1)",
     "attack model scans only the first window"),
    (f"{SRC}/contrib/onnx_models.py",
     "        if not any(words[found[1]].start", "        if False and not any(words[found[1]].start",
     "name model that finds nothing starts anyway"),
    (f"{SRC}/contrib/onnx_models.py",
     "                if in_line <= _LIST_LINE_WORDS:", "                if False:", "names one per line run together"),
    (f"{SRC}/services/masking.py",
     "        if link < len(starts) and starts[link] < match.end():", "        if False:",
     "personal data put back inside a link"),
    (f"{SRC}/services/masking.py",
     "            while f\"<{label}_{number}>\" in taken:", "            while False:",
     "placeholder the user wrote given to a person"),
    (f"{SRC}/services/masking.py",
     "placeholders if span.priority < _FROM_MODEL else tags", "tags", "identifier in angle brackets not masked"),
    (f"{SRC}/services/masking.py",
     "*(_Span(m.start(), m.end(), category(m[0]), _REPEATED) for m in again.finditer(text)),", "",
     "known name not hidden where the model misses it"),
    (f"{SRC}/pipeline.py",
     "                    if not shadow:\n                        await self._audit(\"masking\"", "                    if False:\n                        await self._audit(\"masking\"",
     "text sent when it could not be masked"),
    (f"{SRC}/pipeline.py",
     "return json.dumps([principal, session_id])", "return json.dumps([session_id])",
     "placeholder table shared between users"),
    (f"{SRC}/services/masking.py",
     "        begin = len(self._context)\n        self._context += text\n",
     "        begin = 0\n        self._context = text\n", "link forgotten between two pieces of a stream"),
    (f"{SRC}/services/masking.py",
     "        self._held = text[cut:]\n        return self._pass(text[:cut])", "        return self._pass(text)",
     "placeholder split across a stream not put back"),
    (f"{SRC}/services/masking.py",
     "    return opening + text[cut:]", "    return text[cut:]", "long link forgotten in a stream"),
    (f"{SRC}/contrib/langchain.py",
     "        prepared, masked = await self._mask(prepared, session_id, principal)\n        return prepared, pre,",
     "        masked = None\n        return prepared, pre,", "langchain conversation sent unmasked"),
    (f"{SRC}/services/masking.py",
     "        texts = [_plain_escapes(text) for text in texts]\n", "", "name behind a JSON escape sent out"),
    (f"{SRC}/services/topics.py",
     "            if len(row) != size or not 0.0 < length < math.inf:\n", "            if False:\n",
     "topic model that answers nonsense taken for a clean text"),
    (f"{SRC}/services/topics.py",
     "1.0 if found else 0.0, label", "similarities[closest], label", "topic found but under the pipeline's threshold"),
    (f"{SRC}/services/topics.py",
     "await asyncio.to_thread(self._embed, texts)", "self._embed(texts)", "topic model holding up every request"),
    (f"{SRC}/evaluation.py",
     ">= self.min_coverage:", "> 0:", "half a name counted as found"),
    (f"{SRC}/evaluation.py",
     "                scores.errors[kind] = scores.errors.get(kind, 0) + 1\n                continue\n",
     "                reported = []\n", "recognizer failure counted as a text it read"),
    (f"{SRC}/evaluation.py",
     " and not self._let_through & {one, other}", "", "name taken for a date counted as hidden"),
    (f"{SRC}/contrib/onnx_models.py",
     "        and _SENTENCE_START_RE.search(text, max(0, start - 20), start) is not None\n", "",
     "surname He sent out as a pronoun"),
    (f"{SRC}/services/ingest_guard.py",
     "            decision = QUARANTINE if unchecked else decision\n", "",
     "document accepted though a detector never read it"),
    (f"{SRC}/pipeline.py",
     "            ensemble = await scoring\n        verdict = self", "            ensemble = None\n        verdict = self", "detectors not asked at ingest"),
]


def run(only: str | None) -> int:
    survivors = 0
    for path, original, mutated, what in MUTATIONS:
        if only and only not in what:
            continue
        target = ROOT / path
        source = target.read_text()
        if original not in source:
            print(f"ANCHOR-MISSING  {what}  ({path})")
            survivors += 1
            continue
        target.write_text(source.replace(original, mutated, 1))
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "tests/", "-q", "-x", "-p", "no:cacheprovider",
                 "-o", "addopts=", "-m", "not integration and not perf"],
                capture_output=True, text=True, cwd=ROOT, timeout=900,
            )
        finally:
            target.write_text(source)
        killed = result.returncode != 0
        survivors += 0 if killed else 1
        print(f"{'killed' if killed else 'SURVIVED':15s} {what}")
    print(f"\n{survivors} surviving mutant(s)")
    return 1 if survivors else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="run only mutations whose description contains this substring")
    sys.exit(run(parser.parse_args().only))
