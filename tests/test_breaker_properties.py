"""
Stateful property test for the circuit breaker.

The hand-written tests in test_failure_policy.py walk one path each. The
defects this breaker has had lived between paths: a success nobody
recorded, a recovery that let every waiting request through, a health read
that changed the state it was reading. So here Hypothesis interleaves
requests that start, answer, fail and get cancelled in any order, with time
passing and health being polled, and compares what reached the backend
against the documented contract (docs/deployment.md, "When the backend is down"):

* only `failure_threshold` CONSECUTIVE failures open the breaker;
* while open, the backend is called at most once every `recovery_seconds`;
* one successful probe closes it, with nothing carried over;
* a cancelled request is not evidence of anything.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from llm_security_pipeline import FailurePolicy, ResilientBackend
from llm_security_pipeline.resilience import DEGRADED, RATE_LIMIT

THRESHOLD = 2
RECOVERY = 10


class _Clock:
    now = 0

    def monotonic(self) -> float:
        return self.now


class _Request:
    def __init__(self, task: asyncio.Task, answer: asyncio.Future, probe: bool):
        self.task, self.answer, self.probe = task, answer, probe


class BreakerMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.loop = asyncio.new_event_loop()
        self.clock = _Clock()
        self.patch = patch("llm_security_pipeline.resilience.time", self.clock)
        self.patch.start()
        # No timeout: a request ends when a rule ends it, never on real time.
        self.resilient = ResilientBackend(FailurePolicy(
            rate_limit="open", timeout_seconds=None,
            failure_threshold=THRESHOLD, recovery_seconds=RECOVERY,
        ))
        self.in_flight: list[_Request] = []
        # The contract, written independently of the implementation.
        self.consecutive_failures = 0
        self.next_probe_at: int | None = None   # None: closed

    def teardown(self):
        try:
            for request in self.in_flight:
                request.task.cancel()
            self._settle()
        finally:
            self.patch.stop()
            self.loop.close()

    def _settle(self):
        async def turns():
            for _ in range(5):
                await asyncio.sleep(0)
        self.loop.run_until_complete(turns())

    @precondition(lambda self: len(self.in_flight) < 6)
    @rule()
    def request_starts(self):
        answer = self.loop.create_future()
        reached = []

        async def backend():
            reached.append(True)
            return await answer

        task = self.loop.create_task(self.resilient.run(RATE_LIMIT, backend))
        self._settle()

        is_open = self.next_probe_at is not None
        allowed = not is_open or self.clock.now >= self.next_probe_at
        assert bool(reached) == allowed
        if not allowed:
            assert task.result() is DEGRADED
            return
        if is_open:
            self.next_probe_at = self.clock.now + RECOVERY
        self.in_flight.append(_Request(task, answer, probe=is_open))

    @precondition(lambda self: self.in_flight)
    @rule(data=st.data())
    def backend_answers(self, data):
        request = self._pick(data)
        request.answer.set_result("ok")
        self._settle()
        assert request.task.result() == "ok"
        if request.probe:
            self.next_probe_at = None
        if self.next_probe_at is None:
            self.consecutive_failures = 0

    @precondition(lambda self: self.in_flight)
    @rule(data=st.data())
    def backend_fails(self, data):
        self._fail(self._pick(data))

    def _fail(self, request):
        request.answer.set_exception(OSError("down"))
        self._settle()
        assert request.task.result() is DEGRADED
        if self.next_probe_at is None:
            # A probe that outlived its slot, with the breaker since closed
            # by another one, is an ordinary failure like any other.
            self.consecutive_failures += 1
            if self.consecutive_failures == THRESHOLD:
                self.next_probe_at = self.clock.now + RECOVERY
        elif request.probe:
            self.next_probe_at = self.clock.now + RECOVERY

    @precondition(lambda self: self.in_flight)
    @rule(data=st.data())
    def client_goes_away(self, data):
        request = self._pick(data)
        request.task.cancel()
        self._settle()
        assert request.task.cancelled()
        if request.probe and self.next_probe_at is not None:
            self.next_probe_at = self.clock.now

    @precondition(lambda self: not self.in_flight and self.next_probe_at is None)
    @rule()
    def backend_goes_down(self):
        """Straight to the open state, where most of the behaviour is."""
        while self.next_probe_at is None:
            self.request_starts()
            self._fail(self.in_flight.pop())

    @rule(seconds=st.sampled_from([1, 4, 8, RECOVERY]))
    def time_passes(self, seconds):
        self.clock.now += seconds

    @invariant()
    def health_reports_what_a_request_would_meet(self):
        refusing = self.next_probe_at is not None and self.clock.now < self.next_probe_at
        assert self.resilient.breaker_states() == ({"rate_limit": "open"} if refusing else {})

    def _pick(self, data) -> _Request:
        return self.in_flight.pop(data.draw(st.integers(0, len(self.in_flight) - 1)))


BreakerMachine.TestCase.settings = settings(max_examples=150, stateful_step_count=40, deadline=None)
TestBreaker = BreakerMachine.TestCase
