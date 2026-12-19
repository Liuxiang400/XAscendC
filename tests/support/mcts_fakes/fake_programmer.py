"""Deterministic fake Programmer for closed-loop testing without an LLM."""

from __future__ import annotations

import random

from control_plane.contracts.candidate import CandidateOutput, CandidateRequest


class FakeProgrammer:
    """Produces pseudo-sources deterministically from a seeded RNG.

    ``fail_every`` forces an explicit generation failure on every Nth call;
    ``duplicate_every`` re-emits the previous source on every Nth call so the
    controller's source-hash deduplication can be exercised.
    """

    def __init__(
        self,
        seed: int = 17,
        fail_every: int = 0,
        duplicate_every: int = 0,
    ) -> None:
        self._rng = random.Random(seed)
        self._fail_every = fail_every
        self._duplicate_every = duplicate_every
        self._calls = 0
        self._last_source: bytes = b""
        self.requests: list = []

    def generate(self, request: CandidateRequest) -> CandidateOutput:
        self._calls += 1
        self.requests.append(request)
        if self._fail_every and self._calls % self._fail_every == 0:
            return CandidateOutput(error="simulated generation failure")
        if (
            self._duplicate_every
            and self._calls % self._duplicate_every == 0
            and self._last_source
        ):
            return CandidateOutput(
                source=self._last_source,
                strategy_summary="duplicate-of-previous",
            )
        token = self._rng.getrandbits(64)
        source = (
            f"{request.parent_source_ref or 'ROOT'}"
            f"|{request.generation_mode}|{request.attempt_index}|{token:016x}"
        ).encode("utf-8")
        self._last_source = source
        return CandidateOutput(
            source=source,
            strategy_summary=f"fake-{request.generation_mode}",
        )

    def get_state(self) -> dict:
        version, internal, gauss = self._rng.getstate()
        return {
            "calls": self._calls,
            "last_source": self._last_source.hex(),
            "rng": [version, list(internal), gauss],
        }

    def restore_state(self, state: dict) -> None:
        self._calls = state["calls"]
        self._last_source = bytes.fromhex(state["last_source"])
        version, internal, gauss = state["rng"]
        self._rng.setstate((version, tuple(internal), gauss))
