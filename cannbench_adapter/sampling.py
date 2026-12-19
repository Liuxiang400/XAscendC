"""Pure, bounded sampling plans for advisory diagnostics; never formal scoring."""
from __future__ import annotations

import math

SAMPLING_VERSION = 1
PROFILE_TIMEOUT = 1800
PROFILE_WARMUP = 1
PROFILE_ACTIVE = 3


def positive_seconds(elapsed_us):
    if isinstance(elapsed_us, bool):
        return None
    try:
        seconds = float(elapsed_us) / 1e6
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def plan_sampling(estimates_us, *, timeout, warmup, active, passes=1, validation_calls=0,
                  reserve_seconds=30, estimate_identity=None):
    """Treat requested counts as ceilings; retain every requested case/pass.

    Historical parent timings are planning estimates, not child measurements.
    Unknown timings do not become zero-cost or a false feasibility guarantee.
    The process deadline remains authoritative if actual work differs.
    """
    estimates = [positive_seconds(value) for value in estimates_us]
    known = all(value is not None for value in estimates) and bool(estimates)
    warm, samples = warmup, active
    available = max(0, timeout - reserve_seconds)

    def cost():
        return sum(estimates) * (passes * (warm + samples) + validation_calls) * 1.5 if known else None

    while known and cost() > available and (samples > 1 or warm > 0):
        if samples > 1:
            samples -= 1
        else:
            warm -= 1
    estimate = cost()
    return {"version": SAMPLING_VERSION, "requested": {"warmup": warmup, "active": active},
            "warmup": warm, "active": samples, "passes": passes,
            "timeout_seconds": timeout, "reserve_seconds": reserve_seconds,
            "validation_calls_estimate": validation_calls,
            "estimated_execution_seconds": estimate, "estimate_identity": estimate_identity,
            "estimate_complete": known, "fits_estimate": estimate <= available if known else None,
            "adapted": (warm, samples) != (warmup, active),
            "sample_quality": "single_sample" if samples == 1 else "repeated_samples",
            "note": "Advisory plan with 1.5x time margin; actual deadline and output checks remain enforced."}
