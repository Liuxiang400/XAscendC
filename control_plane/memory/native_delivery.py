"""Retired ReMe native delivery queue (Codex plugin transcript flush)."""


def schedule_native_delivery(*_args, **_kwargs) -> dict:
    raise ValueError("native ReMe delivery was retired; Skillbook uses controller publish only")
