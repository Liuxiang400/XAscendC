"""Source archive and content-addressed storage for candidates."""
from __future__ import annotations

from control_plane.persistence.artifacts import ContentAddressedStore

SourceStore = ContentAddressedStore

__all__ = [
    "ContentAddressedStore",
    "SourceStore",
]
