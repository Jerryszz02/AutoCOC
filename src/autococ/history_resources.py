"""Ephemeral resources for one synchronous, read-only replay of campaign history."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable


@dataclass
class HistoryResources:
    decode: Callable
    providers: dict = field(default_factory=dict)


current_history: ContextVar[HistoryResources | None] = ContextVar("campaign_history", default=None)


@contextmanager
def history_resources():
    """Reuse local engines and image features. Never cache a receipt or a decision."""
    from .images import _decode_frame
    from .terrain import camera_feature_scope

    resources = HistoryResources(lru_cache(maxsize=16)(_decode_frame))
    token = current_history.set(resources)
    try:
        with camera_feature_scope():
            yield
    finally:
        current_history.reset(token)
        resources.providers.clear()
        resources.decode.cache_clear()
