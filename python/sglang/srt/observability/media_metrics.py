"""Multimodal media metrics: items, bytes, fetch time, load time, video decode.

The tokenizer manager installs its metrics collector as the observer when
metrics are on; the multimodal loaders call the module functions below from
their io threads. Without an observer every call is a no-op.
"""

from __future__ import annotations

import threading
from typing import Optional

# Receives per-item multimodal stats (an object with observe_media_item,
# observe_media_fetch and observe_video_decode); set by the tokenizer manager
# when metrics are on. Called from the multimodal io threads.
_media_observer = None
_media_fetch = threading.local()


def set_media_observer(observer) -> None:
    global _media_observer
    _media_observer = observer


def media_source(data) -> str:
    """How a media item arrived: url, data_uri, base64, file, bytes or object."""
    if isinstance(data, (bytes, bytearray)):
        return "bytes"
    if not isinstance(data, str):
        url = getattr(data, "url", None)
        return media_source(url) if isinstance(url, str) else "object"
    if data.startswith(("http://", "https://")):
        return "url"
    if data.startswith("data:"):
        return "data_uri"
    if data.startswith("file://") or data.startswith("/"):
        return "file"
    return "base64"


def _media_bytes(data, source: str) -> Optional[int]:
    if source == "bytes":
        return len(data)
    if source == "url":
        return getattr(_media_fetch, "nbytes", None)
    text = data if isinstance(data, str) else getattr(data, "url", None)
    if not isinstance(text, str):
        return None
    if source == "data_uri":
        text = text.partition(",")[2]
    elif source != "base64":
        return None
    return len(text) * 3 // 4 - len(text) + len(text.rstrip("="))


def begin_media_item() -> None:
    _media_fetch.nbytes = None


def note_media_fetch(nbytes: int, seconds: float) -> None:
    """Called by download_remote_media after a URL download completes."""
    _media_fetch.nbytes = nbytes
    observer = _media_observer
    if observer is not None:
        observer.observe_media_fetch(nbytes, seconds)


def observe_media_item(modality: str, data, seconds: float) -> None:
    """One loaded image/video/audio item: count, encoded size and load time
    (fetch + open/decode; video frames are decoded later, see
    observe_video_decode)."""
    observer = _media_observer
    if observer is None:
        return
    source = media_source(data)
    observer.observe_media_item(modality, source, _media_bytes(data, source), seconds)


def observe_video_decode(frames: int, duration_s: float, seconds: float) -> None:
    observer = _media_observer
    if observer is not None:
        observer.observe_video_decode(frames, duration_s, seconds)
