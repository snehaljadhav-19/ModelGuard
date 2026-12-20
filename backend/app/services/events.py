"""Reconnection-safe SSE event broker with monotonic event IDs and replay buffer."""

from __future__ import annotations

import asyncio
import json
import threading
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MonitoringEvent:
    event_id: int
    model_id: str
    event_type: str
    data: dict[str, Any]

    def to_sse(self) -> dict[str, str]:
        return {
            "id": str(self.event_id),
            "event": self.event_type,
            "data": json.dumps(self.data, default=str),
        }


class MonitoringEventBroker:
    """Thread-safe in-memory SSE broker supporting Last-Event-ID deduplicated replay."""

    def __init__(self, history_size: int = 250) -> None:
        self._lock = threading.Lock()
        self._next_id = 1
        self._history: deque[MonitoringEvent] = deque(maxlen=history_size)
        self._subscribers: list[
            tuple[asyncio.AbstractEventLoop, asyncio.Queue[MonitoringEvent], str | None]
        ] = []

    def publish(self, model_id: str, event_type: str, data: dict[str, Any]) -> MonitoringEvent:
        with self._lock:
            evt = MonitoringEvent(
                event_id=self._next_id,
                model_id=model_id,
                event_type=event_type,
                data={**data, "event_id": self._next_id},
            )
            self._next_id += 1
            self._history.append(evt)
            subscribers = list(self._subscribers)

        for loop, queue, filter_model_id in subscribers:
            if filter_model_id is not None and filter_model_id != model_id:
                continue
            try:
                loop.call_soon_threadsafe(queue.put_nowait, evt)
            except RuntimeError:
                # Loop closed; ignore stale subscriber
                pass
        return evt

    def replay_since(
        self, last_event_id: int, model_id: str | None = None
    ) -> list[MonitoringEvent]:
        with self._lock:
            return [
                e
                for e in self._history
                if e.event_id > last_event_id and (model_id is None or e.model_id == model_id)
            ]

    async def subscribe(
        self,
        *,
        model_id: str | None = None,
        last_event_id: int = 0,
    ) -> AsyncIterator[dict[str, str]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[MonitoringEvent] = asyncio.Queue(maxsize=200)
        entry = (loop, queue, model_id)

        # Snapshot highest seen ID while registering so no duplicate or gap occurs
        with self._lock:
            if last_event_id >= self._next_id:
                last_event_id = 0  # Broker restarted; reset obsolete replay cursor.
            missed = [
                e
                for e in self._history
                if e.event_id > last_event_id and (model_id is None or e.model_id == model_id)
            ]
            highest_replayed = missed[-1].event_id if missed else last_event_id
            self._subscribers.append(entry)

        try:
            for evt in missed:
                yield evt.to_sse()

            while True:
                try:
                    evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                    if evt.event_id > highest_replayed:
                        highest_replayed = evt.event_id
                        yield evt.to_sse()
                except TimeoutError:
                    yield {"event": "heartbeat", "data": json.dumps({"ok": True})}
        finally:
            with self._lock:
                if entry in self._subscribers:
                    self._subscribers.remove(entry)


event_broker = MonitoringEventBroker()
