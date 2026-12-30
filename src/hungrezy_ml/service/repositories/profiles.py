"""Onboarding preferences pushed to the service (PUT /users/{id}/preferences).

In-process and thread-safe. This is a convenience cache, not a system of record: the backend
owns users and sends the full profile with every /v1 and /recommendations request, so a
restart (or another replica) losing these entries only affects the legacy GET routes.
Bounded: the oldest entries are evicted past `max_users`.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class UserPreferences:
    cuisines: list[str] = field(default_factory=list)
    price_range: int | None = None
    liked_items: list[int] = field(default_factory=list)


class PreferenceStore:
    def __init__(self, max_users: int = 100_000) -> None:
        self._data: OrderedDict[str, UserPreferences] = OrderedDict()
        self._lock = threading.Lock()
        self.max_users = max_users

    def get(self, user_id: str) -> UserPreferences | None:
        with self._lock:
            return self._data.get(user_id)

    def put(self, user_id: str, prefs: UserPreferences) -> None:
        with self._lock:
            self._data[user_id] = prefs
            self._data.move_to_end(user_id)
            while len(self._data) > self.max_users:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)
