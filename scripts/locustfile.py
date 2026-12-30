"""Locust load profile for the ML service (used by scripts/benchmark.py).

Traffic mix (weights): personalized for known users 5, hybrid with location/radius/price 3,
new-user onboarding 2, similar 1, explain 1. HUNGREZY_BENCH_REPEAT (0-1) is the share of
requests drawn from a small fixed pool of request bodies, so the response cache can hit;
0 makes every request unique (the uncached, worst-case path).
"""

import json
import os
import random

from locust import HttpUser, between, task

WORLD = json.loads(
    os.environ.get("HUNGREZY_BENCH_WORLD", '{"users":[],"items":[],"cuisines":[],"points":[]}')
)
REPEAT = float(os.environ.get("HUNGREZY_BENCH_REPEAT", "0"))
TOKEN = os.environ.get("HUNGREZY_SERVICE_TOKEN")
POOL = 50  # distinct "popular" requests when repeating


def _known(rng):
    return {"user_id": rng.choice(WORLD["users"]), "k": 10}


def _hybrid(rng):
    lat, lon = rng.choice(WORLD["points"])
    lo = rng.randint(1, 3)
    return {
        "user_id": rng.choice(WORLD["users"]),
        "k": 20,
        "location": {"latitude": lat, "longitude": lon},
        "radius_km": rng.choice([3, 10, 25]),
        "price_range": {"min": lo, "max": rng.randint(lo, 4)},
        "hour": rng.randint(0, 23),
    }


def _onboarding(rng):
    return {
        "user_id": f"app:{rng.randint(1, 10**9)}",
        "k": 10,
        "cuisines": rng.sample(WORLD["cuisines"], 2),
    }


class ServiceUser(HttpUser):
    wait_time = between(0.0, 0.05)

    def on_start(self):
        if TOKEN:
            self.client.headers["Authorization"] = f"Bearer {TOKEN}"

    def _rng(self):
        if random.random() < REPEAT:
            return random.Random(random.randrange(POOL))  # one of POOL fixed bodies
        return random.Random()

    def _post(self, path, body, name):
        with self.client.post(path, json=body, name=name, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")

    @task(5)
    def personalized(self):
        self._post("/recommendations/personalized", _known(self._rng()), "personalized")

    @task(3)
    def hybrid(self):
        self._post("/recommendations/hybrid", _hybrid(self._rng()), "hybrid+filters")

    @task(2)
    def onboarding(self):
        self._post("/recommendations/personalized", _onboarding(self._rng()), "new user")

    @task(1)
    def similar(self):
        rng = self._rng()
        self._post(
            "/recommendations/similar",
            {"restaurant_id": rng.choice(WORLD["items"]), "k": 10},
            "similar",
        )

    @task(1)
    def explain(self):
        rng = self._rng()
        self._post(
            "/recommendations/explain",
            {"user_id": rng.choice(WORLD["users"]), "restaurant_id": rng.choice(WORLD["items"])},
            "explain",
        )
