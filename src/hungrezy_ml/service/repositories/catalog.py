"""Restaurant catalogue: metadata the service needs per restaurant, as aligned arrays.

Row i of every array is item i of every model matrix, so filters are vectorised boolean
masks over the whole catalogue (microseconds), never per-item Python loops on the hot path.
The source is the model bundle's item table, snapshotted at training time; live business
data (opening status today, new restaurants) is owned by the backend, which re-checks it.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from hungrezy_ml.recsys.context import haversine_km


def _float(col: pd.Series, na: float) -> np.ndarray:
    return col.astype("Float64").to_numpy(dtype=np.float64, na_value=na)


class RestaurantCatalog:
    def __init__(self, items: pd.DataFrame) -> None:
        self.items = items
        self.ids = items["business_id"].astype(str).to_numpy()
        self.index = {b: i for i, b in enumerate(self.ids)}
        self.names = items["name"].tolist()
        self.lat = _float(items["latitude"], np.nan)
        self.lon = _float(items["longitude"], np.nan)
        self.price = _float(items["price_range"], np.nan)
        self.stars = _float(items["stars"], np.nan)
        self.review_count = _float(items["review_count"], 0.0)
        self.is_open = items["is_open"].fillna(0).to_numpy() == 1
        self.cuisines = [list(c) if c is not None else [] for c in items["cuisines"]]
        self.cuisine_sets = [{c.lower() for c in cs} for cs in self.cuisines]

    def __len__(self) -> int:
        return len(self.ids)

    def item(self, business_id: str) -> int | None:
        return self.index.get(business_id)

    def indices(self, business_ids: Iterable[str]) -> tuple[list[int], list[str]]:
        """(known indices, unknown ids)."""
        known, unknown = [], []
        for b in business_ids:
            i = self.index.get(b)
            (unknown.append(b) if i is None else known.append(i))
        return known, unknown

    def distances(self, latitude: float, longitude: float) -> np.ndarray:
        return haversine_km(latitude, longitude, self.lat, self.lon)

    def eligible(
        self,
        *,
        include_closed: bool = False,
        location: tuple[float, float] | None = None,
        radius_km: float | None = None,
        min_price: int | None = None,
        max_price: int | None = None,
        cuisines: Iterable[str] = (),
        exclude: Iterable[str] = (),
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """(eligibility mask, distances or None). Unknown price passes price filters, unknown
        coordinates fail a radius filter (we cannot show it is inside)."""
        mask = np.ones(len(self), dtype=bool) if include_closed else self.is_open.copy()
        dist = None
        if location is not None:
            dist = self.distances(*location)
            if radius_km is not None:
                mask &= dist <= radius_km
        if min_price is not None:
            mask &= ~(self.price < min_price)
        if max_price is not None:
            mask &= ~(self.price > max_price)
        wanted = {c.lower() for c in cuisines}
        if wanted:
            mask &= np.array([bool(s & wanted) for s in self.cuisine_sets])
        known, _ = self.indices(exclude)
        if known:
            mask[known] = False
        return mask, dist
