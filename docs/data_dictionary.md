# HUNGREZY data dictionary

The processed datasets written by `uv run python -m hungrezy_ml.data.pipeline` to
`$HUNGREZY_DATA_DIR/processed/`. Every column of every table is listed here;
`tests/test_data_dictionary.py` fails if the pipeline produces a column that isn't documented.

Source: [Yelp Open Dataset](https://www.yelp.com/dataset), five JSON Lines files. It is
for educational use under Yelp's dataset terms and must not be redistributed, so none of
these files are committed.

## Lineage

```
raw/*.json  --ingest-->  interim/<entity>.parquet  --pipeline-->  processed/*.parquet
(immutable)              (typed, + manifest.json)                 (cleaned, validated)
```

- **raw/** is never modified. **interim/** is a typed copy: same rows, explicit Arrow
  schema, timestamps parsed, a manifest with source size, row counts and rejected lines.
- **processed/** is rebuilt from scratch by every pipeline run, so it is reproducible from
  raw plus the code at a given commit.
- The **snapshot date** is the latest review timestamp. Reviews, tips and check-ins after
  it are dropped (`date_after_snapshot`), as are rows dated before Yelp existed
  (`date_before_yelp`, before 2004-07-01).
- Every dropped row is counted per rule in `cleaning_report.json` and `quality_report.md`.

## Identifiers

| Key | Type | Meaning |
|---|---|---|
| `business_id` | string (22 chars) | Yelp's restaurant ID. The canonical key across systems: the backend stores it as `Restaurant.yelpBusinessId`. |
| `user_id` | string (22 chars) | Yelp's user ID. App users of HUNGREZY are not Yelp users and never get one. |
| `restaurant_key`, `user_key` | int32 | Contiguous 0..n-1 surrogate keys, assigned in `business_id` / `user_id` order, so they are deterministic for a given input. For compact joins. |

Model matrix indices are **not** these keys: models fit `IdEncoder` on the training split
only, so that users and items first seen after the split stay unknown (cold) instead of
leaking into training.

## Explicit vs implicit feedback

| Kind | Table | Signal | Polarity |
|---|---|---|---|
| Explicit | `reviews`, `interactions` | 1–5 star rating with a written review | Yes: 1 = bad, 5 = good |
| Implicit | `implicit_events` | Tips now; app views, clicks and saves later (`source = app`) | No: engagement only |
| Item-level | `checkins` | Visits per restaurant | No, and no user at all |

There are **no impressions** in Yelp data (what a user was shown and ignored). A missing
(user, restaurant) pair means "not observed", never "disliked", and must not be used as a
negative label.

---

## restaurants.parquet

One row per restaurant: Yelp businesses whose categories include `Restaurants`.

| Column | Type | Description |
|---|---|---|
| `business_id` | string | Yelp business ID; unique, not null. |
| `restaurant_key` | int32 | Surrogate key 0..n-1 (see Identifiers). |
| `name` | string | Business name as given by Yelp. |
| `address` | string | Street address; may be empty. |
| `postal_code` | string | Postal code; string because of leading zeros and Canadian codes. |
| `latitude` | float64 | WGS84 latitude, -90..90. Rows with missing, out-of-range or (0, 0) coordinates are dropped. |
| `longitude` | float64 | WGS84 longitude, -180..180. |
| `city` | string | City, trimmed and title-cased (`"philadelphia "` → `"Philadelphia"`). |
| `state` | string | State/province code, trimmed and upper-cased. |
| `stars` | float32 | Yelp's aggregate rating, rounded to half stars (1.0–5.0). Other values are dropped. |
| `review_count` | int32 | Yelp's review count for the business (all time, not only kept reviews). |
| `is_open` | int8 | 1 if open at snapshot time, 0 if closed. |
| `categories` | list[string] | Yelp categories, split on commas, trimmed, de-duplicated in order. |
| `cuisines` | list[string] | `categories` without the generic `Restaurants` and `Food`. |
| `hours` | string (JSON) | Opening hours, e.g. `{"Monday": "11:0-22:0"}`; null if unknown. |
| `price_range` | Float32 | Yelp `RestaurantsPriceRange2`, 1 (cheap) to 4 (expensive); null if missing or invalid. |
| `delivery` | bool | `RestaurantsDelivery`; null if unknown. |
| `takeout` | bool | `RestaurantsTakeOut`; null if unknown. |
| `outdoor_seating` | bool | `OutdoorSeating`; null if unknown. |
| `good_for_kids` | bool | `GoodForKids`; null if unknown. |
| `reservations` | bool | `RestaurantsReservations`; null if unknown. |
| `wheelchair_accessible` | bool | `WheelchairAccessible`; null if unknown. |
| `alcohol` | string | `Alcohol` (e.g. `full_bar`, `beer_and_wine`, `none` → null). |
| `wifi` | string | `WiFi` (`free`, `paid`, `no`). |
| `noise_level` | string | `NoiseLevel` (`quiet`, `average`, `loud`, `very_loud`). |

Attribute values arrive as Python-literal strings (`"u'free'"`, `"True"`); they are
parsed with `ast.literal_eval`, which evaluates literals only and never runs code.

## users.parquet

One row per user with at least one kept review or tip.

| Column | Type | Description |
|---|---|---|
| `user_id` | string | Yelp user ID; unique. |
| `user_key` | int32 | Surrogate key 0..n-1. |
| `yelping_since` | datetime64[ms] | Account creation time; null for users missing from Yelp's user file. |
| `yelp_review_count` | int32 | Yelp's all-time review count for the user (all categories). |
| `yelp_average_stars` | float32 | Yelp's all-time average rating given by the user; null if no profile. |
| `fans` | int32 | Number of fans. |
| `n_elite_years` | int16 | Number of distinct years with Elite status. |

Users who appear in reviews or tips but not in the user file keep their activity and get
a placeholder row (null profile fields, zero counts); the count is `users_without_profile`
in `cleaning_report.json`.

## reviews.parquet

Explicit feedback, one row per review. Review text is not kept here (size); load it from
`interim/review.parquet` with `columns=` if needed.

| Column | Type | Description |
|---|---|---|
| `review_id` | string | Yelp review ID; unique. |
| `user_id` | string | Author → `users.user_id`. |
| `business_id` | string | Reviewed restaurant → `restaurants.business_id`. |
| `stars` | int8 | Rating 1–5; non-integer or out-of-range ratings are dropped. |
| `useful` | int32 | "Useful" votes from other users, clipped at 0. |
| `funny` | int32 | "Funny" votes, clipped at 0. |
| `cool` | int32 | "Cool" votes, clipped at 0. |
| `date` | datetime64[ms] | Review time (local time, no time zone). |

## interactions.parquet

Explicit feedback, one row per (user, restaurant): the user-item matrix.

| Column | Type | Description |
|---|---|---|
| `user_id` | string | → `users.user_id`. |
| `business_id` | string | → `restaurants.business_id`. |
| `rating` | int8 | The user's **latest** rating of the restaurant (current opinion). |
| `first_ts` | datetime64[ms] | Time of the first review. Time-based splits must use this. |
| `last_ts` | datetime64[ms] | Time of the latest review. |
| `n_reviews` | int32 | How many times the user reviewed this restaurant (≥ 1). |

## tips.parquet

Cleaned Yelp tips, one row per tip; text not kept.

| Column | Type | Description |
|---|---|---|
| `user_id` | string | → `users.user_id`. |
| `business_id` | string | → `restaurants.business_id`. |
| `tip_ts` | datetime64[ms] | Tip time. |
| `compliment_count` | int32 | Compliments the tip received, clipped at 0. |

Tips have no ID, so a repeat of the same (user, restaurant, timestamp) is dropped as a
duplicate.

## implicit_events.parquet

Implicit feedback, one row per observed event. Not aggregated: repetition and recency are
the signal, and weighting them is a modelling choice.

| Column | Type | Description |
|---|---|---|
| `user_id` | string | → `users.user_id`. |
| `business_id` | string | → `restaurants.business_id`. |
| `event_type` | category | `tip` from Yelp; `view`, `click`, `save` reserved for app events. |
| `event_ts` | datetime64[ms] | When the event happened. |
| `source` | category | `yelp` for dataset events; `app` for events exported from the HUNGREZY-B backend. |

## app_events.parquet

Behaviour of HUNGREZY's own users, imported from the backend's `Interaction` table with
`python -m hungrezy_ml.data.app_events <export.jsonl>`. Not written by the pipeline:
each import appends, deduplicated on `event_id`, so overlapping exports are harmless.
Kept apart from `implicit_events` because app users are not Yelp users.

| Column | Type | Description |
|---|---|---|
| `event_id` | int64 | The backend `Interaction.id`; unique. |
| `user_id` | string | Backend user UUID with an `app:` prefix, so it can never collide with a Yelp ID. |
| `business_id` | string | → `restaurants.business_id` (the backend's `yelpBusinessId`). Restaurants unknown to the models are skipped on export. |
| `event_type` | category | `impression`, `view`, `click`, `save`, `unsave` or `dismiss`. An impression is not a negative. |
| `event_ts` | datetime64[ms] | When it happened, naive UTC. |
| `rank` | Int32 | Position in the list the user saw, when the backend recorded it; else null. |
| `model_version` | string | Model that produced the list, when recorded; else empty. |

## checkins.parquet

Restaurant-level visit events, exploded from Yelp's comma-separated check-in list.
**No user**: usable for popularity and time-of-day features, never as user-item feedback.

| Column | Type | Description |
|---|---|---|
| `business_id` | string | → `restaurants.business_id`. |
| `checkin_ts` | datetime64[ms] | Check-in time. Unparseable, pre-Yelp, post-snapshot and duplicate timestamps are dropped. |

## restaurants_catalog.jsonl

Not a modelling table: the hand-off to the backend. One JSON object per line with
`catalog_version`, the identifying and descriptive restaurant fields above, `hours` as an
object and the parsed attributes grouped under `attributes`. Imported by HUNGREZY-B with
`npm run import:catalog`.

## Validation (Pandera)

`src/hungrezy_ml/data/validation.py` checks on every run:

- Types, ranges (ratings 1–5, stars in half steps, coordinates, price 1–4) and unique IDs.
- Timestamps between 2004-07-01 and today.
- Null-fraction limits on optional columns (e.g. `price_range` ≤ 70%, `yelping_since` ≤ 10%).
- Surrogate keys are exactly 0..n-1.
- No duplicate (user, restaurant) pair in `interactions`, tip or check-in event.
- Referential integrity: every `business_id` and `user_id` in reviews, interactions, tips,
  implicit events and check-ins exists in `restaurants` / `users`.

A failure stops the pipeline before anything is written, and lists every problem at once.
