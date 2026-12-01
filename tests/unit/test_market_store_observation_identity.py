"""Contract tests for exact historical observation retrieval."""

import sqlite3

from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from app.storage.market_store import MarketStore
from app.evidence.fingerprint import fingerprint_observation
from app.evidence.provenance import AvailabilityBasis

from test_evidence_manifest import make_observation


def make_store(tmp_path):
    store = MarketStore(tmp_path / "market.sqlite")
    bar, _ = make_observation()

    assert store.save_bars([bar]) == 1

    cutoff = datetime.now(timezone.utc) + timedelta(days=1)

    observations = store.load_observations_as_of(
        bar.symbol,
        cutoff,
    )

    assert len(observations) == 1

    return store, observations[0]


def test_load_exact_observation_identity(tmp_path):
    store, expected = make_store(tmp_path)

    _, evidence = expected

    actual = store.load_observation_by_id(
        evidence.observation_id
    )

    assert actual == expected


def test_exact_observation_preserves_fingerprint(tmp_path):
    store, expected = make_store(tmp_path)

    bar, evidence = expected

    actual = store.load_observation_by_id(
        evidence.observation_id
    )

    assert fingerprint_observation(*actual) == (
        fingerprint_observation(bar, evidence)
    )


def test_exact_observation_survives_store_reopening(tmp_path):
    store, expected = make_store(tmp_path)

    reopened = MarketStore(store.path)

    assert reopened.load_observation_by_id(
        expected[1].observation_id
    ) == expected


def test_missing_observation_returns_none(tmp_path):
    store = MarketStore(tmp_path / "market.sqlite")

    assert store.load_observation_by_id(999) is None


@pytest.mark.parametrize(
    "invalid",
    [0, -1, True, False, 1.5, "1", None, 2**63],
)
def test_invalid_observation_identity_is_rejected(
    tmp_path, invalid
):
    store = MarketStore(tmp_path / "market.sqlite")

    with pytest.raises(ValueError):
        store.load_observation_by_id(invalid)


def test_original_observation_survives_new_revision(tmp_path):
    store, original = make_store(tmp_path)

    bar, evidence = original

    revised = bar.model_copy(
        update={"close": bar.close + 1.0}
    )

    # Insert a legitimate later revision with a distinct
    # retrieval timestamp, without depending on clock timing.
    retrieved_at = (
        evidence.retrieved_at + timedelta(seconds=1)
    ).isoformat()

    with closing(sqlite3.connect(store.path)) as connection:
        with connection:
            cursor = connection.execute("""
                INSERT INTO market_bars (
                    symbol, timeframe, timestamp,
                    available_at, open, high, low,
                    close, volume, source, adjusted,
                    retrieved_at, availability_basis
                )
                SELECT
                    symbol, timeframe, timestamp,
                    available_at, open, high, low,
                    ?, volume, source, adjusted,
                    ?, availability_basis
                FROM market_bars
                WHERE id = ?
            """, (
                revised.close,
                retrieved_at,
                evidence.observation_id,
            ))

            revised_id = cursor.lastrowid

    assert revised_id != evidence.observation_id

    assert store.load_observation_by_id(
        evidence.observation_id
    ) == original

    latest = store.load_observation_by_id(revised_id)

    assert latest[0].close == revised.close
    assert latest[1].observation_id == revised_id

    assert fingerprint_observation(*latest) != (
        fingerprint_observation(*original)
    )

    assert store.count_bars() == 2


def test_deleted_observation_is_not_substituted(tmp_path):
    store, original = make_store(tmp_path)

    observation_id = original[1].observation_id

    with closing(sqlite3.connect(store.path)) as connection:
        with connection:
            connection.execute(
                "DELETE FROM market_bars WHERE id = ?",
                (observation_id,),
            )

    assert store.load_observation_by_id(
        observation_id
    ) is None


@pytest.mark.parametrize(
    "basis",
    list(AvailabilityBasis),
)
def test_exact_observation_preserves_availability_basis(
    tmp_path, basis
):
    store = MarketStore(tmp_path / "market.sqlite")

    bar, _ = make_observation()

    bar = bar.model_copy(
        update={"availability_basis": basis}
    )

    assert store.save_bars([bar]) == 1

    cutoff = datetime.now(timezone.utc) + timedelta(days=1)

    expected = store.load_observations_as_of(
        bar.symbol,
        cutoff,
    )[0]

    actual = store.load_observation_by_id(
        expected[1].observation_id
    )

    assert actual == expected
    assert actual[0].availability_basis == basis
    assert actual[1].availability_basis == basis


def test_invalid_stored_adjusted_flag_is_rejected(tmp_path):
    store, original = make_store(tmp_path)

    observation_id = original[1].observation_id

    with closing(sqlite3.connect(store.path)) as connection:
        with connection:
            connection.execute(
                "UPDATE market_bars SET adjusted = ? WHERE id = ?",
                (2, observation_id),
            )

    with pytest.raises(ValueError):
        store.load_observation_by_id(observation_id)
