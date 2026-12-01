"""Defensive integrity tests for persistent research audit storage."""

import hashlib
import json
import sqlite3

from contextlib import closing
from dataclasses import replace

import pytest

from app.storage.audit_store import AuditStore, AuditIntegrityError
from app.evidence.manifest_codec import serialize_manifest

from test_evidence_manifest import make_manifest


def make_store(tmp_path):
    store = AuditStore(tmp_path / "market.sqlite")
    record = store.save_manifest(make_manifest())
    return store, record


def corrupt_record(store, record_id, **changes):
    allowed = {
        "manifest_json",
        "manifest_hash",
        "recorded_at",
    }

    if not changes or not set(changes).issubset(allowed):
        raise ValueError("Invalid corruption test fields.")

    assignments = ", ".join(
        f"{field} = ?" for field in changes
    )

    with closing(sqlite3.connect(store.path)) as connection:
        with connection:
            connection.execute(
                f"UPDATE research_manifests SET {assignments} WHERE id = ?",
                (*changes.values(), record_id),
            )


def payload_hash(payload):
    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


@pytest.mark.parametrize(
    "invalid",
    [None, {}, "invalid", 123],
)
def test_invalid_manifest_input_is_rejected(tmp_path, invalid):
    store = AuditStore(tmp_path / "market.sqlite")

    with pytest.raises(TypeError):
        store.save_manifest(invalid)

    assert store.count_manifests() == 0


@pytest.mark.parametrize(
    "invalid",
    [0, -1, True, 1.5, "1", None],
)
def test_invalid_record_identity_is_rejected(tmp_path, invalid):
    store = AuditStore(tmp_path / "market.sqlite")

    with pytest.raises(ValueError):
        store.load_manifest(invalid)


def test_modified_manifest_content_is_detected(tmp_path):
    store, record = make_store(tmp_path)

    payload = serialize_manifest(record.manifest)
    modified = payload.replace('"NVDA"', '"AMD"', 1)

    assert modified != payload

    corrupt_record(
        store,
        record.id,
        manifest_json=modified,
    )

    with pytest.raises(AuditIntegrityError, match="fingerprint mismatch"):
        store.load_manifest(record.id)


@pytest.mark.parametrize(
    "invalid",
    ["", "a" * 63, "a" * 64, "g" * 64, "A" * 64],
)
def test_modified_manifest_hash_is_detected(tmp_path, invalid):
    store, record = make_store(tmp_path)

    corrupt_record(
        store,
        record.id,
        manifest_hash=invalid,
    )

    with pytest.raises(AuditIntegrityError):
        store.load_manifest(record.id)


@pytest.mark.parametrize(
    "invalid",
    ["", "{", "null", "[]", "123"],
)
def test_malformed_payload_with_matching_hash_is_rejected(
    tmp_path, invalid
):
    store, record = make_store(tmp_path)

    corrupt_record(
        store,
        record.id,
        manifest_json=invalid,
        manifest_hash=payload_hash(invalid),
    )

    with pytest.raises(AuditIntegrityError):
        store.load_manifest(record.id)


def test_noncanonical_payload_with_matching_hash_is_rejected(tmp_path):
    store, record = make_store(tmp_path)

    canonical = serialize_manifest(record.manifest)
    modified = json.dumps(
        json.loads(canonical),
        indent=2,
    )

    assert modified != canonical

    corrupt_record(
        store,
        record.id,
        manifest_json=modified,
        manifest_hash=payload_hash(modified),
    )

    with pytest.raises(AuditIntegrityError, match="not canonical"):
        store.load_manifest(record.id)


@pytest.mark.parametrize(
    "field",
    ["schema_version", "fingerprint_schema_version"],
)
def test_unsupported_schema_with_matching_hash_is_rejected(
    tmp_path, field
):
    store, record = make_store(tmp_path)

    payload = json.loads(
        serialize_manifest(record.manifest)
    )

    payload[field] = "unsupported-version"

    modified = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )

    corrupt_record(
        store,
        record.id,
        manifest_json=modified,
        manifest_hash=payload_hash(modified),
    )

    with pytest.raises(AuditIntegrityError):
        store.load_manifest(record.id)


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "invalid",
        "2026-11-30T12:00:00",
        "2026-11-30T12:00:00.000000-05:00",
        "2026-11-30T12:00:00+00:00",
    ],
)
def test_invalid_recording_timestamp_is_rejected(tmp_path, invalid):
    store, record = make_store(tmp_path)

    corrupt_record(
        store,
        record.id,
        recorded_at=invalid,
    )

    with pytest.raises(AuditIntegrityError):
        store.load_manifest(record.id)


def test_contradictory_approval_with_matching_hash_is_rejected(tmp_path):
    store, record = make_store(tmp_path)

    payload = json.loads(
        serialize_manifest(record.manifest)
    )

    payload["availability_gate"]["approved_for_research"] = False

    modified = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )

    corrupt_record(
        store,
        record.id,
        manifest_json=modified,
        manifest_hash=payload_hash(modified),
    )

    with pytest.raises(AuditIntegrityError):
        store.load_manifest(record.id)


def test_invalid_manifest_is_not_persisted(tmp_path):
    store = AuditStore(tmp_path / "market.sqlite")

    invalid = replace(
        make_manifest(),
        schema_version="unsupported-version",
    )

    with pytest.raises(ValueError):
        store.save_manifest(invalid)

    assert store.count_manifests() == 0


def test_corrupted_record_does_not_damage_other_records(tmp_path):
    store, first = make_store(tmp_path)
    second = store.save_manifest(make_manifest())

    corrupt_record(
        store,
        first.id,
        manifest_hash="invalid",
    )

    with pytest.raises(AuditIntegrityError):
        store.load_manifest(first.id)

    assert store.load_manifest(second.id) == second
    assert store.count_manifests() == 2
