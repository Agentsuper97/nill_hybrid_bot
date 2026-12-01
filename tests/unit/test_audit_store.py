"""Contract tests for persistent research audit storage."""

from dataclasses import replace
from datetime import datetime, timezone

from app.storage.audit_store import AuditStore
from app.storage.market_store import MarketStore
from app.evidence.manifest_codec import fingerprint_manifest
from app.evidence.availability_gate import (
    ResearchPolicy,
    evaluate_availability,
)
from app.evidence.provenance import AvailabilityBasis
from app.evidence.quality_gate import EvidenceDecision

from test_evidence_manifest import make_manifest


def test_new_audit_store_is_empty(tmp_path):
    store = AuditStore(tmp_path / "market.sqlite")

    assert store.count_manifests() == 0


def test_manifest_can_be_persisted(tmp_path):
    store = AuditStore(tmp_path / "market.sqlite")
    manifest = make_manifest()

    record = store.save_manifest(manifest)

    assert record.id > 0
    assert record.manifest == manifest
    assert store.count_manifests() == 1


def test_manifest_fingerprint_is_preserved(tmp_path):
    store = AuditStore(tmp_path / "market.sqlite")
    manifest = make_manifest()

    record = store.save_manifest(manifest)

    assert record.manifest_hash == fingerprint_manifest(manifest)


def test_manifest_can_be_retrieved(tmp_path):
    store = AuditStore(tmp_path / "market.sqlite")
    saved = store.save_manifest(make_manifest())

    restored = store.load_manifest(saved.id)

    assert restored == saved


def test_manifest_survives_repository_reopening(tmp_path):
    database = tmp_path / "market.sqlite"

    saved = AuditStore(database).save_manifest(make_manifest())
    reopened = AuditStore(database)

    assert reopened.count_manifests() == 1
    assert reopened.load_manifest(saved.id) == saved


def test_recording_time_is_separate_from_research_cutoff(tmp_path):
    store = AuditStore(tmp_path / "market.sqlite")
    manifest = make_manifest()

    before = datetime.now(timezone.utc)
    record = store.save_manifest(manifest)
    after = datetime.now(timezone.utc)

    assert record.recorded_at.tzinfo == timezone.utc
    assert before <= record.recorded_at <= after
    assert record.manifest.as_of == manifest.as_of


def test_repeated_assessments_preserve_distinct_events(tmp_path):
    store = AuditStore(tmp_path / "market.sqlite")
    manifest = make_manifest()

    first = store.save_manifest(manifest)
    second = store.save_manifest(manifest)

    assert first.id != second.id
    assert first.manifest_hash == second.manifest_hash
    assert store.count_manifests() == 2
    assert store.load_manifest(first.id) == first
    assert store.load_manifest(second.id) == second


def test_rejected_assessment_is_preserved(tmp_path):
    store = AuditStore(tmp_path / "market.sqlite")
    baseline = make_manifest()

    availability = evaluate_availability(
        (AvailabilityBasis.ESTIMATED_POLICY,),
        policy=ResearchPolicy.STRICT,
    )

    rejected = make_manifest(
        availability_gate=availability,
        final_gate=replace(
            baseline.final_gate,
            decision=EvidenceDecision.BLOCK,
            reason=availability.reason,
            approved_for_research=False,
        ),
    )

    saved = store.save_manifest(rejected)
    restored = store.load_manifest(saved.id)

    assert restored.manifest == rejected
    assert not restored.manifest.final_gate.approved_for_research


def test_missing_manifest_returns_none(tmp_path):
    store = AuditStore(tmp_path / "market.sqlite")

    assert store.load_manifest(999) is None


def test_audit_and_market_storage_can_share_database(tmp_path):
    database = tmp_path / "market.sqlite"

    market = MarketStore(database)
    audit = AuditStore(database)

    saved = audit.save_manifest(make_manifest())

    assert market.count_bars() == 0
    assert audit.count_manifests() == 1
    assert audit.load_manifest(saved.id) == saved
