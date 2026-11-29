"""Contract tests for strict research manifest deserialization."""

import json
from dataclasses import replace
from datetime import timezone

import pytest

from app.evidence.manifest_codec import (
    serialize_manifest,
    deserialize_manifest,
    fingerprint_manifest,
)
from app.evidence.manifest import (
    ResearchEvidenceManifest,
    ObservationFingerprint,
)
from app.evidence.availability_gate import (
    ResearchPolicy,
    evaluate_availability,
)
from app.evidence.provenance import AvailabilityBasis
from app.evidence.quality_gate import EvidenceDecision

from test_evidence_manifest import (
    make_manifest,
    make_observation,
)


def test_manifest_round_trip():
    original = make_manifest()
    restored = deserialize_manifest(
        serialize_manifest(original)
    )

    assert isinstance(restored, ResearchEvidenceManifest)
    assert restored == original


def test_round_trip_preserves_canonical_json():
    original = make_manifest()
    serialized = serialize_manifest(original)

    restored = deserialize_manifest(serialized)

    assert serialize_manifest(restored) == serialized


def test_round_trip_preserves_fingerprint():
    original = make_manifest()

    restored = deserialize_manifest(
        serialize_manifest(original)
    )

    assert fingerprint_manifest(
        restored
    ) == fingerprint_manifest(original)


def test_round_trip_restores_immutable_types():
    restored = deserialize_manifest(
        serialize_manifest(make_manifest())
    )

    assert isinstance(restored.observations, tuple)
    assert isinstance(
        restored.observations[0],
        ObservationFingerprint,
    )
    assert isinstance(
        restored.availability_gate.limitations,
        tuple,
    )
    assert isinstance(restored.policy, ResearchPolicy)
    assert isinstance(
        restored.availability_gate.policy,
        ResearchPolicy,
    )
    assert isinstance(
        restored.quality_gate.decision,
        EvidenceDecision,
    )
    assert isinstance(
        restored.final_gate.decision,
        EvidenceDecision,
    )
    assert restored.as_of.tzinfo == timezone.utc


def test_rejected_manifest_round_trip():
    baseline = make_manifest()

    availability = evaluate_availability(
        (AvailabilityBasis.ESTIMATED_POLICY,),
        policy=ResearchPolicy.STRICT,
    )

    original = make_manifest(
        availability_gate=availability,
        final_gate=replace(
            baseline.final_gate,
            decision=EvidenceDecision.BLOCK,
            reason=availability.reason,
            approved_for_research=False,
        ),
    )

    restored = deserialize_manifest(
        serialize_manifest(original)
    )

    assert restored == original
    assert not restored.final_gate.approved_for_research


def test_observation_order_survives_round_trip():
    bar, evidence = make_observation()

    original = make_manifest(
        observations=(
            (bar, replace(evidence, observation_id=2)),
            (bar, evidence),
        ),
    )

    restored = deserialize_manifest(
        serialize_manifest(original)
    )

    assert tuple(
        entry.observation_id
        for entry in restored.observations
    ) == (2, 1)


def test_rejected_duplicate_observations_survive():
    baseline = make_manifest()
    observation = make_observation()

    original = make_manifest(
        observations=(observation, observation),
        provenance_error="Duplicate observation identity.",
        final_gate=replace(
            baseline.final_gate,
            decision=EvidenceDecision.BLOCK,
            approved_for_research=False,
        ),
    )

    restored = deserialize_manifest(
        serialize_manifest(original)
    )

    assert restored == original
    assert len(restored.observations) == 2


def test_empty_rejected_manifest_round_trip():
    baseline = make_manifest()

    blocked = replace(
        baseline.final_gate,
        decision=EvidenceDecision.BLOCK,
        approved_for_research=False,
    )

    original = make_manifest(
        observations=(),
        quality_gate=blocked,
        availability_gate=replace(
            baseline.availability_gate,
            approved_for_research=False,
        ),
        final_gate=blocked,
    )

    restored = deserialize_manifest(
        serialize_manifest(original)
    )

    assert restored == original
    assert restored.observations == ()


@pytest.mark.parametrize(
    "invalid",
    [None, {}, 123, b"{}"],
)
def test_non_string_input_is_rejected(invalid):
    with pytest.raises(TypeError):
        deserialize_manifest(invalid)


@pytest.mark.parametrize(
    "invalid",
    ["", "{", "null", "[]", "123"],
)
def test_invalid_json_document_is_rejected(invalid):
    with pytest.raises(ValueError):
        deserialize_manifest(invalid)


@pytest.mark.parametrize(
    "field",
    ["schema_version", "fingerprint_schema_version"],
)
def test_unsupported_schema_is_rejected(field):
    payload = json.loads(
        serialize_manifest(make_manifest())
    )

    payload[field] = "unsupported-version"

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


def test_missing_manifest_field_is_rejected():
    payload = json.loads(
        serialize_manifest(make_manifest())
    )

    del payload["final_gate"]

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


def test_unexpected_manifest_field_is_rejected():
    payload = json.loads(
        serialize_manifest(make_manifest())
    )

    payload["unexpected"] = "invalid"

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


def test_duplicate_json_keys_are_rejected():
    serialized = serialize_manifest(make_manifest())

    corrupted = '{"symbol":"AMD",' + serialized[1:]

    with pytest.raises(ValueError):
        deserialize_manifest(corrupted)
