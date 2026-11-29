"""Contract tests for deterministic manifest serialization."""

import hashlib
import json
from dataclasses import replace
from datetime import timedelta, timezone

import pytest

from app.evidence.manifest_codec import (
    serialize_manifest,
    fingerprint_manifest,
)
from app.evidence.availability_gate import (
    ResearchPolicy,
    evaluate_availability,
)
from app.evidence.provenance import AvailabilityBasis
from app.evidence.quality_gate import EvidenceDecision

from test_evidence_manifest import (
    CUTOFF,
    make_manifest,
    make_observation,
)


def test_serialization_returns_json_text():
    manifest = make_manifest()
    serialized = serialize_manifest(manifest)

    assert isinstance(serialized, str)
    assert isinstance(json.loads(serialized), dict)


def test_serialization_preserves_all_manifest_fields():
    manifest = make_manifest()
    payload = json.loads(serialize_manifest(manifest))

    assert set(payload) == {
        "schema_version",
        "fingerprint_schema_version",
        "symbol",
        "as_of",
        "policy",
        "observations",
        "quality_gate",
        "availability_gate",
        "provenance_error",
        "final_gate",
    }

    assert payload["schema_version"] == manifest.schema_version
    assert (
        payload["fingerprint_schema_version"]
        == manifest.fingerprint_schema_version
    )
    assert payload["symbol"] == manifest.symbol
    assert payload["as_of"] == CUTOFF.isoformat(
        timespec="microseconds"
    )
    assert payload["policy"] == "exploratory"
    assert payload["provenance_error"] is None


def test_serialization_preserves_observation_identity():
    manifest = make_manifest()
    payload = json.loads(serialize_manifest(manifest))

    assert payload["observations"] == [
        {
            "observation_id": entry.observation_id,
            "fingerprint": entry.fingerprint,
        }
        for entry in manifest.observations
    ]


def test_serialization_preserves_quality_and_final_gates():
    manifest = make_manifest()
    payload = json.loads(serialize_manifest(manifest))

    for name in ("quality_gate", "final_gate"):
        gate = getattr(manifest, name)

        assert payload[name] == {
            "decision": gate.decision.value,
            "reason": gate.reason,
            "approved_for_research": gate.approved_for_research,
        }


def test_serialization_preserves_availability_assessment():
    manifest = make_manifest()
    payload = json.loads(serialize_manifest(manifest))
    gate = manifest.availability_gate

    assert payload["availability_gate"] == {
        "policy": gate.policy.value,
        "approved_for_research": gate.approved_for_research,
        "reason": gate.reason,
        "limitations": list(gate.limitations),
    }


def test_serialization_is_deterministic():
    assert serialize_manifest(
        make_manifest()
    ) == serialize_manifest(make_manifest())


def test_serialization_uses_canonical_json():
    serialized = serialize_manifest(make_manifest())

    expected = json.dumps(
        json.loads(serialized),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    assert serialized == expected


def test_equivalent_cutoffs_have_identical_serialization():
    alternative = CUTOFF.astimezone(
        timezone(timedelta(hours=-5))
    )

    assert serialize_manifest(
        make_manifest(as_of=alternative)
    ) == serialize_manifest(make_manifest())


def test_manifest_fingerprint_is_sha256_of_canonical_json():
    manifest = make_manifest()

    expected = hashlib.sha256(
        serialize_manifest(manifest).encode("utf-8")
    ).hexdigest()

    assert fingerprint_manifest(manifest) == expected
    assert len(expected) == 64


def test_manifest_fingerprint_is_deterministic():
    assert fingerprint_manifest(
        make_manifest()
    ) == fingerprint_manifest(make_manifest())


def test_rejected_manifest_preserves_policy_and_decisions():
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

    payload = json.loads(serialize_manifest(rejected))

    assert payload["policy"] == "strict"
    assert payload["quality_gate"]["approved_for_research"]
    assert not payload["availability_gate"]["approved_for_research"]
    assert not payload["final_gate"]["approved_for_research"]

    assert fingerprint_manifest(
        rejected
    ) != fingerprint_manifest(baseline)


def test_observation_order_affects_manifest_fingerprint():
    bar, evidence = make_observation()
    second = replace(evidence, observation_id=2)

    first_manifest = make_manifest(
        observations=((bar, evidence), (bar, second))
    )

    second_manifest = make_manifest(
        observations=((bar, second), (bar, evidence))
    )

    assert fingerprint_manifest(
        first_manifest
    ) != fingerprint_manifest(second_manifest)
