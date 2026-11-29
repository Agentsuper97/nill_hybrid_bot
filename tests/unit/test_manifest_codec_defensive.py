"""Defensive tests for research manifest serialization."""

from dataclasses import replace
from datetime import timedelta, timezone

import pytest

from app.evidence.manifest_codec import (
    serialize_manifest,
    fingerprint_manifest,
)

from test_evidence_manifest import make_manifest


@pytest.mark.parametrize(
    "invalid",
    [None, {}, "invalid", 123],
)
def test_invalid_manifest_type_is_rejected(invalid):
    with pytest.raises(TypeError):
        serialize_manifest(invalid)


@pytest.mark.parametrize(
    "invalid",
    [None, {}, "invalid", 123],
)
def test_invalid_fingerprint_input_is_rejected(invalid):
    with pytest.raises(TypeError):
        fingerprint_manifest(invalid)


def test_naive_manifest_timestamp_is_rejected():
    baseline = make_manifest()

    invalid = replace(
        baseline,
        as_of=baseline.as_of.replace(tzinfo=None),
    )

    with pytest.raises(ValueError, match="timezone-aware"):
        serialize_manifest(invalid)


def test_direct_timezone_equivalence():
    baseline = make_manifest()

    alternative = replace(
        baseline,
        as_of=baseline.as_of.astimezone(
            timezone(timedelta(hours=-5))
        ),
    )

    assert serialize_manifest(
        alternative
    ) == serialize_manifest(baseline)

    assert fingerprint_manifest(
        alternative
    ) == fingerprint_manifest(baseline)


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "fingerprint_schema_version",
        "symbol",
        "as_of",
        "observation_id",
        "observation_fingerprint",
        "quality_reason",
        "availability_reason",
        "availability_limitations",
        "provenance_error",
        "final_reason",
    ],
)
def test_manifest_content_changes_fingerprint(field):
    baseline = make_manifest()
    entry = baseline.observations[0]

    changes = {
        "schema_version": {
            "schema_version": "research-manifest-v2",
        },
        "fingerprint_schema_version": {
            "fingerprint_schema_version": "market-observation-v2",
        },
        "symbol": {
            "symbol": "AMD",
        },
        "as_of": {
            "as_of": baseline.as_of + timedelta(seconds=1),
        },
        "observation_id": {
            "observations": (
                replace(entry, observation_id=2),
            ),
        },
        "observation_fingerprint": {
            "observations": (
                replace(entry, fingerprint="a" * 64),
            ),
        },
        "quality_reason": {
            "quality_gate": replace(
                baseline.quality_gate,
                reason="Different quality assessment.",
            ),
        },
        "availability_reason": {
            "availability_gate": replace(
                baseline.availability_gate,
                reason="Different availability assessment.",
            ),
        },
        "availability_limitations": {
            "availability_gate": replace(
                baseline.availability_gate,
                limitations=("Additional research limitation.",),
            ),
        },
        "provenance_error": {
            "provenance_error": "Different provenance outcome.",
        },
        "final_reason": {
            "final_gate": replace(
                baseline.final_gate,
                reason="Different final assessment.",
            ),
        },
    }

    modified = replace(baseline, **changes[field])

    assert fingerprint_manifest(
        modified
    ) != fingerprint_manifest(baseline)


@pytest.mark.parametrize(
    "invalid",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_manifest_content_is_rejected(invalid):
    baseline = make_manifest()

    modified = replace(
        baseline,
        quality_gate=replace(
            baseline.quality_gate,
            reason=invalid,
        ),
    )

    with pytest.raises(ValueError):
        serialize_manifest(modified)


def test_unicode_content_is_preserved():
    baseline = make_manifest()
    reason = "Research limitation: café"

    modified = replace(
        baseline,
        final_gate=replace(
            baseline.final_gate,
            reason=reason,
        ),
    )

    assert reason in serialize_manifest(modified)

    assert fingerprint_manifest(
        modified
    ) != fingerprint_manifest(baseline)
