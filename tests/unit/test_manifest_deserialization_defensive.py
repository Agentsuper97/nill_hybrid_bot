"""Defensive validation of stored research manifests."""

import json

import pytest

from app.evidence.manifest_codec import (
    serialize_manifest,
    deserialize_manifest,
)

from test_evidence_manifest import make_manifest


def make_payload():
    return json.loads(
        serialize_manifest(make_manifest())
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("symbol", ""),
        ("symbol", "nvda"),
        ("symbol", 123),
        ("as_of", "invalid"),
        ("as_of", "2026-11-07T00:00:00"),
        ("as_of", "2026-11-06T19:00:00.000000-05:00"),
        ("policy", "unknown"),
        ("provenance_error", 123),
        ("provenance_error", ""),
        ("observations", {}),
        ("quality_gate", []),
        ("availability_gate", None),
        ("final_gate", "invalid"),
    ],
)
def test_invalid_top_level_values(field, value):
    payload = make_payload()
    payload[field] = value

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


@pytest.mark.parametrize(
    "invalid",
    [0, -1, True, 1.5, "1", None],
)
def test_invalid_observation_identity(invalid):
    payload = make_payload()

    payload["observations"][0]["observation_id"] = invalid

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
        123,
        None,
    ],
)
def test_invalid_observation_fingerprint(invalid):
    payload = make_payload()

    payload["observations"][0]["fingerprint"] = invalid

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


@pytest.mark.parametrize(
    "gate",
    ["quality_gate", "availability_gate", "final_gate"],
)
@pytest.mark.parametrize(
    "invalid",
    [1, 0, "true", None],
)
def test_invalid_gate_approval(gate, invalid):
    payload = make_payload()

    payload[gate]["approved_for_research"] = invalid

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


@pytest.mark.parametrize(
    "gate",
    ["quality_gate", "final_gate"],
)
def test_unknown_gate_decision(gate):
    payload = make_payload()
    payload[gate]["decision"] = "unknown"

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


@pytest.mark.parametrize(
    "gate",
    ["quality_gate", "final_gate"],
)
def test_contradictory_gate_decision(gate):
    payload = make_payload()
    payload[gate]["decision"] = "block"

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


@pytest.mark.parametrize(
    "invalid",
    ["invalid", {}, [123], [None], [""]],
)
def test_invalid_availability_limitations(invalid):
    payload = make_payload()

    payload["availability_gate"]["limitations"] = invalid

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


def test_conflicting_research_policies():
    payload = make_payload()
    payload["policy"] = "strict"

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


@pytest.mark.parametrize(
    "conflict",
    [
        "quality",
        "availability",
        "provenance",
        "empty_observations",
        "duplicate_observations",
    ],
)
def test_contradictory_final_approval(conflict):
    payload = make_payload()

    if conflict == "quality":
        payload["quality_gate"]["decision"] = "block"
        payload["quality_gate"]["approved_for_research"] = False

    elif conflict == "availability":
        payload["availability_gate"]["approved_for_research"] = False

    elif conflict == "provenance":
        payload["provenance_error"] = "Invalid provenance."

    elif conflict == "empty_observations":
        payload["observations"] = []

    elif conflict == "duplicate_observations":
        payload["observations"].append(
            dict(payload["observations"][0])
        )

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


@pytest.mark.parametrize(
    "field",
    ["quality_gate", "availability_gate", "final_gate"],
)
def test_unexpected_nested_gate_field(field):
    payload = make_payload()
    payload[field]["unexpected"] = True

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


@pytest.mark.parametrize(
    "field",
    ["quality_gate", "availability_gate", "final_gate"],
)
def test_missing_nested_gate_field(field):
    payload = make_payload()
    del payload[field]["reason"]

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


def test_unexpected_observation_field():
    payload = make_payload()
    payload["observations"][0]["unexpected"] = True

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


def test_missing_observation_field():
    payload = make_payload()
    del payload["observations"][0]["fingerprint"]

    with pytest.raises(ValueError):
        deserialize_manifest(json.dumps(payload))


@pytest.mark.parametrize(
    "constant",
    ["NaN", "Infinity", "-Infinity"],
)
def test_nonfinite_json_constants(constant):
    serialized = serialize_manifest(make_manifest())

    corrupted = serialized.replace(
        '"provenance_error":null',
        '"provenance_error":' + constant,
    )

    assert corrupted != serialized

    with pytest.raises(ValueError):
        deserialize_manifest(corrupted)


def test_duplicate_nested_json_key():
    serialized = serialize_manifest(make_manifest())

    corrupted = serialized.replace(
        '"observation_id":1',
        '"observation_id":2,"observation_id":1',
        1,
    )

    assert corrupted != serialized

    with pytest.raises(ValueError):
        deserialize_manifest(corrupted)
