"""Deterministic serialization of research evidence manifests."""

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from enum import Enum

import re

from app.evidence.manifest import (
    MANIFEST_SCHEMA_VERSION,
    ResearchEvidenceManifest,
    ObservationFingerprint,
)
from app.evidence.fingerprint import FINGERPRINT_SCHEMA_VERSION
from app.evidence.availability_gate import (
    ResearchPolicy,
    AvailabilityGateResult,
)
from app.evidence.quality_gate import (
    EvidenceDecision,
    EvidenceGateResult,
)


def _normalise(value):
    """Convert manifest values into canonical JSON data."""

    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "Manifest timestamps must be timezone-aware."
            )

        return value.astimezone(timezone.utc).isoformat(
            timespec="microseconds"
        )

    if isinstance(value, Enum):
        return _normalise(value.value)

    if isinstance(value, dict):
        return {
            key: _normalise(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]

    if isinstance(value, float) and value == 0.0:
        return 0.0

    return value


def serialize_manifest(
    manifest: ResearchEvidenceManifest,
) -> str:
    """Serialize the complete manifest into deterministic JSON."""

    if not isinstance(manifest, ResearchEvidenceManifest):
        raise TypeError(
            "manifest must be a ResearchEvidenceManifest"
        )

    payload = _normalise(asdict(manifest))

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def fingerprint_manifest(
    manifest: ResearchEvidenceManifest,
) -> str:
    """Identify the complete serialized research assessment.

    A fingerprint establishes content identity, not authenticity
    or independent verification of the recorded decisions.
    """

    canonical = serialize_manifest(manifest)

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()

def _unique_object(pairs):
    """Reject duplicate JSON object keys."""

    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")

        result[key] = value

    return result


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _require_fields(value, fields, name):
    """Require an object with exactly the expected fields."""

    if type(value) is not dict:
        raise ValueError(f"{name} must be an object.")

    if set(value) != set(fields):
        raise ValueError(f"Invalid fields in {name}.")

    return value


def _require_text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be nonempty text.")

    return value


def _require_bool(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean.")

    return value


def _restore_cutoff(value):
    value = _require_text(value, "as_of")

    try:
        cutoff = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("Invalid research cutoff.") from exc

    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError("Research cutoff must be timezone-aware.")

    cutoff = cutoff.astimezone(timezone.utc)

    if value != cutoff.isoformat(timespec="microseconds"):
        raise ValueError("Research cutoff must use canonical UTC.")

    return cutoff


def _restore_quality_gate(value, name):
    value = _require_fields(
        value,
        ("decision", "reason", "approved_for_research"),
        name,
    )

    decision = EvidenceDecision(
        _require_text(value["decision"], f"{name}.decision")
    )

    approved = _require_bool(
        value["approved_for_research"],
        f"{name}.approved_for_research",
    )

    if approved != (decision == EvidenceDecision.ALLOW):
        raise ValueError(f"Contradictory decision in {name}.")

    return EvidenceGateResult(
        decision=decision,
        reason=_require_text(value["reason"], f"{name}.reason"),
        approved_for_research=approved,
    )


def _restore_availability_gate(value):
    value = _require_fields(
        value,
        (
            "policy",
            "approved_for_research",
            "reason",
            "limitations",
        ),
        "availability_gate",
    )

    limitations = value["limitations"]

    if type(limitations) is not list:
        raise ValueError("Availability limitations must be an array.")

    return AvailabilityGateResult(
        policy=ResearchPolicy(
            _require_text(value["policy"], "availability policy")
        ),
        approved_for_research=_require_bool(
            value["approved_for_research"],
            "availability approval",
        ),
        reason=_require_text(
            value["reason"],
            "availability reason",
        ),
        limitations=tuple(
            _require_text(item, "availability limitation")
            for item in limitations
        ),
    )


def _restore_observations(value):
    if type(value) is not list:
        raise ValueError("Observations must be an array.")

    entries = []

    for item in value:
        item = _require_fields(
            item,
            ("observation_id", "fingerprint"),
            "observation",
        )

        observation_id = item["observation_id"]
        fingerprint = item["fingerprint"]

        if type(observation_id) is not int or observation_id <= 0:
            raise ValueError("Invalid observation identity.")

        if (
            type(fingerprint) is not str
            or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None
        ):
            raise ValueError("Invalid observation fingerprint.")

        entries.append(
            ObservationFingerprint(
                observation_id=observation_id,
                fingerprint=fingerprint,
            )
        )

    return tuple(entries)


def deserialize_manifest(payload: str) -> ResearchEvidenceManifest:
    """Restore a supported research manifest from validated JSON.

    Structural consistency does not establish independent
    authentication or authorize the underlying market data.
    """

    if type(payload) is not str:
        raise TypeError("Manifest payload must be a string.")

    data = json.loads(
        payload,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )

    data = _require_fields(
        data,
        (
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
        ),
        "manifest",
    )

    if data["schema_version"] != MANIFEST_SCHEMA_VERSION:
        raise ValueError("Unsupported manifest schema version.")

    if data["fingerprint_schema_version"] != FINGERPRINT_SCHEMA_VERSION:
        raise ValueError("Unsupported fingerprint schema version.")

    symbol = _require_text(data["symbol"], "symbol")

    if symbol != symbol.upper():
        raise ValueError("Research symbol must be uppercase.")

    policy = ResearchPolicy(
        _require_text(data["policy"], "research policy")
    )

    cutoff = _restore_cutoff(data["as_of"])
    observations = _restore_observations(data["observations"])

    quality_gate = _restore_quality_gate(
        data["quality_gate"],
        "quality_gate",
    )

    availability_gate = _restore_availability_gate(
        data["availability_gate"]
    )

    final_gate = _restore_quality_gate(
        data["final_gate"],
        "final_gate",
    )

    provenance_error = data["provenance_error"]

    if provenance_error is not None:
        provenance_error = _require_text(
            provenance_error,
            "provenance_error",
        )

    if policy != availability_gate.policy:
        raise ValueError("Research policies disagree.")

    if final_gate.approved_for_research:
        if (
            not quality_gate.approved_for_research
            or not availability_gate.approved_for_research
            or provenance_error is not None
            or not observations
        ):
            raise ValueError(
                "Research approval contradicts recorded assessments."
            )

        identities = {
            entry.observation_id
            for entry in observations
        }

        if len(identities) != len(observations):
            raise ValueError(
                "Approved manifest contains duplicate observations."
            )

    return ResearchEvidenceManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        fingerprint_schema_version=FINGERPRINT_SCHEMA_VERSION,
        symbol=symbol,
        as_of=cutoff,
        policy=policy,
        observations=observations,
        quality_gate=quality_gate,
        availability_gate=availability_gate,
        provenance_error=provenance_error,
        final_gate=final_gate,
    )
