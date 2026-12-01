"""Persistent, append-only storage for research assessments."""

import hashlib
import hmac
import sqlite3

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.evidence.manifest import ResearchEvidenceManifest
from app.evidence.manifest_codec import (
    serialize_manifest,
    deserialize_manifest,
    fingerprint_manifest,
)


class AuditIntegrityError(ValueError):
    """A stored research assessment failed integrity validation."""


@dataclass(frozen=True)
class AuditRecord:
    """A recorded research assessment and its content identity."""

    id: int
    recorded_at: datetime
    manifest_hash: str
    manifest: ResearchEvidenceManifest


class AuditStore:
    """Append and retrieve research assessments using SQLite.

    Content fingerprints detect inconsistencies but do not establish
    independent authentication or protection against deliberate rewriting.
    """

    def __init__(self, path="research_data/market.sqlite"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        return sqlite3.connect(self.path)

    def _initialize(self):
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS research_manifests (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        recorded_at TEXT NOT NULL,
                        manifest_hash TEXT NOT NULL,
                        manifest_json TEXT NOT NULL
                    )
                """)

    def save_manifest(
        self,
        manifest: ResearchEvidenceManifest,
    ) -> AuditRecord:
        """Append a validated assessment without replacing prior events."""

        payload = serialize_manifest(manifest)
        restored = deserialize_manifest(payload)

        if serialize_manifest(restored) != payload:
            raise AuditIntegrityError(
                "Manifest failed canonical round-trip validation."
            )

        manifest_hash = fingerprint_manifest(restored)

        recorded_at = datetime.now(timezone.utc)

        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute("""
                    INSERT INTO research_manifests (
                        recorded_at,
                        manifest_hash,
                        manifest_json
                    ) VALUES (?, ?, ?)
                """, (
                    recorded_at.isoformat(timespec="microseconds"),
                    manifest_hash,
                    payload,
                ))

                record_id = cursor.lastrowid

        return AuditRecord(
            id=record_id,
            recorded_at=recorded_at,
            manifest_hash=manifest_hash,
            manifest=restored,
        )

    def count_manifests(self) -> int:
        """Count all recorded research assessment events."""

        with closing(self._connect()) as connection:
            result = connection.execute(
                "SELECT COUNT(*) FROM research_manifests"
            ).fetchone()

        return result[0]

    def load_manifest(
        self,
        record_id: int,
    ) -> AuditRecord | None:
        """Retrieve an assessment only after integrity validation."""

        if type(record_id) is not int or record_id <= 0:
            raise ValueError("Audit record identity must be a positive integer.")

        with closing(self._connect()) as connection:
            row = connection.execute("""
                SELECT id, recorded_at, manifest_hash, manifest_json
                FROM research_manifests
                WHERE id = ?
            """, (record_id,)).fetchone()

        if row is None:
            return None

        return self._restore_record(row)

    @staticmethod
    def _restore_record(row) -> AuditRecord:
        """Validate stored content before reconstructing an audit record."""

        record_id, timestamp, stored_hash, payload = row

        try:
            if type(payload) is not str or type(stored_hash) is not str:
                raise ValueError("Invalid stored manifest content.")

            actual_hash = hashlib.sha256(
                payload.encode("utf-8")
            ).hexdigest()

            if not hmac.compare_digest(actual_hash, stored_hash):
                raise ValueError("Manifest fingerprint mismatch.")

            manifest = deserialize_manifest(payload)

            if serialize_manifest(manifest) != payload:
                raise ValueError("Stored manifest is not canonical.")

            recorded_at = datetime.fromisoformat(timestamp)

            if recorded_at.tzinfo is None or recorded_at.utcoffset() is None:
                raise ValueError("Audit recording time must be timezone-aware.")

            recorded_at = recorded_at.astimezone(timezone.utc)

            if timestamp != recorded_at.isoformat(timespec="microseconds"):
                raise ValueError("Audit recording time must use canonical UTC.")

        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            raise AuditIntegrityError(
                f"Audit record {record_id} failed integrity validation: {exc}"
            ) from exc

        return AuditRecord(
            id=record_id,
            recorded_at=recorded_at,
            manifest_hash=stored_hash,
            manifest=manifest,
        )
