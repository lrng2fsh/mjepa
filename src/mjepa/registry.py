"""Local SQLite research registry with migrations, approvals and atomic pointers (M12)."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import config_raw
from .exceptions import ConfigError, GateError, ValidationError
from .provenance import canonical_json_sha256, sha256_file
from .types import LoadedConfig

SCHEMA_VERSION = 1
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_STATUSES = (
    "DRAFT",
    "REGISTERED",
    "RUNNING",
    "COMPLETE",
    "FAILED",
    "NEGATIVE",
    "REVIEWED",
    "APPROVED_RESEARCH",
    "SHADOW",
    "RETIRED",
)
ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "DRAFT": frozenset({"REGISTERED", "RETIRED"}),
    "REGISTERED": frozenset({"RUNNING", "RETIRED"}),
    "RUNNING": frozenset({"COMPLETE", "FAILED", "NEGATIVE", "RETIRED"}),
    "COMPLETE": frozenset({"REVIEWED", "NEGATIVE", "RETIRED"}),
    "FAILED": frozenset({"RETIRED"}),
    "NEGATIVE": frozenset({"RETIRED"}),
    "REVIEWED": frozenset({"APPROVED_RESEARCH", "NEGATIVE", "RETIRED"}),
    "APPROVED_RESEARCH": frozenset({"SHADOW", "RETIRED"}),
    "SHADOW": frozenset({"RETIRED"}),
    "RETIRED": frozenset(),
}
REQUIRED_RUN_FIELDS = frozenset(
    {
        "schema_version",
        "run_id",
        "hypothesis_id",
        "status",
        "synthetic",
        "code_revision",
        "config_sha256",
        "feature_sha256",
        "dataset_sha256",
        "split_sha256",
        "environment_sha256",
        "rights_scope_id",
        "seed",
        "model_id",
        "started_at",
        "budget_usd",
        "cost_usd",
        "artifact_hashes",
    }
)
ALLOWED_RUN_FIELDS = REQUIRED_RUN_FIELDS | {
    "ended_at",
    "metrics_path",
    "review_path",
    "failure_reason",
}
SELF_REVIEW_ACTORS = frozenset(
    {"model", "agent", "assistant", "ai", "self", "auto", "system"}
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _validate_run_record(record: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValidationError("experiment manifest must be an object")
    keys = set(record)
    missing = REQUIRED_RUN_FIELDS - keys
    extra = keys - ALLOWED_RUN_FIELDS
    if missing:
        raise ValidationError(f"experiment manifest missing fields: {sorted(missing)}")
    if extra:
        raise ValidationError(f"experiment manifest unknown fields: {sorted(extra)}")
    if record["schema_version"] != "1.0":
        raise ValidationError("experiment schema_version must be '1.0'")
    for field in (
        "run_id",
        "hypothesis_id",
        "code_revision",
        "rights_scope_id",
    ):
        value = record[field]
        if not isinstance(value, str) or not value.strip():
            raise ValidationError(f"{field} must be a non-empty string")
    if record["status"] not in RUN_STATUSES:
        raise ValidationError("invalid experiment status")
    if not isinstance(record["synthetic"], bool):
        raise ValidationError("synthetic must be boolean")
    if not isinstance(record["model_id"], str):
        raise ValidationError("model_id must be a string")
    if isinstance(record["seed"], bool) or not isinstance(record["seed"], int):
        raise ValidationError("seed must be integer")
    for field in (
        "config_sha256",
        "feature_sha256",
        "dataset_sha256",
        "split_sha256",
        "environment_sha256",
    ):
        value = record[field]
        if not isinstance(value, str) or not HASH_RE.match(value):
            raise ValidationError(f"{field} must be a lowercase 64-hex hash")
    artifacts = record["artifact_hashes"]
    if not isinstance(artifacts, Mapping):
        raise ValidationError("artifact_hashes must be an object")
    for key, value in artifacts.items():
        if not isinstance(key, str) or not isinstance(value, str) or not HASH_RE.match(value):
            raise ValidationError("artifact_hashes entries must map string to 64-hex")
    for field in ("budget_usd", "cost_usd"):
        value = record[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"{field} must be a non-negative number")
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValidationError(f"{field} must be a non-negative finite number")
    for field in ("started_at", "ended_at"):
        value = record.get(field)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValidationError(f"{field} must be an ISO timestamp string or null")
        text = value.replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValidationError(f"invalid {field} timestamp") from exc
        if parsed.tzinfo is None:
            raise ValidationError(f"{field} must include timezone")
    return dict(record)


class Registry:
    """Durable append-only experiment registry."""

    def __init__(self, config: LoadedConfig) -> None:
        self.config = config
        self.root = config.artifact_dir / "registry"
        self.path = self.root / "registry.sqlite3"
        self.rights_path = config.root / "configs" / "data_rights.json"

    def connect(self) -> sqlite3.Connection:
        self.root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def migrate(self) -> dict[str, Any]:
        connection = self.connect()
        try:
            with connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS schema_migrations ("
                    "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
                )
                row = connection.execute(
                    "SELECT version FROM schema_migrations ORDER BY version DESC LIMIT 1"
                ).fetchone()
                current = int(row["version"]) if row is not None else 0
                if current > SCHEMA_VERSION:
                    raise ConfigError("registry database schema is newer than this code")
                if current < 1:
                    connection.executescript(
                        """
                        CREATE TABLE IF NOT EXISTS hypotheses (
                          hypothesis_id TEXT PRIMARY KEY,
                          title TEXT NOT NULL,
                          rationale TEXT NOT NULL,
                          falsification TEXT NOT NULL,
                          status TEXT NOT NULL,
                          canonical_hash TEXT NOT NULL UNIQUE,
                          created_by TEXT NOT NULL,
                          created_at TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS runs (
                          run_id TEXT PRIMARY KEY,
                          hypothesis_id TEXT NOT NULL,
                          status TEXT NOT NULL,
                          synthetic INTEGER NOT NULL,
                          code_revision TEXT NOT NULL,
                          config_sha256 TEXT NOT NULL,
                          feature_sha256 TEXT NOT NULL,
                          dataset_sha256 TEXT NOT NULL,
                          split_sha256 TEXT NOT NULL,
                          environment_sha256 TEXT NOT NULL,
                          rights_scope_id TEXT NOT NULL,
                          seed INTEGER NOT NULL,
                          model_id TEXT NOT NULL,
                          started_at TEXT NOT NULL,
                          ended_at TEXT,
                          budget_usd REAL NOT NULL,
                          cost_usd REAL NOT NULL,
                          artifact_hashes_json TEXT NOT NULL,
                          metrics_path TEXT,
                          review_path TEXT,
                          failure_reason TEXT,
                          created_by TEXT NOT NULL,
                          created_at TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS artifacts (
                          artifact_hash TEXT PRIMARY KEY,
                          artifact_key TEXT NOT NULL,
                          path TEXT NOT NULL,
                          kind TEXT NOT NULL,
                          rights_scope_id TEXT NOT NULL,
                          created_at TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS approvals (
                          approval_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          subject_type TEXT NOT NULL,
                          subject_id TEXT NOT NULL,
                          gate TEXT NOT NULL,
                          decision TEXT NOT NULL,
                          reviewer TEXT NOT NULL,
                          reason TEXT NOT NULL,
                          manifest_hash TEXT NOT NULL,
                          created_at TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS events (
                          event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          entity_type TEXT NOT NULL,
                          entity_id TEXT NOT NULL,
                          event_type TEXT NOT NULL,
                          actor TEXT NOT NULL,
                          timestamp TEXT NOT NULL,
                          reason TEXT NOT NULL,
                          manifest_hash TEXT NOT NULL,
                          payload_json TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS champion_pointers (
                          pointer_name TEXT PRIMARY KEY,
                          model_id TEXT NOT NULL,
                          run_id TEXT NOT NULL,
                          version_hash TEXT NOT NULL,
                          rights_scope_id TEXT NOT NULL,
                          updated_at TEXT NOT NULL,
                          updated_by TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS champion_history (
                          history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                          pointer_name TEXT NOT NULL,
                          model_id TEXT NOT NULL,
                          run_id TEXT NOT NULL,
                          version_hash TEXT NOT NULL,
                          rights_scope_id TEXT NOT NULL,
                          replaced_at TEXT NOT NULL,
                          replaced_by TEXT NOT NULL
                        );
                        """
                    )
                    connection.execute(
                        "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                        (1, _now()),
                    )
                self._event(
                    connection,
                    entity_type="registry",
                    entity_id="schema",
                    event_type="MIGRATED",
                    actor="cli",
                    reason="initialize or verify schema",
                    manifest_hash=canonical_json_sha256(
                        {"schema_version": SCHEMA_VERSION, "config": self.config.sha256}
                    ),
                    payload={"version": SCHEMA_VERSION, "current": current},
                )
            return {
                "status": "initialized",
                "schema_version": SCHEMA_VERSION,
                "previous_version": current,
                "registry_path": str(self.path),
            }
        finally:
            connection.close()

    def _event(
        self,
        connection: sqlite3.Connection,
        *,
        entity_type: str,
        entity_id: str,
        event_type: str,
        actor: str,
        reason: str,
        manifest_hash: str,
        payload: Mapping[str, Any],
    ) -> None:
        connection.execute(
            "INSERT INTO events(entity_type, entity_id, event_type, actor, timestamp, "
            "reason, manifest_hash, payload_json) VALUES (?,?,?,?,?,?,?,?)",
            (
                entity_type,
                entity_id,
                event_type,
                actor,
                _now(),
                reason,
                manifest_hash,
                json.dumps(dict(payload), sort_keys=True, separators=(",", ":")),
            ),
        )

    def propose_hypothesis(
        self,
        hypothesis_id: str,
        *,
        title: str,
        rationale: str,
        falsification: str,
        created_by: str,
    ) -> dict[str, Any]:
        if not hypothesis_id.strip() or not title.strip():
            raise ValidationError("hypothesis_id and title are required")
        if created_by.strip().lower() in SELF_REVIEW_ACTORS:
            raise GateError("model/agent cannot propose hypotheses autonomously")
        descriptor = {
            "hypothesis_id": hypothesis_id,
            "title": title,
            "rationale": rationale,
            "falsification": falsification,
        }
        canonical = canonical_json_sha256(descriptor)
        connection = self.connect()
        try:
            with connection:
                duplicate = connection.execute(
                    "SELECT hypothesis_id FROM hypotheses "
                    "WHERE canonical_hash = ? OR hypothesis_id = ?",
                    (canonical, hypothesis_id),
                ).fetchone()
                if duplicate is not None:
                    raise ConfigError("duplicate hypothesis hash or id")
                connection.execute(
                    "INSERT INTO hypotheses(hypothesis_id,title,rationale,falsification,status,"
                    "canonical_hash,created_by,created_at) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        hypothesis_id,
                        title,
                        rationale,
                        falsification,
                        "DRAFT",
                        canonical,
                        created_by,
                        _now(),
                    ),
                )
                self._event(
                    connection,
                    entity_type="hypothesis",
                    entity_id=hypothesis_id,
                    event_type="PROPOSED",
                    actor=created_by,
                    reason="hypothesis proposal",
                    manifest_hash=canonical,
                    payload=descriptor,
                )
            return {
                "status": "proposed",
                "hypothesis_id": hypothesis_id,
                "canonical_hash": canonical,
            }
        finally:
            connection.close()

    def register_run(
        self, record: Mapping[str, Any], *, created_by: str, initial_event: str = "REGISTERED"
    ) -> dict[str, Any]:
        payload = _validate_run_record(record)
        if payload["status"] not in {"DRAFT", "REGISTERED"}:
            raise ValidationError("new registry runs must start in DRAFT or REGISTERED status")
        if created_by.strip().lower() in SELF_REVIEW_ACTORS:
            raise GateError("model/agent cannot register experiments autonomously")
        run_id = str(payload["run_id"])
        canonical = canonical_json_sha256(payload)
        connection = self.connect()
        try:
            with connection:
                if connection.execute(
                    "SELECT run_id FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone() is not None:
                    raise ConfigError(f"duplicate run_id: {run_id}")
                duplicate_manifest = connection.execute(
                    "SELECT entity_id FROM events WHERE entity_type='run' "
                    "AND event_type='REGISTERED' AND manifest_hash = ?",
                    (canonical,),
                ).fetchone()
                if duplicate_manifest is not None:
                    raise ConfigError("duplicate experiment manifest hash")
                connection.execute(
                    "INSERT INTO runs(run_id,hypothesis_id,status,synthetic,code_revision,"
                    "config_sha256,feature_sha256,dataset_sha256,split_sha256,"
                    "environment_sha256,rights_scope_id,seed,model_id,started_at,ended_at,"
                    "budget_usd,cost_usd,artifact_hashes_json,metrics_path,review_path,"
                    "failure_reason,created_by,created_at) VALUES "
                    "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id,
                        str(payload["hypothesis_id"]),
                        str(payload["status"]),
                        int(bool(payload["synthetic"])),
                        str(payload["code_revision"]),
                        str(payload["config_sha256"]),
                        str(payload["feature_sha256"]),
                        str(payload["dataset_sha256"]),
                        str(payload["split_sha256"]),
                        str(payload["environment_sha256"]),
                        str(payload["rights_scope_id"]),
                        int(payload["seed"]),
                        str(payload["model_id"]),
                        str(payload["started_at"]),
                        payload.get("ended_at"),
                        float(payload["budget_usd"]),
                        float(payload["cost_usd"]),
                        json.dumps(payload["artifact_hashes"], sort_keys=True),
                        payload.get("metrics_path"),
                        payload.get("review_path"),
                        payload.get("failure_reason"),
                        created_by,
                        _now(),
                    ),
                )
                self._event(
                    connection,
                    entity_type="run",
                    entity_id=run_id,
                    event_type=initial_event,
                    actor=created_by,
                    reason="registered experiment manifest",
                    manifest_hash=canonical,
                    payload=payload,
                )
            return {
                "status": "registered",
                "run_id": run_id,
                "manifest_hash": canonical,
                "event": initial_event,
            }
        finally:
            connection.close()

    def transition_run(
        self,
        run_id: str,
        new_status: str,
        *,
        actor: str,
        reason: str,
        manifest_hash: str | None = None,
    ) -> dict[str, Any]:
        if new_status not in RUN_STATUSES:
            raise ValidationError(f"invalid status: {new_status}")
        if actor.strip().lower() in SELF_REVIEW_ACTORS:
            raise GateError("model/agent cannot transition registry status autonomously")
        connection = self.connect()
        try:
            with connection:
                row = connection.execute(
                    "SELECT * FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if row is None:
                    raise ConfigError(f"unknown run_id: {run_id}")
                current = str(row["status"])
                if new_status not in ALLOWED_TRANSITIONS[current]:
                    raise ConfigError(
                        f"invalid transition {current} -> {new_status}"
                    )
                if new_status in {"REVIEWED", "APPROVED_RESEARCH", "SHADOW"}:
                    if actor == str(row["created_by"]):
                        raise GateError("proposer cannot self-review or self-promote")
                    required_gate = {
                        "REVIEWED": "INDEPENDENT_REVIEW",
                        "APPROVED_RESEARCH": "APPROVED_RESEARCH",
                        "SHADOW": "SHADOW",
                    }[new_status]
                    approval = connection.execute(
                        "SELECT approval_id FROM approvals WHERE subject_type = 'run' "
                        "AND subject_id = ? AND gate = ? "
                        "AND decision = 'APPROVE' AND reviewer != ? LIMIT 1",
                        (run_id, required_gate, row["created_by"]),
                    ).fetchone()
                    if new_status != "REVIEWED" and approval is None:
                        raise GateError(
                            f"{new_status} requires independent approval gate {required_gate}"
                        )
                    if new_status == "REVIEWED" and approval is None and actor not in {
                        "reviewer",
                        "operator",
                    }:
                        raise GateError("independent review approval required")
                update_hash = manifest_hash or canonical_json_sha256(
                    {"run_id": run_id, "status": new_status, "reason": reason}
                )
                ended_at = (
                    _now()
                    if new_status in {"COMPLETE", "FAILED", "NEGATIVE", "RETIRED"}
                    else None
                )
                if ended_at is not None:
                    connection.execute(
                        "UPDATE runs SET status = ?, ended_at = "
                        "COALESCE(ended_at, ?) WHERE run_id = ?",
                        (new_status, ended_at, run_id),
                    )
                else:
                    connection.execute(
                        "UPDATE runs SET status = ? WHERE run_id = ?",
                        (new_status, run_id),
                    )
                self._event(
                    connection,
                    entity_type="run",
                    entity_id=run_id,
                    event_type="STATUS_CHANGED",
                    actor=actor,
                    reason=reason,
                    manifest_hash=update_hash,
                    payload={"from": current, "to": new_status},
                )
            return {
                "status": "transitioned",
                "run_id": run_id,
                "from": current,
                "to": new_status,
            }
        finally:
            connection.close()

    def record_approval(
        self,
        *,
        subject_type: str,
        subject_id: str,
        gate: str,
        decision: str,
        reviewer: str,
        reason: str,
        manifest_hash: str,
    ) -> dict[str, Any]:
        if decision not in {"APPROVE", "REJECT", "BLOCK", "DEFER"}:
            raise ValidationError("invalid approval decision")
        if reviewer.strip().lower() in SELF_REVIEW_ACTORS:
            raise GateError("model/agent cannot self-approve")
        if not HASH_RE.match(manifest_hash):
            raise ValidationError("manifest_hash must be 64-hex")
        connection = self.connect()
        try:
            with connection:
                if subject_type == "run":
                    subject = connection.execute(
                        "SELECT created_by FROM runs WHERE run_id = ?", (subject_id,)
                    ).fetchone()
                    if subject is None:
                        raise ConfigError(f"unknown run_id: {subject_id}")
                    if reviewer == str(subject["created_by"]):
                        raise GateError("proposer cannot approve own run")
                cursor = connection.execute(
                    "INSERT INTO approvals(subject_type,subject_id,gate,decision,reviewer,"
                    "reason,manifest_hash,created_at) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        subject_type,
                        subject_id,
                        gate,
                        decision,
                        reviewer,
                        reason,
                        manifest_hash,
                        _now(),
                    ),
                )
                approval_id = int(cursor.lastrowid or 0)
                self._event(
                    connection,
                    entity_type="approval",
                    entity_id=str(approval_id),
                    event_type="APPROVAL_RECORDED",
                    actor=reviewer,
                    reason=reason,
                    manifest_hash=manifest_hash,
                    payload={
                        "subject_type": subject_type,
                        "subject_id": subject_id,
                        "gate": gate,
                        "decision": decision,
                    },
                )
            return {
                "status": "recorded",
                "approval_id": approval_id,
                "subject_id": subject_id,
                "gate": gate,
                "decision": decision,
            }
        finally:
            connection.close()

    def register_artifact(
        self,
        run_id: str,
        *,
        artifact_key: str,
        path: str | Path,
        kind: str,
        rights_scope_id: str,
    ) -> dict[str, Any]:
        artifact_path = Path(path)
        if not artifact_path.is_file():
            raise ConfigError(f"artifact file missing: {artifact_path}")
        digest = sha256_file(artifact_path)
        connection = self.connect()
        try:
            with connection:
                run = connection.execute(
                    "SELECT artifact_hashes_json, created_by FROM runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if run is None:
                    raise ConfigError(f"unknown run_id: {run_id}")
                hashes = json.loads(run["artifact_hashes_json"])
                if artifact_key in hashes and hashes[artifact_key] != digest:
                    raise ConfigError("cannot edit completed run artifact hash")
                hashes[artifact_key] = digest
                connection.execute(
                    "UPDATE runs SET artifact_hashes_json = ? WHERE run_id = ?",
                    (json.dumps(hashes, sort_keys=True), run_id),
                )
                existing = connection.execute(
                    "SELECT path FROM artifacts WHERE artifact_hash = ?", (digest,)
                ).fetchone()
                if existing is not None and str(existing["path"]) != str(artifact_path):
                    raise ConfigError("artifact hash collision with different path")
                if existing is None:
                    connection.execute(
                        "INSERT INTO artifacts(artifact_hash,artifact_key,path,kind,"
                        "rights_scope_id,created_at) VALUES (?,?,?,?,?,?)",
                        (
                            digest,
                            artifact_key,
                            str(artifact_path),
                            kind,
                            rights_scope_id,
                            _now(),
                        ),
                    )
                self._event(
                    connection,
                    entity_type="artifact",
                    entity_id=artifact_key,
                    event_type="ARTIFACT_REGISTERED",
                    actor="cli",
                    reason="verify and register artifact checksum",
                    manifest_hash=digest,
                    payload={
                        "run_id": run_id,
                        "path": str(artifact_path),
                        "kind": kind,
                    },
                )
            return {
                "status": "registered",
                "artifact_key": artifact_key,
                "artifact_hash": digest,
                "path": str(artifact_path),
            }
        finally:
            connection.close()

    def list_state(self) -> dict[str, Any]:
        connection = self.connect()
        try:
            runs = [
                dict(row)
                for row in connection.execute(
                    "SELECT run_id,hypothesis_id,status,synthetic,model_id,rights_scope_id,"
                    "created_by,created_at FROM runs ORDER BY created_at, run_id"
                ).fetchall()
            ]
            hypotheses = [
                dict(row)
                for row in connection.execute(
                    "SELECT hypothesis_id,title,status,canonical_hash,created_at "
                    "FROM hypotheses ORDER BY created_at, hypothesis_id"
                ).fetchall()
            ]
            pointers = [
                dict(row)
                for row in connection.execute(
                    "SELECT pointer_name,model_id,run_id,version_hash,rights_scope_id,"
                    "updated_at,updated_by FROM champion_pointers ORDER BY pointer_name"
                ).fetchall()
            ]
            events = int(
                connection.execute("SELECT COUNT(*) AS count FROM events").fetchone()[
                    "count"
                ]
            )
            failed = int(
                connection.execute(
                    "SELECT COUNT(*) AS count FROM runs WHERE status IN ('FAILED','NEGATIVE')"
                ).fetchone()["count"]
            )
            return {
                "status": "ok",
                "registry_path": str(self.path),
                "schema_version": SCHEMA_VERSION,
                "runs": runs,
                "hypotheses": hypotheses,
                "champion_pointers": pointers,
                "event_count": events,
                "run_count": len(runs),
                "failed_trial_count": failed,
            }
        finally:
            connection.close()

    def _rights_allowed(self, rights_scope_id: str) -> bool:
        if rights_scope_id == "synthetic-local":
            return True
        if not self.rights_path.is_file():
            return False
        try:
            payload = json.loads(self.rights_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(payload, Mapping):
            return False
        if payload.get("scope_id") != rights_scope_id:
            return False
        if payload.get("status") not in {"APPROVED", "ACTIVE", "RIGHTS_APPROVED"}:
            return False
        permissions = payload.get("permissions")
        if not isinstance(permissions, Mapping):
            return False
        if not bool(permissions.get("real_data", False)):
            return False
        expires_at = payload.get("expires_at")
        if expires_at is not None:
            if not isinstance(expires_at, str):
                return False
            try:
                expiry = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            except ValueError:
                return False
            if expiry.tzinfo is None:
                return False
            if expiry <= datetime.now(UTC):
                return False
        return True

    def promote(
        self,
        run_id: str,
        *,
        pointer_name: str = "champion",
        actor: str,
        reason: str,
    ) -> dict[str, Any]:
        if actor.strip().lower() in SELF_REVIEW_ACTORS:
            raise GateError("model/agent cannot promote models")
        connection = self.connect()
        try:
            with connection:
                run = connection.execute(
                    "SELECT * FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if run is None:
                    raise ConfigError(f"unknown run_id: {run_id}")
                if str(run["status"]) != "APPROVED_RESEARCH":
                    raise GateError("run must be APPROVED_RESEARCH before promotion")
                if actor == str(run["created_by"]):
                    raise GateError("proposer cannot self-promote")
                approval = connection.execute(
                    "SELECT approval_id FROM approvals WHERE subject_type = 'run' "
                    "AND subject_id = ? "
                    "AND gate = 'APPROVED_RESEARCH' AND decision = 'APPROVE' "
                    "AND reviewer != ? LIMIT 1",
                    (run_id, run["created_by"]),
                ).fetchone()
                if approval is None:
                    raise GateError("independent APPROVED_RESEARCH approval required")
                rights_scope = str(run["rights_scope_id"])
                if not self._rights_allowed(rights_scope):
                    raise GateError("rights expired or denied for promotion")
                artifact_hashes = json.loads(run["artifact_hashes_json"])
                if not artifact_hashes:
                    raise ConfigError("run has no verified artifacts to promote")
                for artifact_hash in artifact_hashes.values():
                    artifact = connection.execute(
                        "SELECT path FROM artifacts WHERE artifact_hash = ?",
                        (artifact_hash,),
                    ).fetchone()
                    if artifact is None:
                        raise ConfigError("run artifact checksum not registered")
                    path = Path(str(artifact["path"]))
                    if not path.is_file() or sha256_file(path) != artifact_hash:
                        raise ConfigError("artifact checksum verification failed")
                model_id = str(run["model_id"])
                version_hash = canonical_json_sha256(
                    {"run_id": run_id, "model_id": model_id, "artifacts": artifact_hashes}
                )
                previous = connection.execute(
                    "SELECT * FROM champion_pointers WHERE pointer_name = ?",
                    (pointer_name,),
                ).fetchone()
                if previous is not None:
                    connection.execute(
                        "INSERT INTO champion_history(pointer_name,model_id,run_id,"
                        "version_hash,rights_scope_id,replaced_at,replaced_by) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (
                            pointer_name,
                            previous["model_id"],
                            previous["run_id"],
                            previous["version_hash"],
                            previous["rights_scope_id"],
                            _now(),
                            actor,
                        ),
                    )
                connection.execute(
                    "INSERT INTO champion_pointers(pointer_name,model_id,run_id,version_hash,"
                    "rights_scope_id,updated_at,updated_by) VALUES (?,?,?,?,?,?,?) "
                    "ON CONFLICT(pointer_name) DO UPDATE SET model_id=excluded.model_id,"
                    "run_id=excluded.run_id,version_hash=excluded.version_hash,"
                    "rights_scope_id=excluded.rights_scope_id,updated_at=excluded.updated_at,"
                    "updated_by=excluded.updated_by",
                    (
                        pointer_name,
                        model_id,
                        run_id,
                        version_hash,
                        rights_scope,
                        _now(),
                        actor,
                    ),
                )
                self._event(
                    connection,
                    entity_type="pointer",
                    entity_id=pointer_name,
                    event_type="PROMOTED",
                    actor=actor,
                    reason=reason,
                    manifest_hash=version_hash,
                    payload={
                        "run_id": run_id,
                        "model_id": model_id,
                        "previous_run_id": previous["run_id"] if previous else None,
                    },
                )
            return {
                "status": "promoted",
                "pointer_name": pointer_name,
                "model_id": model_id,
                "run_id": run_id,
                "version_hash": version_hash,
                "previous_run_id": previous["run_id"] if previous else None,
            }
        finally:
            connection.close()

    def rollback(
        self,
        *,
        pointer_name: str = "champion",
        actor: str,
        reason: str,
    ) -> dict[str, Any]:
        if actor.strip().lower() in SELF_REVIEW_ACTORS:
            raise GateError("model/agent cannot rollback models")
        connection = self.connect()
        try:
            with connection:
                history = connection.execute(
                    "SELECT * FROM champion_history WHERE pointer_name = ? "
                    "ORDER BY history_id DESC LIMIT 1",
                    (pointer_name,),
                ).fetchone()
                if history is None:
                    raise ConfigError("no previous champion pointer to restore")
                current = connection.execute(
                    "SELECT * FROM champion_pointers WHERE pointer_name = ?",
                    (pointer_name,),
                ).fetchone()
                connection.execute(
                    "UPDATE champion_pointers SET model_id=?, run_id=?, version_hash=?, "
                    "rights_scope_id=?, updated_at=?, updated_by=? WHERE pointer_name=?",
                    (
                        history["model_id"],
                        history["run_id"],
                        history["version_hash"],
                        history["rights_scope_id"],
                        _now(),
                        actor,
                        pointer_name,
                    ),
                )
                connection.execute(
                    "DELETE FROM champion_history WHERE history_id = ?",
                    (history["history_id"],),
                )
                self._event(
                    connection,
                    entity_type="pointer",
                    entity_id=pointer_name,
                    event_type="ROLLED_BACK",
                    actor=actor,
                    reason=reason,
                    manifest_hash=str(history["version_hash"]),
                    payload={
                        "restored_run_id": history["run_id"],
                        "replaced_run_id": current["run_id"] if current else None,
                    },
                )
            return {
                "status": "rolled_back",
                "pointer_name": pointer_name,
                "model_id": history["model_id"],
                "run_id": history["run_id"],
                "version_hash": history["version_hash"],
            }
        finally:
            connection.close()

    def load_pointer(self, pointer_name: str = "champion") -> dict[str, Any]:
        connection = self.connect()
        try:
            pointer = connection.execute(
                "SELECT * FROM champion_pointers WHERE pointer_name = ?",
                (pointer_name,),
            ).fetchone()
            if pointer is None:
                raise ConfigError(f"pointer not found: {pointer_name}")
            if not self._rights_allowed(str(pointer["rights_scope_id"])):
                raise GateError("rights expired or denied; pointer load disabled")
            run = connection.execute(
                "SELECT artifact_hashes_json FROM runs WHERE run_id = ?",
                (pointer["run_id"],),
            ).fetchone()
            artifact_hashes = (
                json.loads(run["artifact_hashes_json"]) if run is not None else {}
            )
            for artifact_hash in artifact_hashes.values():
                artifact = connection.execute(
                    "SELECT path FROM artifacts WHERE artifact_hash = ?",
                    (artifact_hash,),
                ).fetchone()
                if artifact is None:
                    raise ConfigError("pointer artifact missing from registry")
                path = Path(str(artifact["path"]))
                if not path.is_file() or sha256_file(path) != artifact_hash:
                    raise ConfigError("pointer artifact checksum verification failed")
            return {
                "status": "loaded",
                "pointer_name": pointer_name,
                "model_id": pointer["model_id"],
                "run_id": pointer["run_id"],
                "version_hash": pointer["version_hash"],
                "rights_scope_id": pointer["rights_scope_id"],
                "updated_at": pointer["updated_at"],
                "updated_by": pointer["updated_by"],
                "artifact_hashes": artifact_hashes,
            }
        finally:
            connection.close()


def init_registry(config: LoadedConfig) -> dict[str, Any]:
    return Registry(config).migrate()


def registry_list(config: LoadedConfig) -> dict[str, Any]:
    registry = Registry(config)
    registry.migrate()
    return registry.list_state()


def build_research_queue(config: LoadedConfig, *, dry_run: bool = True) -> dict[str, Any]:
    if not dry_run:
        raise GateError("research queue mutations require review workflow approval")
    raw = config_raw(config)
    train = raw["train"]
    assert isinstance(train, Mapping)
    queue = {
        "schema_version": "1.0",
        "dry_run": True,
        "writes": False,
        "core_trial_cap": int(train.get("core_trial_cap", 12)),
        "active_hypothesis_limit": 1,
        "items": [
            {
                "hypothesis_id": "H1",
                "status": "PROPOSED",
                "priority": 1,
                "primary_family": True,
                "requires_approval": True,
            },
            {
                "hypothesis_id": "H3",
                "status": "PROPOSED",
                "priority": 2,
                "primary_family": True,
                "depends_on": "H1 sequential gate",
                "requires_approval": True,
            },
            {
                "hypothesis_id": "H2",
                "status": "EXPLORATORY",
                "priority": 3,
                "primary_family": False,
                "requires_approval": True,
            },
        ],
        "real_data_blocked": True,
        "scientific_pass": False,
        "notes": [
            "plan-only queue; no hypothesis is approved or launched by the model",
            "independent reviewer/operator approval and rights/G0 remain required",
        ],
    }
    return queue


def validate_experiment_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return _validate_run_record(record)


__all__ = [
    "ALLOWED_TRANSITIONS",
    "RUN_STATUSES",
    "Registry",
    "SCHEMA_VERSION",
    "build_research_queue",
    "init_registry",
    "registry_list",
    "validate_experiment_record",
]
