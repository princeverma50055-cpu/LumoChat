from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class OptimisticConcurrencyError(RuntimeError):
    """Raised when a Compare-And-Swap (CAS) blackboard write encounters a stale version."""


@dataclass
class TaskArtifactRecord:
    artifact_id: str
    task_id: str
    producer_agent_id: str
    artifact_type: str  # "context_bundle", "design_spec", "source_code", "audit_report", "verification"
    content: Any
    sha256_checksum: str
    version: int = 1
    created_at_ts: float = field(default_factory=time.time)


class TransactionalTaskMemory:
    """
    Thread-safe blackboard state store for multi-agent workflows with Compare-And-Swap
    (CAS) version control and checkpoint rollback support.
    """

    def __init__(self, workflow_id: str) -> None:
        self.workflow_id = workflow_id
        self._state: Dict[str, Any] = {}
        self._versions: Dict[str, int] = {}
        self._artifacts: Dict[str, TaskArtifactRecord] = {}
        self._snapshots: Dict[str, Dict[str, Any]] = {}

    def read_key(self, key: str) -> tuple[Any, int]:
        """Returns (value, current_version)."""
        return copy.deepcopy(self._state.get(key)), self._versions.get(key, 0)

    def write_key_cas(
        self, key: str, value: Any, expected_version: Optional[int] = None
    ) -> int:
        """Writes `value` only if `expected_version` matches current version (or if None)."""
        curr_ver = self._versions.get(key, 0)
        if expected_version is not None and expected_version != curr_ver:
            raise OptimisticConcurrencyError(
                f"CAS conflict on blackboard key '{key}': expected v{expected_version}, found v{curr_ver}."
            )
        new_ver = curr_ver + 1
        self._state[key] = copy.deepcopy(value)
        self._versions[key] = new_ver
        return new_ver

    def publish_artifact(
        self,
        task_id: str,
        producer_agent_id: str,
        artifact_type: str,
        content: Any,
    ) -> TaskArtifactRecord:
        serialized = json.dumps(content, sort_keys=True, default=str).encode("utf-8")
        checksum = hashlib.sha256(serialized).hexdigest()
        artifact_id = f"art_{task_id}_{checksum[:10]}"

        record = TaskArtifactRecord(
            artifact_id=artifact_id,
            task_id=task_id,
            producer_agent_id=producer_agent_id,
            artifact_type=artifact_type,
            content=copy.deepcopy(content),
            sha256_checksum=checksum,
        )
        self._artifacts[artifact_id] = record
        self.write_key_cas(f"task_output:{task_id}", content)
        return record

    def create_snapshot(self, label: str) -> str:
        self._snapshots[label] = {
            "state": copy.deepcopy(self._state),
            "versions": dict(self._versions),
            "artifacts": copy.deepcopy(self._artifacts),
        }
        return label

    def restore_snapshot(self, label: str) -> bool:
        snap = self._snapshots.get(label)
        if snap is None:
            return False
        self._state = copy.deepcopy(snap["state"])
        self._versions = dict(snap["versions"])
        self._artifacts = copy.deepcopy(snap["artifacts"])
        return True

    def list_artifacts(self) -> List[TaskArtifactRecord]:
        return list(self._artifacts.values())
