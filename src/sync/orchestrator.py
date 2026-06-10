"""Backblaze B2 sync orchestrator for pipeline run artefacts.

Credentials are read from environment variables (or a .env file in the repo
root).  rclone is used as the transfer engine; if it is not installed or the
credentials are absent the orchestrator degrades gracefully to a no-op.

Required env vars
-----------------
B2_KEY_ID            Backblaze application key ID
B2_APPLICATION_KEY   Backblaze application key secret
B2_BUCKET            Bucket name (e.g. "shader-surrogates")

Optional env vars
-----------------
B2_REMOTE_NAME       rclone remote name  (default: "b2main")
B2_RUNS_PREFIX       Prefix inside bucket for run folders  (default: "runs")
B2_SUITES_PREFIX     Prefix inside bucket for suite folders (default: "suites")

Zero third-party dependencies — only stdlib.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Public exception
# ---------------------------------------------------------------------------


class SyncError(RuntimeError):
    """Raised by blocking download methods when rclone fails."""


# ---------------------------------------------------------------------------
# .env loader (no python-dotenv dependency)
# ---------------------------------------------------------------------------


def _load_dotenv(path: Path) -> None:
    """Load key=value pairs from *path* into os.environ (existing vars win)."""
    if not path.exists():
        return
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


# ---------------------------------------------------------------------------
# Remote run metadata
# ---------------------------------------------------------------------------


@dataclass
class RemoteRunMeta:
    run_id: str
    last_modified: datetime | None
    is_local: bool = False


@dataclass
class RemoteSuiteMeta:
    suite_id: str
    last_modified: datetime | None


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class RunSyncOrchestrator:
    """Upload and download pipeline run artefacts from a Backblaze B2 bucket.

    Use :meth:`try_create` to obtain an instance — it returns ``None`` and
    logs a message if rclone or the B2 credentials are unavailable, so callers
    never need to handle exceptions just to check availability.
    """

    def __init__(
        self,
        *,
        remote_name: str,
        bucket: str,
        runs_prefix: str,
        suites_prefix: str,
        key_id: str,
        app_key: str,
        output_root: Path,
    ) -> None:
        self._remote_name = remote_name
        self._bucket = bucket
        self._runs_prefix = runs_prefix
        self._suites_prefix = suites_prefix
        self._output_root = Path(output_root)
        self._rclone_env = self._build_rclone_env(remote_name, key_id, app_key)
        self._available: bool | None = None  # lazy-checked
        self._upload_threads: list[threading.Thread] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_rclone_env(
        remote_name: str, key_id: str, app_key: str
    ) -> dict[str, str]:
        prefix = f"RCLONE_CONFIG_{remote_name.upper()}_"
        return {
            **os.environ,
            f"{prefix}TYPE": "b2",
            f"{prefix}ACCOUNT": key_id,
            f"{prefix}KEY": app_key,
        }

    @property
    def _runs_remote(self) -> str:
        return f"{self._remote_name}:{self._bucket}/{self._runs_prefix}"

    @property
    def _suites_remote(self) -> str:
        return f"{self._remote_name}:{self._bucket}/{self._suites_prefix}"

    @property
    def _local_runs_dir(self) -> Path:
        return self._output_root / "runs"

    @property
    def _local_suites_dir(self) -> Path:
        return self._output_root / "suites"

    def _rclone(
        self, *args: str, timeout: int = 60, check: bool = False
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["rclone", *args],
            env=self._rclone_env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def _rclone_popen(self, *args: str) -> subprocess.Popen:
        return subprocess.Popen(
            ["rclone", *args],
            env=self._rclone_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def _parse_lsjson(self, output: str) -> list[dict[str, Any]]:
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            return []

    @staticmethod
    def _parse_modtime(modtime_str: str | None) -> datetime | None:
        if not modtime_str:
            return None
        for fmt in ("%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z"):
            try:
                return datetime.strptime(
                    modtime_str[:26] + modtime_str[26:].replace(":", ""), fmt
                )
            except ValueError:
                continue
        return None

    def _monitor_upload(
        self, proc: subprocess.Popen, status_file: Path, label: str
    ) -> None:
        """Wait for *proc* in a background thread; update *status_file* on exit."""

        def _wait() -> None:
            proc.wait()
            try:
                status = "done" if proc.returncode == 0 else "failed"
                status_file.write_text(
                    json.dumps(
                        {
                            "status": status,
                            "finished_at": datetime.now(timezone.utc).isoformat(),
                        }
                    ),
                    encoding="utf-8",
                )
            except OSError:
                pass

        t = threading.Thread(target=_wait, daemon=False, name=f"sync-{label}")
        t.start()
        self._upload_threads.append(t)

    def wait_for_uploads(self, timeout: float = 600.0) -> None:
        """Block until all background upload threads finish (or *timeout* seconds pass)."""
        for t in list(self._upload_threads):
            t.join(timeout=timeout)
        self._upload_threads.clear()

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Return True if rclone is reachable and credentials are set."""
        if self._available is not None:
            return self._available
        try:
            result = subprocess.run(
                ["rclone", "version"],
                capture_output=True,
                timeout=10,
            )
            self._available = result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            self._available = False
        return self._available

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def try_create(
        cls,
        output_root: Path | str,
        *,
        dotenv_path: Path | None = None,
        logger: Any = None,
    ) -> "RunSyncOrchestrator | None":
        """Create an orchestrator from environment variables.

        Loads ``<repo_root>/.env`` first (existing env vars take precedence).
        Returns ``None`` and logs an info message if credentials or rclone are
        absent — never raises.
        """
        env_file = dotenv_path or (Path(__file__).parent.parent.parent / ".env")
        _load_dotenv(env_file)

        def _info(msg: str) -> None:
            if logger is not None:
                try:
                    logger.info(msg)
                except Exception:
                    pass
            else:
                print(f"[sync] {msg}")

        key_id = os.environ.get("B2_KEY_ID", "")
        app_key = os.environ.get("B2_APPLICATION_KEY", "")
        bucket = os.environ.get("B2_BUCKET", "")

        if not (key_id and app_key and bucket):
            _info(
                "B2 sync not configured (B2_KEY_ID / B2_APPLICATION_KEY / B2_BUCKET not set)"
            )
            return None

        orch = cls(
            remote_name=os.environ.get("B2_REMOTE_NAME", "b2main"),
            bucket=bucket,
            runs_prefix=os.environ.get("B2_RUNS_PREFIX", "runs"),
            suites_prefix=os.environ.get("B2_SUITES_PREFIX", "suites"),
            key_id=key_id,
            app_key=app_key,
            output_root=Path(output_root),
        )

        if not orch.is_available():
            _info(
                "B2 sync disabled (rclone not found on PATH — install rclone to enable)"
            )
            return None

        return orch

    # ------------------------------------------------------------------
    # Upload (fire-and-forget)
    # ------------------------------------------------------------------

    def upload_run_async(
        self,
        run_dir: Path,
        *,
        include_dataset: bool = False,
        max_lut_bytes: int | None = None,
    ) -> list[str]:
        """Upload *run_dir* to B2 in a background process.  Returns immediately.

        ``max_lut_bytes`` caps per-trial ``lut.npz`` uploads: any ``lut.npz``
        whose on-disk (compressed) size exceeds the cap is excluded from the
        transfer. Pass ``None`` (or a non-positive value) to upload all LUTs.

        Returns the list of run-relative paths that were skipped due to the cap.
        """
        if not self.is_available():
            return []

        run_id = run_dir.name
        remote_dst = f"{self._runs_remote}/{run_id}"

        cmd = ["copy", str(run_dir), remote_dst, "--transfers", "4"]
        if not include_dataset:
            cmd += ["--exclude", "dataset/dataset.npz"]

        skipped = self._oversized_luts(run_dir, max_lut_bytes)
        for rel in skipped:
            # Leading slash anchors the filter to the transfer root.
            cmd += ["--exclude", f"/{rel}"]

        status_file = run_dir / ".sync_status.json"
        try:
            status_file.write_text(
                json.dumps(
                    {
                        "status": "uploading",
                        "started_at": datetime.now(timezone.utc).isoformat(),
                    }
                ),
                encoding="utf-8",
            )
        except OSError:
            pass

        proc = self._rclone_popen(*cmd)
        self._monitor_upload(proc, status_file, run_id)
        return skipped

    @staticmethod
    def _oversized_luts(run_dir: Path, max_lut_bytes: int | None) -> list[str]:
        """Return run-relative paths of ``lut.npz`` files exceeding the cap."""
        if not max_lut_bytes or max_lut_bytes <= 0:
            return []
        skipped: list[str] = []
        for lut_path in run_dir.rglob("lut.npz"):
            try:
                if lut_path.stat().st_size > max_lut_bytes:
                    skipped.append(lut_path.relative_to(run_dir).as_posix())
            except OSError:
                continue
        return skipped

    def upload_suite_async(self, suite_dir: Path) -> None:
        """Upload the suite manifest directory to B2 in a background process."""
        if not self.is_available():
            return

        suite_id = suite_dir.name
        remote_dst = f"{self._suites_remote}/{suite_id}"
        proc = self._rclone_popen(
            "copy", str(suite_dir), remote_dst, "--transfers", "4"
        )
        status_file = suite_dir / ".sync_status.json"
        self._monitor_upload(proc, status_file, suite_id)

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def list_remote_runs(self) -> list[RemoteRunMeta]:
        """Return metadata for every run folder stored in B2.  Returns [] on error."""
        if not self.is_available():
            return []
        try:
            result = self._rclone(
                "lsjson", self._runs_remote, "--dirs-only", timeout=30
            )
        except subprocess.TimeoutExpired:
            return []
        if result.returncode != 0:
            return []

        entries = self._parse_lsjson(result.stdout)
        return [
            RemoteRunMeta(
                run_id=e["Name"],
                last_modified=self._parse_modtime(e.get("ModTime")),
            )
            for e in entries
            if e.get("IsDir")
        ]

    def list_remote_suites(self) -> list[RemoteSuiteMeta]:
        """Return metadata for every suite folder stored in B2.  Returns [] on error."""
        if not self.is_available():
            return []
        try:
            result = self._rclone(
                "lsjson", self._suites_remote, "--dirs-only", timeout=30
            )
        except subprocess.TimeoutExpired:
            return []
        if result.returncode != 0:
            return []

        entries = self._parse_lsjson(result.stdout)
        return [
            RemoteSuiteMeta(
                suite_id=e["Name"],
                last_modified=self._parse_modtime(e.get("ModTime")),
            )
            for e in entries
            if e.get("IsDir")
        ]

    # ------------------------------------------------------------------
    # Download (blocking, raises SyncError on failure)
    # ------------------------------------------------------------------

    def ensure_local(self, run_id: str, relative_path: str) -> Path:
        """Download a single file or directory subtree from a run if not already present.

        ``relative_path`` is relative to the run folder, e.g. ``"summary.json"``
        or ``"dataset/stats.json"``.  Append a trailing ``/`` to indicate a
        directory subtree, e.g. ``"sweep/"``.

        Returns the local :class:`Path` to the file or directory.
        Raises :exc:`SyncError` on download failure.
        """
        local_run_dir = self._local_runs_dir / run_id
        clean = relative_path.rstrip("/")
        local_path = local_run_dir / clean

        if local_path.exists():
            return local_path

        remote_src = f"{self._runs_remote}/{run_id}/{relative_path}"
        is_dir = relative_path.endswith("/")

        if is_dir:
            local_path.mkdir(parents=True, exist_ok=True)
            local_dst = str(local_path)  # rclone copies contents INTO this dir
        else:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_dst = str(local_path.parent)

        try:
            proc = self._rclone("copy", remote_src, local_dst, timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise SyncError(
                f"Timed out downloading '{relative_path}' for run '{run_id}'"
            ) from exc

        if proc.returncode != 0:
            raise SyncError(
                f"rclone failed downloading '{relative_path}' for run '{run_id}':\n{proc.stderr.strip()}"
            )

        # rclone exits 0 even when the source doesn't exist — verify something arrived.
        if is_dir:
            if not local_path.exists() or not any(local_path.iterdir()):
                local_path.rmdir()
                raise SyncError(
                    f"Remote path not found: '{relative_path}' in run '{run_id}'"
                )
        else:
            if not local_path.exists():
                raise SyncError(
                    f"Remote file not found: '{relative_path}' in run '{run_id}'"
                )

        return local_path

    def ensure_trial_local(self, run_id: str, trial_id: str) -> Path:
        """Download the full trial directory if not already present.

        ``trial_id`` is the full folder name as stored in the run, e.g.
        ``"trial_abc123"``.  Returns the local path to the trial directory.
        Raises :exc:`SyncError` on download failure.
        """
        trial_dir = self._local_runs_dir / run_id / "sweep" / "trials" / trial_id
        if trial_dir.exists() and any(trial_dir.iterdir()):
            return trial_dir

        trial_dir.mkdir(parents=True, exist_ok=True)
        remote_src = f"{self._runs_remote}/{run_id}/sweep/trials/{trial_id}/"

        try:
            proc = self._rclone("copy", remote_src, str(trial_dir), timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise SyncError(
                f"Timed out downloading trial '{trial_id}' for run '{run_id}'"
            ) from exc

        if proc.returncode != 0:
            raise SyncError(
                f"rclone failed downloading trial '{trial_id}' for run '{run_id}':\n"
                f"{proc.stderr.strip()}"
            )

        if not any(trial_dir.iterdir()):
            trial_dir.rmdir()
            raise SyncError(
                f"Trial not found on remote: '{trial_id}' in run '{run_id}'"
            )

        return trial_dir

    def ensure_run_local(self, run_id: str) -> Path:
        """Download the entire run directory from B2, preserving structure.

        Already-present local files are not re-downloaded.
        Returns the local path to the run directory.
        Raises :exc:`SyncError` on download failure.
        """
        local_run_dir = self._local_runs_dir / run_id
        local_run_dir.mkdir(parents=True, exist_ok=True)
        remote_src = f"{self._runs_remote}/{run_id}/"

        try:
            proc = self._rclone("copy", remote_src, str(local_run_dir), timeout=600)
        except subprocess.TimeoutExpired as exc:
            raise SyncError(f"Timed out downloading run '{run_id}'") from exc

        if proc.returncode != 0:
            raise SyncError(
                f"rclone failed downloading run '{run_id}':\n{proc.stderr.strip()}"
            )

        if not any(local_run_dir.iterdir()):
            local_run_dir.rmdir()
            raise SyncError(f"Run not found on remote: '{run_id}'")

        return local_run_dir

    def ensure_suite_local(self, suite_id: str) -> Path:
        """Download the suite manifest directory if not present."""
        local_suite_dir = self._local_suites_dir / suite_id
        if local_suite_dir.exists():
            return local_suite_dir
        local_suite_dir.mkdir(parents=True, exist_ok=True)
        remote_src = f"{self._suites_remote}/{suite_id}/"

        try:
            proc = self._rclone("copy", remote_src, str(local_suite_dir), timeout=120)
        except subprocess.TimeoutExpired as exc:
            raise SyncError(f"Timed out downloading suite '{suite_id}'") from exc

        if proc.returncode != 0:
            raise SyncError(
                f"rclone failed downloading suite '{suite_id}':\n{proc.stderr.strip()}"
            )
        return local_suite_dir

    def refresh_suite_local(self, suite_id: str) -> Path:
        """Re-download suite manifest files that are newer on the remote.

        Unlike ``ensure_suite_local``, this always syncs — it is used to pick
        up suite manifests that were updated while the suite is still running.
        """
        local_suite_dir = self._local_suites_dir / suite_id
        local_suite_dir.mkdir(parents=True, exist_ok=True)
        remote_src = f"{self._suites_remote}/{suite_id}/"
        try:
            proc = self._rclone(
                "copy", remote_src, str(local_suite_dir), "--update", timeout=120
            )
        except subprocess.TimeoutExpired as exc:
            raise SyncError(f"Timed out refreshing suite '{suite_id}'") from exc
        if proc.returncode != 0:
            raise SyncError(
                f"rclone failed refreshing suite '{suite_id}':\n{proc.stderr.strip()}"
            )
        return local_suite_dir
