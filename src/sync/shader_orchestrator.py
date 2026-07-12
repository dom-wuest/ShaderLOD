"""Backblaze B2 sync orchestrator for shader source assets.

Manages upload and download of:
  slangtoys/<id>/          — converted Slang shader files (required by pipeline)
  shadertoys/<id>/         — original Shadertoy JSON (completeness; not required)
  media/<rel>/             — shared texture pool referenced by slangtoys

Uses the same B2 credentials and rclone setup as RunSyncOrchestrator.
Zero third-party dependencies — only stdlib.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .orchestrator import SyncError, _load_dotenv

# Input channel types whose `src` is not a local file path.
_NON_FILE_CTYPES = frozenset({"keyboard", "buffer", "writeonly"})

# Input channel types that reference a cubemap (6 face files behind one src).
_CUBEMAP_CTYPES = frozenset({"cubemap", "cube", "texturecube"})


# ---------------------------------------------------------------------------
# Upload report
# ---------------------------------------------------------------------------


@dataclass
class ShaderUploadReport:
    shader_id: str
    shadertoy_ok: bool | None  # None = not attempted
    slangtoy_ok: bool
    media: list[tuple[str, bool]]  # (relative path, uploaded_ok)
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.slangtoy_ok and all(ok for _, ok in self.media)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class ShaderSyncOrchestrator:
    """Upload and download shader assets (slangtoys, shadertoys, media) from B2.

    Use :meth:`try_create` to obtain an instance — returns ``None`` and logs
    a message if rclone or credentials are unavailable.
    """

    def __init__(
        self,
        *,
        remote_name: str,
        bucket: str,
        key_id: str,
        app_key: str,
        repo_root: Path,
    ) -> None:
        self._remote_name = remote_name
        self._bucket = bucket
        self._repo_root = Path(repo_root)
        prefix = f"RCLONE_CONFIG_{remote_name.upper()}_"
        self._rclone_env: dict[str, str] = {
            **os.environ,
            f"{prefix}TYPE": "b2",
            f"{prefix}ACCOUNT": key_id,
            f"{prefix}KEY": app_key,
        }
        self._available: bool | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _remote(self, *parts: str) -> str:
        return f"{self._remote_name}:{self._bucket}/" + "/".join(parts)

    def _rclone(self, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["rclone", *args],
            env=self._rclone_env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            result = subprocess.run(
                ["rclone", "version"], capture_output=True, timeout=10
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
        repo_root: Path | str = Path("."),
        *,
        dotenv_path: Path | None = None,
        logger: Any = None,
    ) -> "ShaderSyncOrchestrator | None":
        repo_root = Path(repo_root)
        env_file = dotenv_path or (repo_root / ".env")
        # Fall back to the package-relative repo root if not found.
        if not env_file.exists():
            env_file = Path(__file__).parent.parent.parent / ".env"
        _load_dotenv(env_file)

        def _info(msg: str) -> None:
            if logger is not None:
                try:
                    logger.info(msg)
                except Exception:
                    pass
            else:
                print(f"[shader-sync] {msg}")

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
            key_id=key_id,
            app_key=app_key,
            repo_root=repo_root,
        )

        if not orch.is_available():
            _info("B2 shader sync disabled (rclone not found on PATH)")
            return None

        return orch

    # ------------------------------------------------------------------
    # Media file discovery
    # ------------------------------------------------------------------

    @staticmethod
    def _cubemap_face_paths(base_path: Path) -> list[Path]:
        """Expand a single cubemap base path into its 6 face file paths.

        Shadertoy stores only the base face path in ``shader.json``; the other
        five faces live beside it as ``<stem>_1..5<suffix>``.  On disk the faces
        may instead use ``_0..5`` or ``_1..6`` numbering, so prefer whichever
        layout is fully present locally (upload case).  When no faces exist yet
        (download case) fall back to the canonical ``<base> + _1..5`` layout.

        Mirrors ``_discover_cubemap_faces`` in ShaderConfigUtils, but without the
        slangpy/renderer imports that module pulls in at import time.
        """
        parent = base_path.parent
        stem = base_path.stem
        suffix = base_path.suffix

        base_plus_1_to_5 = [base_path] + [
            parent / f"{stem}_{i}{suffix}" for i in range(1, 6)
        ]
        candidate_layouts = [
            [parent / f"{stem}_{i}{suffix}" for i in range(6)],  # _0..5
            base_plus_1_to_5,  # <base> + _1..5
            [parent / f"{stem}_{i}{suffix}" for i in range(1, 7)],  # _1..6
        ]
        for faces in candidate_layouts:
            if all(p.exists() for p in faces):
                return faces
        # Nothing on disk yet (e.g. before download) — assume Shadertoy layout.
        return base_plus_1_to_5

    def _list_shader_media(self, shader_id: str) -> list[Path]:
        """Return local paths of all media files referenced by a slangtoy.

        Parses ``slangtoys/<id>/shader.json`` via ShaderConfig.  Returns []
        if the slangtoy does not exist locally yet (caller handles download
        first).
        """
        json_path = self._repo_root / "slangtoys" / shader_id / "shader.json"
        if not json_path.exists():
            return []

        try:
            # Import lazily — ShaderConfig lives in src/, which may not be on
            # sys.path when this module is imported from tools/.
            from shader_cfg.ShaderConfig import ShaderConfig
        except ImportError:
            return []

        try:
            config = ShaderConfig.load(json_path)
        except Exception:
            return []

        paths: list[Path] = []
        all_inputs = list(config.inputs)
        for rp in config.renderpasses:
            all_inputs.extend(rp.inputs)

        for inp in all_inputs:
            if inp.ctype in _NON_FILE_CTYPES:
                continue
            src_is_list = isinstance(inp.src, list)
            # A cubemap whose src is a single base path stands in for 6 face
            # files; an explicit list of faces is already complete.
            expand_cubemap = inp.ctype in _CUBEMAP_CTYPES and not src_is_list
            srcs = inp.src if src_is_list else [inp.src]
            for src in srcs:
                if not src:
                    continue
                resolved = config.resolve_media_path(src)
                if isinstance(resolved, str) and resolved.startswith(
                    ("http://", "https://")
                ):
                    continue
                local = Path(resolved)
                if not local.is_absolute():
                    local = self._repo_root / local
                if expand_cubemap:
                    paths.extend(self._cubemap_face_paths(local))
                else:
                    paths.append(local)

        # De-duplicate while preserving order — a cubemap base face may also be
        # referenced as a plain texture, and channels can share media.
        seen: set[Path] = set()
        unique: list[Path] = []
        for p in paths:
            if p not in seen:
                seen.add(p)
                unique.append(p)
        return unique

    # ------------------------------------------------------------------
    # Low-level rclone helpers (idempotent)
    # ------------------------------------------------------------------

    def _download_dir(self, remote_subpath: str, local_dir: Path) -> None:
        """Download a remote directory into *local_dir*, raising SyncError if empty."""
        local_dir.mkdir(parents=True, exist_ok=True)
        remote_src = self._remote(remote_subpath) + "/"
        try:
            proc = self._rclone("copy", remote_src, str(local_dir), timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise SyncError(f"Timed out downloading '{remote_subpath}'") from exc
        if proc.returncode != 0:
            raise SyncError(
                f"rclone failed for '{remote_subpath}':\n{proc.stderr.strip()}"
            )
        if not any(local_dir.iterdir()):
            local_dir.rmdir()
            raise SyncError(f"Not found on remote: '{remote_subpath}'")

    def _download_file(self, remote_subpath: str, local_file: Path) -> None:
        """Download a single remote file, raising SyncError if missing."""
        local_file.parent.mkdir(parents=True, exist_ok=True)
        remote_src = self._remote(remote_subpath)
        local_dst = str(local_file.parent)
        try:
            proc = self._rclone("copy", remote_src, local_dst, timeout=120)
        except subprocess.TimeoutExpired as exc:
            raise SyncError(f"Timed out downloading '{remote_subpath}'") from exc
        if proc.returncode != 0:
            raise SyncError(
                f"rclone failed for '{remote_subpath}':\n{proc.stderr.strip()}"
            )
        if not local_file.exists():
            raise SyncError(f"Not found on remote: '{remote_subpath}'")

    def _upload_dir(self, local_dir: Path, remote_subpath: str) -> None:
        remote_dst = self._remote(remote_subpath)
        try:
            proc = self._rclone(
                "copy", str(local_dir), remote_dst, "--transfers", "4", timeout=300
            )
        except subprocess.TimeoutExpired as exc:
            raise SyncError(f"Timed out uploading '{remote_subpath}'") from exc
        if proc.returncode != 0:
            raise SyncError(
                f"rclone failed uploading '{remote_subpath}':\n{proc.stderr.strip()}"
            )

    def _upload_file(self, local_file: Path, remote_subpath: str) -> None:
        remote_dst = self._remote(str(Path(remote_subpath).parent).replace("\\", "/"))
        try:
            proc = self._rclone("copy", str(local_file), remote_dst, timeout=120)
        except subprocess.TimeoutExpired as exc:
            raise SyncError(f"Timed out uploading '{remote_subpath}'") from exc
        if proc.returncode != 0:
            raise SyncError(
                f"rclone failed uploading '{remote_subpath}':\n{proc.stderr.strip()}"
            )

    # ------------------------------------------------------------------
    # Pipeline entry point
    # ------------------------------------------------------------------

    def ensure_shader(self, shader_id: str, *, logger: Any = None) -> None:
        """Ensure slangtoy + required media files are available locally.

        Downloads missing assets from B2.  Raises :exc:`SyncError` if the
        slangtoy directory or a required media file is absent from B2 too.
        The shadertoy JSON is downloaded best-effort (no failure if absent).

        Does nothing and returns silently if B2 is unavailable.
        """
        if not self.is_available():
            return

        def _log(msg: str) -> None:
            if logger is not None:
                try:
                    logger.info(msg)
                except Exception:
                    pass
            else:
                print(f"[shader-sync] {msg}")

        slangtoy_dir = self._repo_root / "slangtoys" / shader_id

        # 1. Slangtoy directory.
        if not slangtoy_dir.exists() or not any(slangtoy_dir.iterdir()):
            _log(f"Downloading slangtoys/{shader_id}/ from B2…")
            self._download_dir(f"slangtoys/{shader_id}", slangtoy_dir)

        # 2. Media files — discover from the (now local) slangtoy shader.json.
        media_files = self._list_shader_media(shader_id)
        missing_errors: list[str] = []
        for media_path in media_files:
            if media_path.exists():
                continue
            try:
                rel = media_path.relative_to(self._repo_root)
            except ValueError:
                rel = media_path
            remote_sub = str(rel).replace("\\", "/")
            _log(f"Downloading {remote_sub} from B2…")
            try:
                self._download_file(remote_sub, media_path)
            except SyncError as exc:
                missing_errors.append(str(exc))

        if missing_errors:
            raise SyncError(
                f"Failed to download media for shader '{shader_id}':\n"
                + "\n".join(f"  {e}" for e in missing_errors)
            )

        # 3. Shadertoy JSON — best-effort.
        shadertoy_json = self._repo_root / "shadertoys" / shader_id / "shader.json"
        if not shadertoy_json.exists():
            remote_sub = f"shadertoys/{shader_id}/shader.json"
            try:
                self._download_file(remote_sub, shadertoy_json)
            except SyncError:
                pass  # not required

    # ------------------------------------------------------------------
    # Upload
    # ------------------------------------------------------------------

    def upload_shader(
        self, shader_id: str, *, include_shadertoy: bool = True
    ) -> ShaderUploadReport:
        """Upload all assets for *shader_id* to B2.

        Returns a :class:`ShaderUploadReport` — never raises.
        """
        errors: list[str] = []
        media_results: list[tuple[str, bool]] = []

        # Slangtoy directory.
        slangtoy_dir = self._repo_root / "slangtoys" / shader_id
        slangtoy_ok = False
        if slangtoy_dir.is_dir() and any(slangtoy_dir.iterdir()):
            try:
                self._upload_dir(slangtoy_dir, f"slangtoys/{shader_id}")
                slangtoy_ok = True
            except SyncError as exc:
                errors.append(str(exc))
        else:
            errors.append(f"slangtoys/{shader_id}/ not found locally")

        # Media files — only discoverable after slangtoy exists.
        for media_path in self._list_shader_media(shader_id):
            try:
                rel = media_path.relative_to(self._repo_root)
            except ValueError:
                rel = media_path
            rel_str = str(rel).replace("\\", "/")
            if not media_path.exists():
                media_results.append((rel_str, False))
                errors.append(f"{rel_str}: not found locally")
                continue
            try:
                self._upload_file(media_path, rel_str)
                media_results.append((rel_str, True))
            except SyncError as exc:
                media_results.append((rel_str, False))
                errors.append(str(exc))

        # Shadertoy JSON — best-effort.
        shadertoy_ok: bool | None = None
        if include_shadertoy:
            shadertoy_json = self._repo_root / "shadertoys" / shader_id / "shader.json"
            if shadertoy_json.exists():
                try:
                    self._upload_file(
                        shadertoy_json, f"shadertoys/{shader_id}/shader.json"
                    )
                    shadertoy_ok = True
                except SyncError as exc:
                    shadertoy_ok = False
                    errors.append(str(exc))
            else:
                shadertoy_ok = None  # not present locally

        return ShaderUploadReport(
            shader_id=shader_id,
            shadertoy_ok=shadertoy_ok,
            slangtoy_ok=slangtoy_ok,
            media=media_results,
            errors=errors,
        )

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def list_remote_shader_ids(self) -> list[str]:
        """Return shader IDs present in ``bucket/slangtoys/``. Returns [] on error."""
        if not self.is_available():
            return []
        try:
            result = self._rclone(
                "lsjson", self._remote("slangtoys"), "--dirs-only", timeout=30
            )
        except subprocess.TimeoutExpired:
            return []
        if result.returncode != 0:
            return []
        try:
            entries = json.loads(result.stdout)
        except json.JSONDecodeError:
            return []
        return [e["Name"] for e in entries if e.get("IsDir")]
