"""Platform-safe compilation cache directory management (routing k1 -> /data, v100 -> /mnt/data2)."""

from __future__ import annotations

import getpass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable


def _default_cache_root(profile_hint: str = "") -> Path:
    for env_var in ("TILELANG_CACHE_DIR", "WEFT_CACHE_DIR"):
        explicit = os.environ.get(env_var, "").strip()
        if explicit:
            return Path(explicit).expanduser().resolve()

    user = getpass.getuser() or f"uid{os.getuid()}"
    # Mandatory platform storage routing rules:
    # - SpacemiT K1: route to /data (never /)
    # - SpacemiT V100: route to /mnt/data2 (never /home)
    if profile_hint == "k1" and Path("/data").is_dir():
        cand = Path("/data") / user / ".cache" / "tilelang_weft_v2"
        return cand
    if profile_hint == "rvv-v100" and Path("/mnt/data2").is_dir():
        cand = Path("/mnt/data2") / user / ".cache" / "tilelang_weft_v2"
        return cand

    for data_mount in ("/mnt/data2", "/data"):
        mp = Path(data_mount)
        if mp.is_dir() and (mp / user).is_dir() and os.access(mp / user, os.W_OK):
            return mp / user / ".cache" / "tilelang_weft_v2"

    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser().resolve() / "tilelang_weft_v2"
    return Path(tempfile.gettempdir()) / f"tilelang_weft_v2_{os.getuid()}"


def build_directory(
    namespace: str,
    identity_payload: object,
    builder: Callable[[Path], None],
    *,
    profile_hint: str = "",
) -> tuple[Path, bool]:
    root = _default_cache_root(profile_hint)
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:32]
    target_dir = root / namespace / digest
    ready_marker = target_dir / ".ready"
    if ready_marker.is_file():
        return target_dir, True

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".stage-{digest[:8]}-", dir=target_dir.parent) as tmp:
        stage = Path(tmp) / "out"
        stage.mkdir()
        builder(stage)
        (stage / ".ready").write_text("ok\n", encoding="utf-8")
        try:
            os.rename(stage, target_dir)
        except OSError:
            if not ready_marker.is_file():
                shutil.rmtree(target_dir, ignore_errors=True)
                shutil.move(str(stage), str(target_dir))
    return target_dir, False
