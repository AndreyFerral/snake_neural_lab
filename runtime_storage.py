from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

try:
    import orjson
except ImportError:
    orjson = None  # type: ignore[assignment]

from backend_config import PERF_LOG_MAX_BYTES

_AUX_STATS_RAW_CACHE: dict[str, tuple[int, int, bytes]] = {}


def _json_dumps_bytes(payload: Any) -> bytes:
    if orjson is not None:
        try:
            return orjson.dumps(payload)
        except TypeError:
            pass
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _json_loads_bytes(raw: bytes) -> Any:
    if orjson is not None:
        return orjson.loads(raw)
    return json.loads(raw.decode("utf-8"))


def _write_bytes_atomic(target_path: Path, encoded: bytes) -> bool:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".tmp")
    for attempt in range(5):
        try:
            tmp_path.write_bytes(encoded)
            tmp_path.replace(target_path)
            return True
        except OSError:
            if attempt < 4:
                time.sleep(0.05)
    return False


def write_json_atomic(target_path: Path, payload: Any) -> None:
    _write_bytes_atomic(target_path, _json_dumps_bytes(payload))


def checkpoint_path_for_agent(runtime_dir: Path, agent_kind: str) -> Path:
    return runtime_dir / f"snake_{agent_kind}.pt"


def model_stats_key(agent_kind: str) -> str:
    return f"snake_{agent_kind}"


def default_checkpoint_name(agent_kind: str) -> str:
    return f"snake_{agent_kind}.pt"


def sanitize_weight_slug(raw_name: str, agent_kind: str = "") -> str:
    slug = str(raw_name or "").strip()
    if slug.lower().endswith(".pt"):
        slug = slug[:-3].strip()
    if agent_kind:
        prefix = f"snake_{agent_kind}_"
        if slug.lower().startswith(prefix.lower()):
            slug = slug[len(prefix):]
    slug = re.sub(r"[^A-Za-z0-9А-Яа-яЁё._-]+", "_", slug).strip("._-")
    if len(slug) > 40:
        slug = slug[:40].strip("._-")
    if not slug or slug.lower() in {"default", "base", "базовые", ".", ".."}:
        return ""
    return slug


def checkpoint_filename_for_slug(agent_kind: str, raw_name: str) -> str | None:
    slug = sanitize_weight_slug(raw_name, agent_kind=agent_kind)
    return f"snake_{agent_kind}_{slug}.pt" if slug else None


def is_valid_checkpoint_filename(agent_kind: str, filename: str) -> bool:
    raw = str(filename or "").strip()
    if not raw or "/" in raw or "\\" in raw or raw.endswith(".tmp"):
        return False
    name = Path(raw).name
    if name != raw or not name.endswith(".pt"):
        return False
    default_name = default_checkpoint_name(agent_kind)
    prefix = f"snake_{agent_kind}_"
    return name == default_name or (name.startswith(prefix) and len(name) > len(prefix) + 3)


def weight_display_label(agent_kind: str, filename: str) -> str:
    if filename == default_checkpoint_name(agent_kind):
        return "Базовые"
    prefix = f"snake_{agent_kind}_"
    label = filename
    if label.startswith(prefix):
        label = label[len(prefix):]
    if label.endswith(".pt"):
        label = label[:-3]
    return label or "Базовые"


def list_weight_files(
    runtime_dir: Path,
    agent_kind: str,
    *,
    active_filename: str | None = None,
    stats_models: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    default_name = default_checkpoint_name(agent_kind)
    legacy_key = model_stats_key(agent_kind)

    def _entry_meta(filename: str, *, is_default: bool, exists: bool) -> dict[str, Any]:
        multiboard = True
        episodes = 0
        if isinstance(stats_models, dict):
            payload = stats_models.get(Path(filename).stem)
            if not isinstance(payload, dict) and is_default:
                payload = stats_models.get(legacy_key)
            if isinstance(payload, dict):
                if "mb" in payload:
                    multiboard = bool(payload.get("mb", True))
                episodes = int(payload.get("ep", 0) or 0)
        return {
            "name": filename,
            "label": weight_display_label(agent_kind, filename) if not is_default else "Базовые",
            "is_default": is_default,
            "exists": exists,
            "multiboard": multiboard,
            "episodes": episodes,
        }

    entries: list[dict[str, Any]] = [
        _entry_meta(default_name, is_default=True, exists=(runtime_dir / default_name).exists())
    ]
    seen = {default_name}
    if runtime_dir.exists():
        for path in sorted(runtime_dir.glob(f"snake_{agent_kind}_*.pt"), key=lambda p: p.name.lower()):
            if is_valid_checkpoint_filename(agent_kind, path.name) and path.name not in seen:
                entries.append(_entry_meta(path.name, is_default=False, exists=True))
                seen.add(path.name)
    if active_filename and is_valid_checkpoint_filename(agent_kind, active_filename) and active_filename not in seen:
        entries.append(
            _entry_meta(
                active_filename,
                is_default=False,
                exists=(runtime_dir / active_filename).exists(),
            )
        )
    return entries


def compact_model_stats(models: dict[str, Any], checkpoint_key: str, agent_kind: str) -> None:
    prefix = f"snake_{agent_kind}"
    for key in list(models.keys()):
        if key == checkpoint_key:
            continue
        if key.startswith(prefix):
            models.pop(key, None)


def prune_model_stats_store(models: dict[str, Any], *, keep_keys: set[str], smart_limit: int = 3) -> None:
    smart_keys = [key for key in models.keys() if key.startswith("snake_smart_")]
    if len(smart_keys) > smart_limit:
        for key in sorted(smart_keys)[:-smart_limit]:
            if key not in keep_keys:
                models.pop(key, None)
    for key in list(models.keys()):
        if key in keep_keys:
            continue
        if key.startswith("snake_dqn") or key.startswith("snake_ppo") or key.startswith("snake_evolution"):
            models.pop(key, None)


def load_aux_stats_store(aux_stats_path: Path) -> dict[str, Any]:
    default_store: dict[str, Any] = {"models": {}}
    try:
        st = aux_stats_path.stat()
    except OSError:
        _AUX_STATS_RAW_CACHE.pop(str(aux_stats_path), None)
        return default_store
    cache_key = str(aux_stats_path)
    mtime_ns = int(st.st_mtime_ns)
    size = int(st.st_size)
    cached = _AUX_STATS_RAW_CACHE.get(cache_key)
    try:
        if cached is not None and cached[0] == mtime_ns and cached[1] == size:
            raw = cached[2]
        else:
            raw = aux_stats_path.read_bytes()
            if len(_AUX_STATS_RAW_CACHE) >= 8:
                _AUX_STATS_RAW_CACHE.clear()
            _AUX_STATS_RAW_CACHE[cache_key] = (mtime_ns, size, raw)
        payload = _json_loads_bytes(raw)
    except Exception:
        _AUX_STATS_RAW_CACHE.pop(cache_key, None)
        return default_store
    if not isinstance(payload, dict):
        return default_store
    models = payload.get("models", {})
    return {"models": models if isinstance(models, dict) else {}}


def save_aux_stats_store(store: dict[str, Any], aux_stats_path: Path) -> None:
    encoded = _json_dumps_bytes(store)
    cache_key = str(aux_stats_path)
    if _write_bytes_atomic(aux_stats_path, encoded):
        try:
            st = aux_stats_path.stat()
            if len(_AUX_STATS_RAW_CACHE) >= 8:
                _AUX_STATS_RAW_CACHE.clear()
            _AUX_STATS_RAW_CACHE[cache_key] = (int(st.st_mtime_ns), int(st.st_size), encoded)
            return
        except OSError:
            pass
    _AUX_STATS_RAW_CACHE.pop(cache_key, None)


def clear_aux_stats_store(aux_stats_path: Path) -> None:
    save_aux_stats_store({"models": {}}, aux_stats_path)


def reset_session_perf_log(runtime_dir: Path, perf_log_path: Path) -> None:
    try:
        runtime_dir.mkdir(parents=True, exist_ok=True)
        perf_log_path.write_text("", encoding="utf-8")
        rotated = perf_log_path.with_suffix(".log.1")
        if rotated.exists():
            rotated.unlink()
    except OSError:
        pass


def log_perf(runtime_dir: Path, perf_log_path: Path, event: str, elapsed_ms: float, **fields: Any) -> None:
    if not runtime_dir.exists():
        runtime_dir.mkdir(parents=True, exist_ok=True)
    try:
        if perf_log_path.exists() and perf_log_path.stat().st_size > PERF_LOG_MAX_BYTES:
            perf_log_path.replace(perf_log_path.with_suffix(".log.1"))
    except OSError:
        pass

    suffix = " ".join(f"{key}={value}" for key, value in fields.items())
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {event} {elapsed_ms:.1f}ms"
    if suffix:
        line += f" {suffix}"
    try:
        with open(perf_log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass
