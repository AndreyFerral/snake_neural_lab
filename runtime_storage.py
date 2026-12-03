from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Any

try:
    import orjson
except ImportError:
    orjson = None  # type: ignore[assignment]

from backend_config import BOARD_SIZES, DECISION_STATS_WINDOW, HISTORY_LIMIT, PERF_LOG_MAX_BYTES
from telemetry import DEATH_TO_SYMBOL, SYMBOL_TO_DEATH

AUX_STATS_SCHEMA_VERSION = 2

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


def _convert_history_item_to_v2(item: Any) -> list[Any] | None:
    if not isinstance(item, list):
        return None
    try:
        if len(item) >= 9:
            ep = int(item[0])
            score = int(item[1])
            fitness = float(item[4])
            reward = float(item[5])
            loss = float(item[7])
        elif len(item) >= 4:
            ep = int(item[0])
            score = int(item[1])
            reward = float(item[2])
            loss = float(item[3])
            fitness = float(item[4]) if len(item) >= 5 else -loss
        else:
            return None
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(reward) and math.isfinite(loss) and math.isfinite(fitness)):
        return None
    reward_r = round(reward, 1)
    loss_r = round(loss, 4)
    row: list[Any] = [ep, score, reward_r, loss_r]
    if abs(fitness + loss_r) > 1e-3:
        row.append(round(fitness, 3))
    return row


def _infer_legacy_board(raw_hist: list[Any], bbs: dict[str, int]) -> int:
    for item in reversed(raw_hist):
        if isinstance(item, list) and len(item) >= 9:
            reason = str(item[3])
            if reason in {"v", "victory"}:
                try:
                    score = int(item[1])
                except (TypeError, ValueError):
                    continue
                for bs in BOARD_SIZES:
                    if score == bs * bs - 3:
                        return int(bs)
    if raw_hist and isinstance(raw_hist[-1], list) and len(raw_hist[-1]) >= 9:
        try:
            best_score = int(raw_hist[-1][8])
        except (TypeError, ValueError):
            best_score = 0
        if best_score > 0:
            matches = [int(k) for k, v in bbs.items() if int(v) == best_score]
            if len(matches) == 1:
                return int(matches[0])
    return 10


def _migrate_deaths_to_v2(entry: dict[str, Any]) -> dict[str, Any] | None:
    raw_d = entry.get("d")
    if not isinstance(raw_d, dict):
        raw_ds = entry.get("ds")
        raw_d = raw_ds.get("d") if isinstance(raw_ds, dict) else None
    if not isinstance(raw_d, dict):
        return None

    all_out: dict[str, int] = {}
    raw_all = raw_d.get("a")
    if isinstance(raw_all, dict):
        for k, v in raw_all.items():
            try:
                cnt = int(v)
            except (TypeError, ValueError):
                continue
            if cnt <= 0:
                continue
            sym = DEATH_TO_SYMBOL.get(str(k), str(k))
            if sym in SYMBOL_TO_DEATH or len(sym) == 1:
                all_out[sym] = all_out.get(sym, 0) + cnt

    recent_chars: list[str] = []
    raw_recent = raw_d.get("r")
    if isinstance(raw_recent, str):
        for ch in raw_recent[-DECISION_STATS_WINDOW:]:
            if ch in SYMBOL_TO_DEATH:
                recent_chars.append(ch)
    elif isinstance(raw_recent, list):
        for item in raw_recent[-DECISION_STATS_WINDOW:]:
            s = str(item)
            sym = DEATH_TO_SYMBOL.get(s, s)
            if sym in SYMBOL_TO_DEATH:
                recent_chars.append(sym)
    recent_str = "".join(recent_chars)
    if not all_out and not recent_str:
        return None
    return {"a": all_out, "r": recent_str}


def _migrate_agent_state_to_v2(raw_ag: Any, *, is_ppo: bool | None) -> dict[str, Any] | None:
    if not isinstance(raw_ag, dict) or not raw_ag:
        return None

    def _f(val: Any, default: float = 0.0) -> float:
        try:
            num = float(val)
            return num if math.isfinite(num) else default
        except (TypeError, ValueError):
            return default

    def _i(val: Any, default: int = 0) -> int:
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    looks_ppo = (
        is_ppo is True
        or "last_policy_loss" in raw_ag
        or "pl" in raw_ag
        or "best_fill_ratio" in raw_ag
        or "bfr" in raw_ag
    )
    if looks_ppo:
        return {
            "u": _i(raw_ag.get("u", raw_ag.get("total_updates", 0))),
            "l": round(_f(raw_ag.get("l", raw_ag.get("last_loss", 0.0))), 4),
            "pl": round(_f(raw_ag.get("pl", raw_ag.get("last_policy_loss", 0.0))), 4),
            "vl": round(_f(raw_ag.get("vl", raw_ag.get("last_value_loss", 0.0))), 4),
            "e": round(_f(raw_ag.get("e", raw_ag.get("last_entropy", 0.0))), 4),
            "v": round(_f(raw_ag.get("v", raw_ag.get("last_value", 0.0))), 3),
            "kl": round(_f(raw_ag.get("kl", raw_ag.get("last_approx_kl", 0.0))), 6),
            "bas": round(_f(raw_ag.get("bas", raw_ag.get("best_avg_score", 0.0))), 2),
            "bfr": round(_f(raw_ag.get("bfr", raw_ag.get("best_fill_ratio", 0.0))), 4),
        }

    eps_raw = raw_ag.get("eps", raw_ag.get("epsilon"))
    out: dict[str, Any] = {
        "eps": round(_f(eps_raw, 1.0) if eps_raw is not None else 1.0, 4),
        "u": _i(raw_ag.get("u", raw_ag.get("total_updates", 0))),
        "l": round(_f(raw_ag.get("l", raw_ag.get("last_loss", 0.0))), 4),
        "bs": _i(raw_ag.get("bs", raw_ag.get("best_score", 0))),
        "lf": round(_f(raw_ag.get("lf", raw_ag.get("last_fitness", 0.0))), 3),
    }
    bf_raw = raw_ag.get("bf", raw_ag.get("best_fitness"))
    if bf_raw is not None:
        try:
            bf_val = float(bf_raw)
            if math.isfinite(bf_val):
                out["bf"] = round(bf_val, 3)
        except (TypeError, ValueError):
            pass
    return out


def migrate_model_entry_v1_to_v2(entry: dict[str, Any], *, is_ppo: bool | None = None) -> dict[str, Any]:
    """Конвертирует запись модели из legacy v1 в компактный формат v2."""
    if not isinstance(entry, dict):
        return {}

    bbs_out: dict[str, int] = {}
    raw_bbs = entry.get("bbs")
    if isinstance(raw_bbs, dict):
        for k, v in raw_bbs.items():
            try:
                bs_key = int(k)
                best_val = int(v)
            except (TypeError, ValueError):
                continue
            if bs_key in BOARD_SIZES and best_val > 0:
                bbs_out[str(bs_key)] = best_val

    bhist_out: dict[str, list[list[Any]]] = {}
    raw_bhist = entry.get("bhist")
    if isinstance(raw_bhist, dict):
        for k, items in raw_bhist.items():
            try:
                bs_key = int(k)
            except (TypeError, ValueError):
                continue
            if bs_key not in BOARD_SIZES or not isinstance(items, list):
                continue
            conv = [row for row in (_convert_history_item_to_v2(it) for it in items) if row is not None]
            if conv:
                bhist_out[str(bs_key)] = conv[-HISTORY_LIMIT:]

    if not bhist_out:
        raw_hist = entry.get("hist")
        if isinstance(raw_hist, list) and raw_hist:
            inferred = _infer_legacy_board(raw_hist, bbs_out)
            conv = [row for row in (_convert_history_item_to_v2(it) for it in raw_hist) if row is not None]
            if conv:
                bhist_out[str(inferred)] = conv[-HISTORY_LIMIT:]

    try:
        ep_val = int(entry.get("ep", 0) or 0)
    except (TypeError, ValueError):
        ep_val = 0
    try:
        bs_val = int(entry.get("bs", 0) or 0)
    except (TypeError, ValueError):
        bs_val = 0
    try:
        fit_val = round(float(entry.get("fit", 0.0) or 0.0), 3)
    except (TypeError, ValueError):
        fit_val = 0.0

    migrated: dict[str, Any] = {
        "ep": ep_val,
        "bs": bs_val,
        "bbs": bbs_out,
        "fit": fit_val,
    }
    if is_ppo is True or (is_ppo is None and "mb" in entry):
        migrated["mb"] = bool(entry.get("mb", True))
    if bhist_out:
        migrated["bhist"] = bhist_out

    d_v2 = _migrate_deaths_to_v2(entry)
    if d_v2 is not None:
        migrated["d"] = d_v2

    ag_v2 = _migrate_agent_state_to_v2(entry.get("ag"), is_ppo=is_ppo)
    if ag_v2 is not None:
        migrated["ag"] = ag_v2

    raw_ev = entry.get("ev")
    if isinstance(raw_ev, dict) and raw_ev:
        migrated["ev"] = raw_ev

    return migrated


def migrate_aux_stats_store(store: Any) -> tuple[dict[str, Any], bool]:
    """Проверяет схему хранилища статистики и при необходимости однократно переводит v1 -> v2."""
    if (
        isinstance(store, dict)
        and store.get("v") == AUX_STATS_SCHEMA_VERSION
        and isinstance(store.get("models"), dict)
    ):
        return store, False

    raw_models = store.get("models", {}) if isinstance(store, dict) else {}
    migrated_models: dict[str, Any] = {}
    if isinstance(raw_models, dict):
        for key, raw_entry in raw_models.items():
            if not isinstance(raw_entry, dict):
                continue
            key_str = str(key)
            is_ppo = True if key_str.startswith("snake_ppo") else (False if key_str.startswith(("snake_dqn", "snake_smart")) else None)
            migrated_models[key_str] = migrate_model_entry_v1_to_v2(raw_entry, is_ppo=is_ppo)
    return {"v": AUX_STATS_SCHEMA_VERSION, "models": migrated_models}, True


def load_aux_stats_store(aux_stats_path: Path) -> dict[str, Any]:
    default_store: dict[str, Any] = {"v": AUX_STATS_SCHEMA_VERSION, "models": {}}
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
    migrated, changed = migrate_aux_stats_store(payload)
    if changed:
        save_aux_stats_store(migrated, aux_stats_path)
    return migrated


def save_aux_stats_store(store: dict[str, Any], aux_stats_path: Path) -> None:
    models = store.get("models", {}) if isinstance(store, dict) else {}
    clean_store = {
        "v": AUX_STATS_SCHEMA_VERSION,
        "models": models if isinstance(models, dict) else {},
    }
    encoded = _json_dumps_bytes(clean_store)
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
    save_aux_stats_store({"v": AUX_STATS_SCHEMA_VERSION, "models": {}}, aux_stats_path)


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
