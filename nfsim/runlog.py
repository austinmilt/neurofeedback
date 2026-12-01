"""Run log: one gzipped JSON file per run (format in DESIGN.md section 9)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from .session import RunResult

SCHEMA = "nfsim-log/1"
OBS_ARRAYS = {
    "feature": "feature",
    "feature_z": "feature_z",
    "smoothed_z": "smoothed_z",
    "threshold_z": "threshold_z",
    "visual": "u_visual",
    "audio": "u_audio",
    "reward": "reward",
    "penalty": "penalty",
    "artifact": "artifact",
    "flag": "flag",
}


def _arr(a: np.ndarray, digits: int = 4) -> list:
    a = np.round(np.asarray(a, dtype=float), digits)
    finite = np.isfinite(a)
    if finite.all():
        return a.tolist()
    return [v if ok else None for v, ok in zip(a.tolist(), finite.tolist())]


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def result_to_log(res: RunResult) -> dict[str, Any]:
    blocks = []
    for b in res.blocks:
        blocks.append(
            {
                "index": b.index,
                "session": b.session,
                "type": b.type,
                "action": b.action,
                "slot": b.slot,
                "start": b.start,
                "stop": b.stop,
                "rule": None if b.rule is None else b.rule.to_dict(),
                "yoked_source": b.yoked_source,
                "rating": b.rating,
                "probe_gain": b.probe_gain,
                "reward_rate": b.reward_rate,
                "artifact_rate": b.artifact_rate,
                "baseline_mu": b.baseline_mu,
                "baseline_sd": b.baseline_sd,
                "band_z": list(b.band_z),
            }
        )
    observed = {
        key: _arr(np.concatenate([np.asarray(getattr(b, attr), dtype=float) for b in res.blocks]))
        for key, attr in OBS_ARRAYS.items()
    }
    if res.y_full is not None:
        observed["y"] = [_arr(col) for col in res.y_full.T]
    log = _jsonable(
        {
            "schema": SCHEMA,
            "meta": res.meta,
            "config": res.config,
            "blocks": blocks,
            "latent": {"params": res.subject_params, "blocks": res.latent_blocks},
            "optimizer": res.optimizer,
        }
    )
    # Bulk sample arrays are already plain lists; keep them out of _jsonable.
    log["observed"] = observed
    log["latent"]["samples"] = {k: _arr(v) for k, v in res.latent_samples.items()}
    return log


def dumps(log: dict[str, Any]) -> str:
    return json.dumps(log, separators=(",", ":"), sort_keys=True, allow_nan=False)


def write_log(res: RunResult | dict[str, Any], path: str | Path) -> Path:
    log = res if isinstance(res, dict) else result_to_log(res)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dumps(log).encode("utf-8")
    # mtime=0 and no embedded file name keep the bytes deterministic.
    path.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    return path


def read_log(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with open(path, "rb") as fh:
        head = fh.read(2)
    opener = gzip.open if head == b"\x1f\x8b" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        log = json.load(fh)
    if log.get("schema") != SCHEMA:
        raise ValueError(f"{path}: unsupported log schema {log.get('schema')!r}")
    return log
