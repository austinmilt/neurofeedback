"""Turn one or two run logs into one self-contained HTML replay (no server).

The data is embedded as gzipped, base64-encoded JSON and decoded in the
browser with ``DecompressionStream``.
"""

from __future__ import annotations

import base64
import gzip
import json
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from .runlog import read_log


def _r(a, digits: int = 3) -> list:
    arr = np.asarray([np.nan if v is None else v for v in a], dtype=float)
    arr = np.round(arr, digits)
    return [None if not np.isfinite(v) else v for v in arr.tolist()]


def _run_payload(log: dict[str, Any], name: str) -> dict[str, Any]:
    obs = log["observed"]
    blocks = log["blocks"]
    opt = {rec["block"]: rec for rec in log.get("optimizer", [])}
    n = log["meta"]["n_samples"]
    th = np.asarray([np.nan if v is None else v for v in obs["threshold_z"]], dtype=float)
    out_blocks = []
    for b in blocks:
        if b["type"] != "feedback":
            th[b["start"] : b["stop"]] = np.nan
        ob = {k: b[k] for k in ("index", "session", "type", "action", "slot", "start", "stop", "rule",
                                "rating", "probe_gain", "reward_rate", "artifact_rate", "band_z")}
        if b["index"] in opt:
            ob["opt"] = {k: v for k, v in opt[b["index"]].items() if k not in ("rule", "block", "session", "slot", "x")}
        out_blocks.append(ob)
    s = {
        "fz": _r(obs["feature_z"]),
        "sz": _r(obs["smoothed_z"]),
        "th": _r(th),
        "vis": _r(obs["visual"]),
        "aud": _r(obs["audio"]),
        "rew": _r(obs["reward"]),
        "pen": _r(obs["penalty"]),
        "art": _r(obs["artifact"]),
        "flag": [int(v) for v in obs["flag"]],
    }
    lat = log.get("latent")
    lb = None
    if lat:
        skill = np.asarray(lat["samples"]["skill"], dtype=float)
        sd = np.empty(n)
        for b in blocks:
            sd[b["start"] : b["stop"]] = b["baseline_sd"]
        s["skill_z"] = _r(skill / sd)
        s["fat"] = _r(lat["samples"]["fatigue"])
        s["short"] = [int(v > 0) for v in lat["samples"]["shortcut"]]
        lb = lat["blocks"]
    return {"name": name, "meta": log["meta"], "n": n, "blocks": out_blocks, "s": s, "lb": lb}


def build_replay(log_paths: list[str | Path], out: str | Path) -> Path:
    if not 1 <= len(log_paths) <= 2:
        raise ValueError("give one log, or two logs of the same subject")
    logs = [read_log(p) for p in log_paths]
    if len(logs) == 2:
        a, b = logs[0]["meta"], logs[1]["meta"]
        if a["subject_id"] != b["subject_id"] or logs[0]["latent"]["params"] != logs[1]["latent"]["params"]:
            raise ValueError("comparison needs two runs of the same subject (same subject id and parameters)")
    names = []
    for lg in logs:
        m = lg["meta"]
        names.append(f"{m['policy']} · subject {m['subject_id']} · seed {m['seed']}")
    if len(names) == 2 and names[0] == names[1]:
        names = [f"{nm} ({Path(p).name})" for nm, p in zip(names, log_paths)]
    runs = [_run_payload(lg, nm) for lg, nm in zip(logs, names)]
    first_fb = next(b["start"] for b in logs[0]["blocks"] if b["type"] == "feedback")
    meta = logs[0]["meta"]
    payload = {
        "dt": meta["dt"],
        "art_thr": logs[0]["config"]["sim"]["artifact_threshold"],
        "start_index": max(0, first_fb - int(10 / meta["dt"])),
        "subtitle": (
            f"Subject {meta['subject_id']} ({meta['structure']} model), {meta['n_samples'] * meta['dt'] / 60:.0f} min over "
            f"{logs[0]['blocks'][-1]['session'] + 1} sessions. Simulated data from a research sandbox; not clinical."
        ),
        "runs": runs,
    }
    blob = base64.b64encode(gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), mtime=0)).decode()
    template = resources.files("nfsim").joinpath("replay_template.html").read_text(encoding="utf-8")
    title = "nfsim replay: " + " vs ".join(names)
    html = template.replace("__TITLE__", title).replace("__PAYLOAD__", blob)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
