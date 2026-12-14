#!/usr/bin/env python3
"""Sample Route-A1 cgroup RAM and all eight vGPU allocations without touching experiment outputs."""
from __future__ import annotations

import csv
import json
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path


def _read_number(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (FileNotFoundError, ValueError, PermissionError):
        return None


def _memory() -> dict:
    v1 = Path("/sys/fs/cgroup/memory")
    if (v1 / "memory.usage_in_bytes").exists():
        stat = {}
        for line in (v1 / "memory.stat").read_text().splitlines():
            key, value = line.split()
            stat[key] = int(value)
        return {
            "usage_bytes": _read_number(v1 / "memory.usage_in_bytes"),
            "anon_rss_bytes": stat.get("total_rss", stat.get("rss")),
            "file_cache_bytes": stat.get("total_cache", stat.get("cache")),
            "failcnt": _read_number(v1 / "memory.failcnt"),
            "limit_bytes": _read_number(v1 / "memory.limit_in_bytes"),
            "cgroup_version": 1,
        }
    v2 = Path("/sys/fs/cgroup")
    stat = {}
    for line in (v2 / "memory.stat").read_text().splitlines():
        key, value = line.split()
        stat[key] = int(value)
    max_text = (v2 / "memory.max").read_text().strip()
    return {
        "usage_bytes": _read_number(v2 / "memory.current"),
        "anon_rss_bytes": stat.get("anon"),
        "file_cache_bytes": stat.get("file"),
        "failcnt": None,
        "limit_bytes": int(max_text) if max_text.isdigit() else None,
        "cgroup_version": 2,
    }


def _gpus() -> dict:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    out = {}
    for line in result.stdout.splitlines():
        index, used, total, util = (part.strip() for part in line.split(","))
        if int(index) >= 8:
            continue
        for key, value in (("used_mib", used), ("total_mib", total), ("util_pct", util)):
            out[f"gpu{index}_{key}"] = int(value)
    return out


def monitor(stop: threading.Event, csv_path: Path, summary_path: Path, interval: int) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp_utc", "cgroup_version", "cgroup_usage_bytes",
        "anon_rss_bytes", "file_cache_bytes", "cgroup_failcnt", "cgroup_limit_bytes",
    ]
    for index in range(8):
        fields.extend((f"gpu{index}_used_mib", f"gpu{index}_total_mib", f"gpu{index}_util_pct"))
    summary = {
        "sample_interval_seconds": interval,
        "scope": "whole cgroup, including retriever and filesystem cache",
        "samples": 0,
        "observed_peak_cgroup_usage_bytes": 0,
        "observed_peak_anon_rss_bytes": 0,
        "observed_peak_file_cache_bytes": 0,
        "gpu_peak_used_mib": {str(i): 0 for i in range(8)},
        "gpu_peak_util_pct": {str(i): 0 for i in range(8)},
        "cgroup_failcnt_start": None,
        "cgroup_failcnt_end": None,
        "errors": [],
    }
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        while True:
            timestamp = datetime.now(timezone.utc).isoformat()
            try:
                ram = _memory()
                gpu = _gpus()
                row = {
                    "timestamp_utc": timestamp,
                    "cgroup_version": ram["cgroup_version"],
                    "cgroup_usage_bytes": ram["usage_bytes"],
                    "anon_rss_bytes": ram["anon_rss_bytes"],
                    "file_cache_bytes": ram["file_cache_bytes"],
                    "cgroup_failcnt": ram["failcnt"],
                    "cgroup_limit_bytes": ram["limit_bytes"],
                    **gpu,
                }
                writer.writerow(row)
                stream.flush()
                summary["samples"] += 1
                if summary["cgroup_failcnt_start"] is None:
                    summary["cgroup_failcnt_start"] = ram["failcnt"]
                summary["cgroup_failcnt_end"] = ram["failcnt"]
                for key, field in (
                    ("observed_peak_cgroup_usage_bytes", "usage_bytes"),
                    ("observed_peak_anon_rss_bytes", "anon_rss_bytes"),
                    ("observed_peak_file_cache_bytes", "file_cache_bytes"),
                ):
                    summary[key] = max(summary[key], ram[field] or 0)
                for index in range(8):
                    for dest, source in (("gpu_peak_used_mib", "used_mib"),
                                         ("gpu_peak_util_pct", "util_pct")):
                        summary[dest][str(index)] = max(
                            summary[dest][str(index)], gpu.get(f"gpu{index}_{source}", 0)
                        )
            except Exception as exc:
                summary["errors"].append(f"{timestamp}: {type(exc).__name__}: {exc}")
            if stop.wait(interval):
                break
    summary["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
    tmp = summary_path.with_name(summary_path.name + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp.replace(summary_path)
