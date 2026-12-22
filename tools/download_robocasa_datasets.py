#!/usr/bin/env python3
"""Download RoboCasa365 demonstration datasets (LeRobot format) to robocasa.macros.DATASET_BASE_PATH, safely.

    .venv-robocasa/bin/python tools/download_robocasa_datasets.py --split target --source human [--tasks A B] [--dry-run]

Same archives, registry and destination layout as external/robocasa365/robocasa/scripts/download_datasets.py
(<base>/v1.0/<split>/<atomic|composite>/<Task>/<date>/lerobot), but resumable and verified:
  * the archive is fetched with ``curl -C -`` (resume) into ``.<name>.tar.part`` and its size is checked against the size
    the server reports before anything is extracted;
  * extraction goes to a temporary directory that is renamed into place only when complete, then a
    ``.download_complete`` marker (archive key and size) is written and the archive is removed;
  * a destination without the marker is treated as incomplete and redone (the official script would skip it).
One archive at a time. Re-running skips everything that has a marker.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def direct_url(shared_url: str) -> str:
    return f"{shared_url.split('/s/')[0]}/shared/static/{shared_url.rstrip('/').split('/')[-1]}.tar"


def remote_size(url: str) -> int:
    out = subprocess.run(
        ["curl", "-sL", "--max-time", "60", "-r", "0-0", "-D", "-", "-o", os.devnull, url],
        capture_output=True,
        text=True,
    ).stdout
    sizes = [l.split("/")[-1].strip() for l in out.splitlines() if l.lower().startswith("content-range")]
    if not sizes or not sizes[-1].isdigit():
        raise RuntimeError(f"no size reported for {url}")
    return int(sizes[-1])


def log(msg: str) -> None:
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", nargs="+", default=["target"], choices=["pretrain", "target"])
    ap.add_argument("--source", nargs="+", default=["human"], choices=["human", "mimicgen"])
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    import robocasa
    from robocasa.macros import DATASET_BASE_PATH
    from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS
    from robocasa.utils.dataset_registry_utils import get_ds_meta

    if DATASET_BASE_PATH is None:
        raise SystemExit("set DATASET_BASE_PATH in robocasa/macros_private.py first (otherwise data lands in the repo)")
    base = Path(DATASET_BASE_PATH) / "v1.0"
    links = json.loads((Path(robocasa.__path__[0]) / "models/assets/box_links/box_links_ds.json").read_text())
    tasks = args.tasks or list(ATOMIC_TASK_DATASETS) + list(COMPOSITE_TASK_DATASETS)
    items = []
    for task in tasks:
        for sp in args.split:
            for src in args.source:
                meta = get_ds_meta(task=task, source="mg" if src == "mimicgen" else src, split=sp)
                if meta is None or meta.get("path") is None:
                    continue
                dst = Path(meta["path"])
                rel = dst.relative_to(base)
                key = str(rel.parent / f"{rel.name}.tar")
                if key not in links:
                    log(f"NO LINK {key}")
                    continue
                items.append((key, direct_url(links[key]), dst))
    log(f"{len(items)} datasets -> {base}")
    done = total = failed = 0
    for i, (key, url, dst) in enumerate(items, 1):
        marker = dst / ".download_complete"
        if marker.exists():
            done += 1
            continue
        try:
            size = remote_size(url)
        except Exception as exc:  # noqa: BLE001
            log(f"[{i}/{len(items)}] {key}: FAILED ({exc})")
            failed += 1
            continue
        total += size
        if args.dry_run:
            log(f"[{i}/{len(items)}] would download {key} ({size / 1e9:.2f} GB) -> {dst}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.parent / f".{dst.name}.tar.part"
        ok = False
        for attempt in range(5):
            subprocess.run(
                [
                    "curl",
                    "-sSL",
                    "-C",
                    "-",
                    "--retry",
                    "5",
                    "--retry-delay",
                    "15",
                    "--connect-timeout",
                    "30",
                    "-o",
                    str(part),
                    url,
                ]
            )
            if part.exists() and part.stat().st_size == size:
                ok = True
                break
            if part.exists() and part.stat().st_size > size:  # cannot be a prefix of the archive: start over
                part.unlink()
            log(
                f"[{i}/{len(items)}] {key}: attempt {attempt + 1} has {part.stat().st_size if part.exists() else 0} of {size} bytes"
            )
            time.sleep(20)
        if not ok:
            log(f"[{i}/{len(items)}] {key}: FAILED (incomplete download kept as {part.name} for resume)")
            failed += 1
            continue
        tmp = dst.parent / f".extract_{dst.name}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        with tarfile.open(part, "r") as tar:
            tar.extractall(path=tmp, filter="data")
        inner = tmp / dst.name
        if not inner.is_dir():
            log(
                f"[{i}/{len(items)}] {key}: FAILED (archive has no top-level '{dst.name}/': {sorted(p.name for p in tmp.iterdir())[:5]})"
            )
            failed += 1
            continue
        shutil.rmtree(dst, ignore_errors=True)  # an unmarked destination is incomplete
        inner.rename(dst)
        shutil.rmtree(tmp, ignore_errors=True)
        n_files = sum(1 for _ in dst.rglob("*") if _.is_file())
        marker.write_text(
            json.dumps({"key": key, "archive_bytes": size, "files": n_files, "finished": time.strftime("%F %T")}) + "\n"
        )
        part.unlink()
        done += 1
        log(f"[{i}/{len(items)}] {key}: done ({size / 1e9:.2f} GB archive, {n_files} files)")
    log(
        f"SUMMARY complete {done}/{len(items)}, failed {failed}"
        + (f", to download {total / 1e9:.1f} GB" if args.dry_run else "")
    )
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
