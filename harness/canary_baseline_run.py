"""Baseline run for one canary model.

The daily canary (harness.runner --mode canary) compares each probe with
canary/baselines.json. The three original canary models take their
baselines from the committed study-2 confirmatory runs. A canary-only model
(CANARY_ONLY_MODELS in harness.config) belongs to no study, so its baseline
comes from a dedicated run of exactly the cells the canary probes for it:
same cells, same cell ids, same request bytes, same record shape, with
`--repeats N` calls per cell in place of the daily 10 / 3 / 3.

Run files are named `canary-baseline-<model>-<stamp>.*`, never
`canary-canary-*`, so the daily script's `runs/canary-canary-*.jsonl`
lookup cannot pick one up. Records carry mode "canary-baseline".

Usage (repo root; a live run needs the runner's SDKs, so the repo venv):
  python3 -m harness.canary_baseline_run --model opus-5-6 --repeats 100 --dry-run
  python3 -m harness.canary_baseline_run --model opus-5-6 --repeats 100
  python3 -m harness.canary_baselines \
      --merge-model opus-5-6 runs/canary-baseline-opus-5-6-<stamp>.jsonl

--dry-run prints the plan (cells, model ids, request hashes, counts, the
file names a live run would write) and returns before any client is built:
no network call, no credential lookup, nothing written.

--planes narrows a run to some of the model's canary planes, for adding a
door later without re-running the ones already baselined.

A model invoked on Bedrock inside a project (`bedrock_project_env` in
harness.config) reads the project id from that environment variable. The
plan prints the variable's NAME, a live run that lacks it stops before the
first call, and its value is never printed or recorded.

Exit codes follow the runner: 0 clean · 1 per-call failures recorded ·
2 incomplete run · 3 missing credential or setting.
"""
import argparse
import json
import os
import random

from harness.config import (
    CANARY,
    REGION,
    WINDOWS,
    canary_cells,
    canary_planes,
)
from harness.runner import (
    Engine,
    bedrock_project_envs,
    canary_cell_items,
    git_head,
    missing_bedrock_project_envs,
    missing_plane_credentials,
    schedule_digest,
    summary_is_complete,
    utc_now_iso,
    utc_stamp,
)

MODE = "canary-baseline"

# What a live run needs per plane, by NAME only (see harness.planes).
PLANE_REQUIREMENTS = {
    "bedrock": "AWS credentials (default chain) with bedrock-runtime access",
    "p_aws": "ANTHROPIC_AWS_WORKSPACE_ID + AWS credentials (default chain, SigV4)",
    "anthropic_api": "ANTHROPIC_API_KEY (run-scoped)",
}


def baseline_run_name(model_key, stamp):
    return f"{MODE}-{model_key}-{stamp}"


def resolve_planes(model_key, planes=None):
    """Planes of one baseline run, in canary order. None means every plane
    the canary probes for the model; a narrower list must be a subset of
    those, so a baseline can never hold a cell the canary does not probe."""
    allowed = canary_planes(model_key)
    if planes is None:
        return allowed
    wanted = tuple(planes)
    unknown = [plane for plane in wanted if plane not in allowed]
    if unknown or not wanted:
        raise ValueError(
            f"planes for {model_key} must be a non-empty subset of {allowed} "
            f"(got {wanted})"
        )
    return tuple(plane for plane in allowed if plane in wanted)


def build_baseline_schedule(model_key, repeats, planes=None):
    """Unshuffled baseline schedule: the model's canary cells, `repeats`
    items each, built by the same function as the daily canary's items."""
    if model_key not in CANARY["models"]:
        raise ValueError(
            f'{model_key} is not a canary model {CANARY["models"]}'
        )
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1 (got {repeats})")
    wanted = resolve_planes(model_key, planes)
    items = []
    for cell, _daily_n in canary_cells(model_key):
        if cell["plane"] in wanted:
            items.extend(canary_cell_items(cell, repeats))
    return items


def shuffled(items, seed):
    """Seeded shuffle of a copy: the ordering control, as in the runner."""
    schedule = list(items)
    random.Random(seed).shuffle(schedule)
    return schedule


def plan_lines(model_key, repeats, planes, out_dir, seed):
    """Human-readable plan for --dry-run. Pure: config and hashing only."""
    wanted = resolve_planes(model_key, planes)
    items = build_baseline_schedule(model_key, repeats, wanted)
    by_cell = {}
    for it in items:
        entry = by_cell.setdefault(
            it["cell"], {"n": 0, "model_id": it["model_id"], "sha": it["sha"]}
        )
        entry["n"] += 1
    daily = sum(
        n for cell, n in canary_cells(model_key) if cell["plane"] in wanted
    )
    lines = [
        "BASELINE PLAN (dry run: no client built, no network call, "
        "nothing written)",
        f"model: {model_key}   planes: {', '.join(wanted)}   "
        f"repeats per cell: {repeats}",
        f"cells: {len(by_cell)}   calls: {len(items)}   "
        f"(the daily canary makes {daily} calls on these cells)",
    ]
    for cell, entry in by_cell.items():
        lines.append(
            f"  {cell}  x{entry['n']}  model_id={entry['model_id']}  "
            f"request_sha256={entry['sha']}"
        )
    per_plane = {plane: 0 for plane in wanted}
    for it in items:
        per_plane[it["plane"]] += 1
    lines.append(
        "calls per plane: "
        + ", ".join(f"{plane} {n}" for plane, n in per_plane.items())
    )
    lines.append(
        f"schedule sha256 (seed {seed}): "
        f"{schedule_digest(shuffled(items, seed))}"
    )
    stem = os.path.join(out_dir, baseline_run_name(model_key, "<utc-stamp>"))
    lines.append(
        f"a live run writes: {stem}.jsonl + .manifest.json + .done.json"
    )
    lines.append("a live run needs (names only):")
    for plane in wanted:
        lines.append(f"  {plane}: {PLANE_REQUIREMENTS[plane]}")
    for name, ids in bedrock_project_envs(items).items():
        lines.append(
            f"  bedrock: {name} (Bedrock project id for {', '.join(ids)}, "
            f"sent as a signed header)"
        )
    return lines


def _caller_identity():
    """Best-effort AWS caller identity for the manifest, as the runner
    records it; provenance never blocks a run."""
    try:
        import boto3

        ident = boto3.client("sts").get_caller_identity()
        return {
            "aws_account": ident.get("Account"),
            "caller_arn": ident.get("Arn"),
        }
    except Exception as err:
        return {"aws_account": None, "identity_error": str(err)[:200]}


def run_baseline(
    model_key,
    repeats,
    planes=None,
    out_dir="runs",
    window="control",
    concurrency=4,
    seed=20260727,
    plane_clients=None,
    identity=None,
    stamp=None,
):
    """Execute one baseline run and return (exit_code, run_name).

    `plane_clients` and `identity` are injectable so the whole path runs in
    tests against stub planes; left as None, the Engine builds the real
    clients and the caller identity is looked up like the runner does."""
    wanted = resolve_planes(model_key, planes)
    schedule = shuffled(
        build_baseline_schedule(model_key, repeats, wanted), seed
    )
    cells = sorted({it["cell"] for it in schedule})
    run_name = baseline_run_name(model_key, stamp or utc_stamp())

    if plane_clients is None:
        missing = missing_plane_credentials({it["plane"] for it in schedule})
        missing_projects = missing_bedrock_project_envs(schedule)
        if missing or missing_projects:
            for name in missing:
                print(f"MISSING CREDENTIAL: {name}", flush=True)
            for name in missing_projects:
                print(f"MISSING SETTING: {name}", flush=True)
            return 3, run_name

    manifest = {
        "run_name": run_name,
        "mode": MODE,
        "baseline_model": model_key,
        "repeats_per_cell": repeats,
        "window": window,
        "window_definition": WINDOWS[window],
        "seed": seed,
        "concurrency": concurrency,
        "region": REGION,
        "n_items": len(schedule),
        "n_cells": len(cells),
        "cells": cells,
        "schedule_sha256": schedule_digest(schedule),
        "request_sha_by_cell": sorted(
            {(it["cell"], it["sha"]) for it in schedule}
        ),
        "git_head": git_head(),
        "created_utc": utc_now_iso(),
        "dry_run": False,
        "schema": 2,
        "planes": sorted({it["plane"] for it in schedule}),
    }
    project_envs = bedrock_project_envs(schedule)
    if project_envs:
        # Variable NAMES only; the project id is never recorded.
        manifest["bedrock_project_env"] = project_envs
    manifest.update(_caller_identity() if identity is None else identity)

    os.makedirs(out_dir, exist_ok=True)
    with open(
        os.path.join(out_dir, f"{run_name}.manifest.json"), "w",
        encoding="utf-8",
    ) as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)

    out_path = os.path.join(out_dir, f"{run_name}.jsonl")
    print(f"run: {run_name}  items: {len(schedule)}  cells: {len(cells)}")
    print(f"records -> {out_path}")
    engine = Engine(
        schedule,
        out_path,
        concurrency,
        seed,
        run_info={"window": window, "mode": MODE, "run_name": run_name},
        plane_clients=plane_clients,
    )
    summary = engine.run()

    complete = summary_is_complete(summary, len(schedule))
    with open(
        os.path.join(out_dir, f"{run_name}.done.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(
            {
                **summary,
                "complete": complete,
                "finished_utc": utc_now_iso(),
                "run_name": run_name,
            },
            fh,
            indent=2,
            sort_keys=True,
        )
    print(f"finished: {summary}")
    if not complete:
        print(
            f"INCOMPLETE RUN: done={summary['done']} of {len(schedule)} "
            f"expected, fatal={summary['fatal_worker_errors']}",
            flush=True,
        )
        return 2, run_name
    return (1 if summary["failures"] else 0), run_name


def main():
    parser = argparse.ArgumentParser(
        description="Baseline run for one canary model"
    )
    parser.add_argument("--model", required=True, choices=CANARY["models"])
    parser.add_argument("--repeats", required=True, type=int,
                        help="calls per cell")
    parser.add_argument("--planes",
                        help="comma-separated subset of the model's canary "
                             "planes (default: all of them)")
    parser.add_argument("--window", default="control",
                        choices=sorted(WINDOWS.keys()))
    parser.add_argument("--out", default="runs")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    planes = None
    if args.planes is not None:
        planes = [p.strip() for p in args.planes.split(",") if p.strip()]
    try:
        resolve_planes(args.model, planes)
        if args.repeats < 1:
            raise ValueError(f"repeats must be >= 1 (got {args.repeats})")
    except ValueError as err:
        print(f"ERROR: {err}")
        return 2

    if args.dry_run:
        for line in plan_lines(
            args.model, args.repeats, planes, args.out, args.seed
        ):
            print(line)
        return 0

    rc, _run_name = run_baseline(
        args.model,
        args.repeats,
        planes=planes,
        out_dir=args.out,
        window=args.window,
        concurrency=args.concurrency,
        seed=args.seed,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
