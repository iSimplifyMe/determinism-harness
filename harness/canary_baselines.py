"""Canary baselines: computed from the committed study-2 confirmatory runs.

The daily canary (design doc 2026-07-30, owner-approved) compares each
probe run against per-cell baselines derived from public confirmatory
data — fence rates, semantic goldens, the known byte-variant corpus,
label distributions, response-model identities, and latency medians.
Deterministic code, stdlib only; the emitted canary/baselines.json is
committed, so every alarm threshold is itself checkable.

Inputs are the study-2 confirmatory full windows (non-streamed,
deterministic-config cells only; positive controls, streamed arms, and
padded-extraction cells are excluded).

Usage:
  python3 -m harness.canary_baselines \
      runs/low-study2-full-*.jsonl runs/peak-study2-full-*.jsonl \
      --out canary/baselines.json

Canary-only models (added 2026-12-22). A model the canary probes that is in
no study (CANARY_ONLY_MODELS in harness.config) has no study-2 records, so
its baseline comes from a dedicated run (harness.canary_baseline_run) and is
MERGED into the committed file instead of rebuilding it:

  python3 -m harness.canary_baselines --merge-model opus-5-6 \
      runs/canary-baseline-opus-5-6-<stamp>.jsonl [--dry-run]

A merge adds only that model's cells and its response_models entry, appends
the run files to generated_from and one dated entry to notes, and leaves
every existing cell and every other top-level value byte-identical
(generated_utc included: it keeps dating the study-2 build). It refuses to
overwrite a cell that already has a baseline, to merge a cell thinner than
--min-n, and to merge a run whose modal extraction answer is not the
committed golden. The study-2 rebuild above knows nothing about merged
models or notes: never run it over a file that carries them.

After a merge the command also judges the baseline run by the file it just
produced. Baselines absorb what a model usually does; they do not absorb
an off-set label, a wrong extraction value or a reply that does not parse,
which the analyzer alarms on whatever the baseline says. Seeing one of
those in the baseline run is a preview of a RED day.

Merge exit codes: 0 merged, every canary cell of the model has a baseline
and the baseline run is not RED against the merged file · 1 written, but
the canary probes cells of the model that still have no baseline, or the
baseline run itself is RED against the merged file · 2 refused, nothing
written.
"""
import argparse
import copy
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone

from analysis.latency_fingerprint import percentile
from analysis.semantic_sj import parse_sj
from analysis.stats import binom_pmf
from harness.config import CANARY, canary_cells, cell_key2

CANARY_TASKS = ("structured_json", "extraction", "classification")
CANARY_ARMS = ("adaptive", "none")

# Thinnest per-cell baseline a merge accepts. The daily probe makes 10 calls
# on a structured-JSON cell; a baseline no larger than the probe cannot
# bound it, and a one-call smoke file must never become a baseline.
MERGE_MIN_N = 20

# The only top-level keys a merge may touch, and only by adding to them.
MERGE_TOUCHED_KEYS = ("cells", "response_models", "generated_from", "notes")


def binom_band(n, p, alpha=0.05):
    """Exact central binomial acceptance band [lo, hi]: each tail holds at
    most alpha/2 probability under Binomial(n, p)."""
    lo = 0
    cumulative = 0.0
    for k in range(n + 1):
        cumulative += binom_pmf(k, n, p)
        if cumulative <= alpha / 2:
            lo = k + 1
    hi = n
    cumulative = 0.0
    for k in range(n, -1, -1):
        cumulative += binom_pmf(k, n, p)
        if cumulative <= alpha / 2:
            hi = k - 1
    if hi < lo:
        hi = lo
    return lo, hi


def _eligible(record):
    if not record.get("ok") or record.get("stop_reason") != "end_turn":
        return False
    if record.get("meta_control") == "positive":
        return False
    if record.get("meta_task") not in CANARY_TASKS:
        return False
    if record.get("meta_thinking") not in CANARY_ARMS:
        return False
    if record.get("cell", "").endswith("|streamed"):
        return False
    return True


def build_baselines(records):
    grouped = defaultdict(list)
    response_models = defaultdict(set)
    extraction_texts = Counter()
    for record in records:
        if not _eligible(record):
            continue
        grouped[record["cell"]].append(record)
        if record.get("response_model"):
            response_models[record["meta_model"]].add(record["response_model"])
        if record["meta_task"] == "extraction":
            extraction_texts[record["text"].strip()] += 1

    cells = {}
    for cell in sorted(grouped):
        recs = grouped[cell]
        task = recs[0]["meta_task"]
        entry = {
            "n": len(recs),
            "task": task,
            "latency_ms_p50": percentile(
                [r["latency_ms"] for r in recs if r.get("latency_ms")], 50
            ),
        }
        if task == "structured_json":
            modes = Counter()
            goldens = Counter()
            corpus = set()
            for r in recs:
                mode, sem = parse_sj(r["text"])
                modes[mode] += 1
                corpus.add(r["text_sha256"])
                if sem is not None:
                    goldens[sem] += 1
            parsed = modes["strict"] + modes["fenced"]
            entry.update({
                "fence_rate": modes["fenced"] / parsed if parsed else 0.0,
                "parse_fail_count": modes["fail"],
                "sj_semantic_goldens": sorted(goldens),
                "byte_sha_corpus": sorted(corpus),
            })
        elif task == "classification":
            labels = Counter(r["text"].strip() for r in recs)
            golden, _count = labels.most_common(1)[0]
            entry.update({
                "label_counts": dict(labels),
                "golden_label": golden,
                "flip_rate": 1.0 - labels[golden] / len(recs),
            })
        cells[cell] = entry

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "extraction_golden": (
            extraction_texts.most_common(1)[0][0] if extraction_texts else None
        ),
        "response_models": {
            model: sorted(ids) for model, ids in response_models.items()
        },
        "cells": cells,
    }


class BaselineMergeError(ValueError):
    """A merge that would change existing baselines or cannot be trusted."""


def serialize_baselines(baselines):
    """The committed canary/baselines.json, byte for byte: 2-space indent,
    sorted keys, ASCII escapes, one trailing newline. (The study-2 build in
    main() writes no trailing newline; the committed file has carried one
    since the 2026-08-31 edit, and merges keep that form.)"""
    return json.dumps(baselines, indent=2, sort_keys=True) + "\n"


def _same(a, b):
    """Equal as serialized, so 1 vs 1.0 counts as a difference."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def assert_only_additions(existing, merged, model_key):
    """Raise unless `merged` is `existing` plus additions for ONE model: new
    `<model>|...` cells, ids added to that model's response_models entry,
    paths appended to generated_from, new notes. Nothing else may differ."""
    problems = []
    for key in existing:
        if key in MERGE_TOUCHED_KEYS:
            continue
        if key not in merged or not _same(existing[key], merged[key]):
            problems.append(f"top-level {key}")
    for key in merged:
        if key not in existing and key not in MERGE_TOUCHED_KEYS:
            problems.append(f"new top-level key {key}")
    old_cells = existing.get("cells", {})
    new_cells = merged.get("cells", {})
    for cell, entry in old_cells.items():
        if cell not in new_cells or not _same(entry, new_cells[cell]):
            problems.append(f"cell {cell}")
    for cell in new_cells:
        if cell not in old_cells and cell.split("|")[0] != model_key:
            problems.append(f"new cell of another model {cell}")
    old_models = existing.get("response_models", {})
    new_models = merged.get("response_models", {})
    for model, ids in old_models.items():
        if model == model_key:
            if not set(ids) <= set(new_models.get(model, [])):
                problems.append(f"response_models {model} lost an id")
        elif model not in new_models or not _same(ids, new_models[model]):
            problems.append(f"response_models {model}")
    for model in new_models:
        if model not in old_models and model != model_key:
            problems.append(f"new response_models entry {model}")
    old_from = list(existing.get("generated_from", []))
    if list(merged.get("generated_from", []))[:len(old_from)] != old_from:
        problems.append("generated_from")
    for key, text in existing.get("notes", {}).items():
        if merged.get("notes", {}).get(key) != text:
            problems.append(f"notes {key}")
    if problems:
        raise BaselineMergeError(
            "merge would change existing baselines: " + "; ".join(problems)
        )


def _exclusion_reason(record):
    """Why a record is not baseline-eligible (see _eligible)."""
    if not record.get("ok"):
        return "transport_failure"
    stop = record.get("stop_reason")
    if stop == "refusal":
        category = (record.get("stop_details") or {}).get("category")
        return f"refusal:{category or 'none'}"
    if stop != "end_turn":
        return f"stop_reason={stop}"
    return "not_a_canary_cell"


def merge_model_baselines(existing, records, model_key, source_paths,
                          merged_utc=None, min_n=MERGE_MIN_N):
    """Add ONE model's cells and response_models entry to committed
    baselines and leave everything else as it is.

    `existing` is the parsed canary/baselines.json (not mutated); `records`
    are run records, of which only those with meta_model == model_key are
    used; `source_paths` are appended to generated_from. Cell entries come
    from build_baselines(), the same code that produced the study-2 cells.

    Returns (merged, summary). Raises BaselineMergeError, changing nothing,
    when a cell of the model already has a baseline, a cell has fewer than
    `min_n` eligible records, the run's modal extraction answer differs
    from the committed golden, or no response model id was observed."""
    merged_utc = merged_utc or datetime.now(timezone.utc)
    model_records = [r for r in records if r.get("meta_model") == model_key]
    if not model_records:
        raise BaselineMergeError(f"no records for model {model_key}")
    stray = sorted({
        str(r.get("cell")) for r in model_records
        if str(r.get("cell", "")).split("|")[0] != model_key
    })
    if stray:
        raise BaselineMergeError(
            f"records of {model_key} carry cells of another model: {stray}"
        )

    eligible = [r for r in model_records if _eligible(r)]
    excluded = Counter()
    for record in model_records:
        if not _eligible(record):
            excluded[(record["cell"], _exclusion_reason(record))] += 1

    built = build_baselines(model_records)
    new_cells = built["cells"]
    seen_cells = sorted({r["cell"] for r in model_records})
    thin = {
        cell: new_cells.get(cell, {}).get("n", 0) for cell in seen_cells
        if new_cells.get(cell, {}).get("n", 0) < min_n
    }
    if thin:
        raise BaselineMergeError(
            f"cells with fewer than {min_n} eligible records: {thin}"
        )
    if not new_cells:
        raise BaselineMergeError(f"no eligible records for {model_key}")
    clash = sorted(set(new_cells) & set(existing.get("cells", {})))
    if clash:
        raise BaselineMergeError(
            f"cells already have a baseline (not overwritten): {clash}"
        )
    golden = existing.get("extraction_golden")
    run_golden = built["extraction_golden"]
    if golden is not None and run_golden is not None and run_golden != golden:
        raise BaselineMergeError(
            f"modal extraction answer {run_golden!r} is not the committed "
            f"golden {golden!r}: the canary would be RED on every "
            f"extraction call of {model_key}"
        )
    extraction = [r for r in eligible if r["meta_task"] == "extraction"]
    off_golden = sum(1 for r in extraction if r["text"].strip() != golden)
    old_ids = existing.get("response_models", {}).get(model_key, [])
    ids = sorted(
        set(old_ids) | set(built["response_models"].get(model_key, []))
    )
    if not ids:
        raise BaselineMergeError(
            f"no response model id observed for {model_key}"
        )
    old_from = list(existing.get("generated_from", []))
    added_from = [p for p in sorted(source_paths) if p not in old_from]

    counts = sorted(entry["n"] for entry in new_cells.values())
    excluded_text = "none" if not excluded else "; ".join(
        f"{count} x {reason} in {cell}"
        for (cell, reason), count in sorted(excluded.items())
    )
    note_key = (
        f"canary_only_{model_key}_{merged_utc.strftime('%Y%m%dT%H%M%SZ')}"
    )
    if note_key in existing.get("notes", {}):
        raise BaselineMergeError(f"notes entry {note_key} already exists")
    note = (
        f"Canary-only model {model_key} (in no study grid): "
        f"{len(new_cells)} cells and its response_models entry merged "
        f"{merged_utc.isoformat()} from {', '.join(sorted(source_paths))}. "
        f"Eligible n per cell {counts[0]}-{counts[-1]} ({len(eligible)} of "
        f"{len(model_records)} records; excluded: {excluded_text}). "
        f"Pre-existing cells, extraction_golden, generated_utc and the "
        f"other response_models entries are unchanged; generated_utc still "
        f"dates the study-2 build."
    )

    merged = copy.deepcopy(existing)
    cells = merged.setdefault("cells", {})
    for cell in sorted(new_cells):
        cells[cell] = new_cells[cell]
    merged.setdefault("response_models", {})[model_key] = ids
    merged["generated_from"] = old_from + added_from
    merged.setdefault("notes", {})[note_key] = note
    assert_only_additions(existing, merged, model_key)

    summary = {
        "model": model_key,
        "records_in": len(records),
        "records_model": len(model_records),
        "eligible": len(eligible),
        "excluded": {
            f"{cell} {reason}": count
            for (cell, reason), count in sorted(excluded.items())
        },
        "cells_added": sorted(new_cells),
        "response_models": ids,
        "extraction_n": len(extraction),
        "extraction_off_golden": off_golden,
        "generated_from_added": added_from,
        "note_key": note_key,
        "existing_cells": len(existing.get("cells", {})),
    }
    return merged, summary


def missing_canary_cells(baselines, model_key):
    """Cells the canary probes for a model (per harness.config) that have
    no baseline in `baselines`. Empty means full coverage."""
    cells = baselines.get("cells", {})
    return [
        cell_key2(cell) for cell, _n in canary_cells(model_key)
        if cell_key2(cell) not in cells
    ]


def baseline_self_check(merged, records, model_key):
    """RED findings of the analyzer on the baseline run itself, judged by
    the baselines it produced. Baselines absorb what a model usually does
    (goldens, labels, byte variants), never what the analyzer alarms on
    regardless of them: an off-set label, a wrong extraction value, a
    reply that does not parse or breaks the schema. Any of those in the
    baseline run is a preview of a RED day."""
    # Imported here: analysis.analyze_canary imports this module.
    from analysis.analyze_canary import evaluate_canary

    eligible = [
        r for r in records
        if r.get("meta_model") == model_key and _eligible(r)
    ]
    return evaluate_canary(eligible, merged)["red"]


def _load_records(paths):
    records = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def _provenance_path(path):
    """A run file's path as committed in generated_from: relative to the
    working directory (the repo root), forward slashes. A file outside it
    is refused, because the path would not resolve for a reader of the
    public file."""
    rel = os.path.relpath(os.path.abspath(path), os.getcwd())
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        raise BaselineMergeError(
            f"{path} is outside the working directory: merge from the repo "
            f"root with the run file under it (runs/...)"
        )
    return rel.replace(os.sep, "/")


def _describe_cell(cell, entry):
    line = f"    {cell}  n={entry['n']}"
    if entry["task"] == "structured_json":
        line += (
            f"  fence_rate={entry['fence_rate']:.3f}"
            f"  goldens={len(entry['sj_semantic_goldens'])}"
            f"  byte_variants={len(entry['byte_sha_corpus'])}"
            f"  parse_fails={entry['parse_fail_count']}"
        )
    elif entry["task"] == "classification":
        line += f"  labels={entry['label_counts']}"
    return line


def merge_main(args):
    """--merge-model: read the committed file, merge one model, write it
    back in the committed serialization. Nothing is written on a refusal
    or with --dry-run."""
    model_key = args.merge_model
    if model_key not in CANARY["models"]:
        print(f"REFUSED: {model_key} is not a canary model {CANARY['models']}")
        return 2
    try:
        with open(args.out, "rb") as fh:
            raw = fh.read()
        existing = json.loads(raw)
    except (OSError, ValueError) as err:
        print(f"REFUSED: cannot read baselines {args.out}: {err}")
        return 2
    if serialize_baselines(existing).encode("ascii") != raw:
        print(
            f"REFUSED: {args.out} is not in the committed serialization "
            f"(indent 2, sorted keys, trailing newline); rewriting it would "
            f"change existing entries"
        )
        return 2
    try:
        sources = [_provenance_path(path) for path in args.paths]
        records = _load_records(args.paths)
        merged, summary = merge_model_baselines(
            existing, records, model_key, sources, min_n=args.min_n
        )
    except BaselineMergeError as err:
        print(f"REFUSED: {err}")
        return 2
    except (OSError, ValueError) as err:
        print(f"REFUSED: cannot read run records: {err}")
        return 2

    print(f"MERGE {model_key} -> {args.out}")
    print(
        f"  records: {summary['records_in']} read, "
        f"{summary['records_model']} of {model_key}, "
        f"{summary['eligible']} eligible"
    )
    for what, count in summary["excluded"].items():
        print(f"  excluded: {count} x {what}")
    print(f"  cells added ({len(summary['cells_added'])}):")
    for cell in summary["cells_added"]:
        print(_describe_cell(cell, merged["cells"][cell]))
        for golden in merged["cells"][cell].get("sj_semantic_goldens", []):
            print(f"      golden object: {golden}")
    print(f"  response_models[{model_key}]: {summary['response_models']}")
    print(
        f"  extraction: {summary['extraction_off_golden']} of "
        f"{summary['extraction_n']} eligible values differ from the golden "
        f"{existing.get('extraction_golden')!r}"
    )
    print(f"  generated_from += {summary['generated_from_added']}")
    print(f"  notes += {summary['note_key']}")
    print(
        f"  unchanged (verified): {summary['existing_cells']} existing "
        f"cells, extraction_golden, generated_utc, every other "
        f"response_models entry and note"
    )
    missing = missing_canary_cells(merged, model_key)
    red = baseline_self_check(merged, records, model_key)
    if args.dry_run:
        print("DRY RUN: nothing written")
    else:
        tmp_path = args.out + ".tmp"
        with open(tmp_path, "w", encoding="ascii", newline="\n") as fh:
            fh.write(serialize_baselines(merged))
        os.replace(tmp_path, args.out)
        print(f"written: {args.out}")
    if red:
        print(
            f"SELF-CHECK RED: judged by the merged file, the baseline run "
            f"itself raises {len(red)} RED findings. The daily canary "
            f"raises the same whenever the model does this again:"
        )
        for item in red[:10]:
            print(f"    {item['check']}: {item['detail']}")
        if len(red) > 10:
            print(f"    ... and {len(red) - 10} more")
    else:
        print("self-check: the baseline run is not RED against the merged file")
    if missing:
        print(
            f"INCOMPLETE COVERAGE: the canary probes {len(missing)} cells "
            f"of {model_key} that still have no baseline:"
        )
        for cell in missing:
            print(f"    {cell}")
        print(
            "  Baseline those planes, or narrow the model's `planes` in "
            "harness/config.py, before the canary runs on this file."
        )
    else:
        print(f"coverage: every canary cell of {model_key} has a baseline")
    return 1 if (red or missing) else 0


def main():
    parser = argparse.ArgumentParser(
        description="Compute canary baselines from study-2 confirmatory "
                    "runs, or merge one canary-only model's baseline run"
    )
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", default="canary/baselines.json")
    parser.add_argument("--merge-model", metavar="MODEL",
                        help="merge this canary model's cells from the given "
                             "baseline run files into --out, in place")
    parser.add_argument("--min-n", type=int, default=MERGE_MIN_N,
                        help="merge: fewest eligible records per cell "
                             f"(default {MERGE_MIN_N})")
    parser.add_argument("--dry-run", action="store_true",
                        help="merge: print the result, write nothing")
    args = parser.parse_args()
    if args.merge_model:
        return merge_main(args)

    records = _load_records(args.paths)
    if not records:
        print("ERROR: no records")
        return 2

    baselines = build_baselines(records)
    baselines["generated_from"] = sorted(args.paths)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(baselines, fh, indent=2, sort_keys=True)

    print(
        f"baselines: {len(baselines['cells'])} cells, extraction golden "
        f"{baselines['extraction_golden']!r} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
