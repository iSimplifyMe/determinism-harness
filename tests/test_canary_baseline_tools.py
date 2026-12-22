"""Baseline tooling for canary-only models: the baseline run and the merge.

A canary-only model has no study-2 records, so its baseline comes from a
dedicated run (harness.canary_baseline_run) merged into the committed
canary/baselines.json (harness.canary_baselines --merge-model). The merge
must add one model and change nothing else, byte for byte.

Stub planes, synthetic records, temp directories: no network, no SDK
client, no credential. Tests that could reach a live path replace
everything past the refusal with objects that fail the test if touched.

The tests run against the reference configuration of opus-5-6 (all three
planes, project variable set: tests/canary_reference.py). Two things are
checked against the configuration AS COMMITTED instead: the daily script's
variable check and the coverage of the committed baselines.
"""
import contextlib
import fnmatch
import hashlib
import io
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from unittest import mock

from analysis.analyze_canary import evaluate_canary
from harness import canary_baseline_run, canary_baselines, runner
from harness.canary_baseline_run import (
    baseline_run_name,
    build_baseline_schedule,
    resolve_planes,
    run_baseline,
)
from harness.canary_baselines import (
    BaselineMergeError,
    assert_only_additions,
    merge_model_baselines,
    missing_canary_cells,
    serialize_baselines,
)
from harness.config import (
    CANARY,
    CANARY_ONLY_MESSAGES_MODEL_IDS,
    CANARY_ONLY_MODELS,
    MODELS,
    PLANES,
    canary_cells,
    cell_key2,
)
from harness.runner import Engine, build_schedule
from harness.tasks import TASKS
from tests.canary_reference import (
    COMMITTED_PROJECT_ENVS,
    OPUS56,
    PROJECT_ENV,
    as_committed,
    reference_config,
)

_REFERENCE = reference_config()


def setUpModule():
    _REFERENCE.start()


def tearDownModule():
    _REFERENCE.stop()


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMITTED = os.path.join(ROOT, "canary", "baselines.json")
DAILY_SCRIPT = os.path.join(ROOT, "scripts", "canary_daily.sh")

# A model key that is in no committed file, so these tests keep meaning the
# same thing after the real opus-5-6 baseline is merged. It sorts between
# the existing keys everywhere, like opus-5-6 itself.
TEST_MODEL = "opus-5-6-test"
TEST_MODEL_ID = "claude-opus-5-6-test"
STAMP = "20261222T000000Z"
WHEN = datetime(2026, 12, 22, 18, 30, 0, tzinfo=timezone.utc)

SJ = {
    "sku": "CS220-BDG-K",
    "name": "Corvid CS-220 badge printer",
    "quantity_on_hand": 17,
    "unit_price_usd": 349.50,
    "reorder_threshold": 6,
    "in_stock": True,
}
GOOD_SJ = json.dumps(SJ)
ANSWERS = {
    TASKS["structured_json"]["prompt"]: GOOD_SJ,
    TASKS["extraction"]["prompt"]: "PO-83614-QN",
    TASKS["classification"]["prompt"]: "BILLING",
}
ANSWER_BY_TASK = {
    "structured_json": GOOD_SJ,
    "extraction": "PO-83614-QN",
    "classification": "BILLING",
}


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Exploding:
    """Stands in for anything a test must never reach."""

    def __init__(self, what):
        self._what = what

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"{self._what} must not be reached")

    def __getattr__(self, name):
        raise AssertionError(f"{self._what}.{name} must not be reached")


class AnsweringPlane:
    """Stub plane: reads the prompt out of the request and answers it."""

    def __init__(self, response_model, fail=False):
        self.response_model = response_model
        self.fail = fail
        self.calls = []

    def invoke(self, *args, **kwargs):
        if len(args) == 2:  # bedrock: (model id, canonical body bytes)
            model_id, body = args[0], json.loads(args[1])
        else:  # Messages planes: (params,)
            model_id, body = args[0]["model"], args[0]
        self.calls.append((model_id, dict(kwargs)))
        if self.fail:
            return {
                "ok": False, "error_code": "ValidationException",
                "error_message": "stub refusal", "status_code": 400,
                "retryable": False, "request_id": None, "wire_sha256": "ws",
            }
        text = ANSWERS[body["messages"][0]["content"][0]["text"]]
        return {
            "ok": True, "latency_ms": 7, "request_id": "req",
            "response_id": "msg", "response_model": self.response_model,
            "stop_reason": "end_turn", "stop_details": None,
            "usage": {"output_tokens": 3}, "text": text,
            "text_sha256": _sha(text), "wire_sha256": "ws",
            "delivered_streaming": False,
        }


def _stub_planes(response_model="claude-opus-5-6", fail=()):
    return {
        plane: AnsweringPlane(response_model, fail=plane in fail)
        for plane in PLANES
    }


@contextlib.contextmanager
def _no_sleep():
    """The Engine's anti-burst jitter is real time; skip it in tests."""
    with mock.patch.object(runner.time, "sleep", lambda seconds: None):
        yield


@contextlib.contextmanager
def _synthetic_canary_model():
    """Register TEST_MODEL as a canary-only model for the `with` block."""
    cfg = dict(CANARY_ONLY_MODELS[OPUS56])
    cfg["profiles"] = {"us": f"us.anthropic.{TEST_MODEL_ID}"}
    cfg.pop("bedrock_project_env", None)
    with mock.patch.dict(CANARY_ONLY_MODELS, {TEST_MODEL: cfg}), \
            mock.patch.dict(
                CANARY_ONLY_MESSAGES_MODEL_IDS, {TEST_MODEL: TEST_MODEL_ID}), \
            mock.patch.dict(
                CANARY, {"models": CANARY["models"] + (TEST_MODEL,)}):
        yield


def _read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _committed():
    with open(COMMITTED, "rb") as fh:
        raw = fh.read()
    return raw, json.loads(raw)


def _run_records(model=TEST_MODEL, n=20, planes=PLANES,
                 response_model=TEST_MODEL_ID, thinking="adaptive"):
    """Synthetic baseline-run records: n clean answers per canary cell."""
    records = []
    for task in ("structured_json", "extraction", "classification"):
        for plane in planes:
            for repeat in range(n):
                text = ANSWER_BY_TASK[task]
                records.append({
                    "schema": 2,
                    "mode": "canary-baseline",
                    "cell": f"{model}|{task}|{plane}|{thinking}",
                    "plane": plane,
                    "repeat": repeat,
                    "meta_model": model,
                    "meta_task": task,
                    "meta_plane": plane,
                    "meta_thinking": thinking,
                    "meta_canary": True,
                    "ok": True,
                    "stop_reason": "end_turn",
                    "stop_details": None,
                    "text": text,
                    "text_sha256": _sha(text),
                    "response_model": response_model,
                    "latency_ms": 1000 + repeat,
                })
    return records


# --------------------------------------------------------------- the run --

class TestBaselineSchedule(unittest.TestCase):
    def test_same_cells_ids_and_requests_as_the_daily_canary(self):
        daily = {}
        for it in build_schedule("canary"):
            if it["meta"]["model"] == OPUS56:
                daily[it["cell"]] = (it["sha"], it["model_id"], it["meta"],
                                     it["plane"], it["payload"],
                                     it.get("bedrock_project_env"))
        items = build_baseline_schedule(OPUS56, 5)
        self.assertEqual(len(items), 9 * 5)
        seen = {}
        for it in items:
            seen.setdefault(it["cell"], []).append(it["repeat"])
            self.assertEqual(
                (it["sha"], it["model_id"], it["meta"], it["plane"],
                 it["payload"], it.get("bedrock_project_env")),
                daily[it["cell"]],
            )
        self.assertEqual(set(seen), set(daily))
        for cell, repeats in seen.items():
            self.assertEqual(repeats, list(range(5)), cell)

    def test_planes_can_be_narrowed_but_only_to_canary_planes(self):
        items = build_baseline_schedule(OPUS56, 2, planes=["bedrock"])
        self.assertEqual(len(items), 3 * 2)
        self.assertEqual({it["plane"] for it in items}, {"bedrock"})
        self.assertEqual(
            resolve_planes(OPUS56, ["anthropic_api", "bedrock"]),
            ("bedrock", "anthropic_api"),
        )
        self.assertEqual(resolve_planes(OPUS56), PLANES)
        for bad in (["vertex"], []):
            with self.assertRaises(ValueError):
                resolve_planes(OPUS56, bad)
        with mock.patch.dict(
            CANARY_ONLY_MODELS[OPUS56], {"planes": ("p_aws",)}
        ):
            self.assertEqual(resolve_planes(OPUS56), ("p_aws",))
            with self.assertRaises(ValueError):
                resolve_planes(OPUS56, ["bedrock"])
            self.assertEqual(len(build_baseline_schedule(OPUS56, 4)), 3 * 4)

    def test_bad_requests_are_refused(self):
        with self.assertRaises(ValueError):
            build_baseline_schedule("opus-9", 5)
        with self.assertRaises(ValueError):
            build_baseline_schedule(OPUS56, 0)

    def test_run_name_cannot_be_taken_for_a_daily_run(self):
        name = baseline_run_name(OPUS56, STAMP)
        self.assertEqual(name, f"canary-baseline-opus-5-6-{STAMP}")
        with open(DAILY_SCRIPT, encoding="utf-8") as fh:
            script = fh.read()
        self.assertIn("ls -t runs/canary-canary-*.jsonl", script)
        self.assertFalse(
            fnmatch.fnmatch(f"runs/{name}.jsonl", "runs/canary-canary-*.jsonl")
        )


def _baseline_main(argv):
    old = sys.argv
    sys.argv = ["canary_baseline_run"] + argv
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            rc = canary_baseline_run.main()
    finally:
        sys.argv = old
    return rc, out.getvalue().splitlines()


class TestBaselineDryRun(unittest.TestCase):
    def _dry(self, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "runs")
            with mock.patch.dict(os.environ, {}, clear=True), \
                    mock.patch.object(
                        canary_baseline_run, "Engine", _Exploding("Engine")), \
                    mock.patch.object(
                        canary_baseline_run, "_caller_identity",
                        _Exploding("caller identity")), \
                    mock.patch.object(
                        runner, "make_plane", _Exploding("make_plane")), \
                    mock.patch.dict(
                        sys.modules, {"boto3": _Exploding("boto3")}):
                rc, lines = _baseline_main([
                    "--model", OPUS56, "--repeats", "100", "--dry-run",
                    "--out", out_dir, *extra,
                ])
            self.assertFalse(os.path.exists(out_dir))  # nothing written
            self.assertEqual(os.listdir(tmp), [])
        return rc, lines

    def test_plan_counts_and_names_without_building_anything(self):
        rc, lines = self._dry()
        self.assertEqual(rc, 0)
        self.assertEqual(
            lines[0],
            "BASELINE PLAN (dry run: no client built, no network call, "
            "nothing written)",
        )
        self.assertEqual(
            lines[1],
            "model: opus-5-6   planes: bedrock, p_aws, anthropic_api   "
            "repeats per cell: 100",
        )
        self.assertEqual(
            lines[2],
            "cells: 9   calls: 900   (the daily canary makes 48 calls on "
            "these cells)",
        )
        cell_lines = [line for line in lines if line.startswith("  opus-5-6|")]
        self.assertEqual(len(cell_lines), 9)
        self.assertRegex(
            cell_lines[0],
            r"^  opus-5-6\|structured_json\|bedrock\|adaptive  x100  "
            r"model_id=us\.anthropic\.claude-opus-5-6  "
            r"request_sha256=[0-9a-f]{64}$",
        )
        self.assertIn(
            "calls per plane: bedrock 300, p_aws 300, anthropic_api 300",
            lines,
        )
        text = "\n".join(lines)
        self.assertIn("canary-baseline-opus-5-6-<utc-stamp>.jsonl", text)
        # what a live run needs, by NAME only
        self.assertIn("ANTHROPIC_AWS_WORKSPACE_ID", text)
        self.assertIn("ANTHROPIC_API_KEY", text)
        self.assertIn(
            f"  bedrock: {PROJECT_ENV} (Bedrock project id for "
            f"us.anthropic.claude-opus-5-6, sent as a signed header)",
            lines,
        )

    def test_narrowed_plan(self):
        rc, lines = self._dry(["--planes", "p_aws,anthropic_api"])
        self.assertEqual(rc, 0)
        self.assertEqual(
            lines[2],
            "cells: 6   calls: 600   (the daily canary makes 32 calls on "
            "these cells)",
        )
        self.assertNotIn(PROJECT_ENV, "\n".join(lines))

    def test_bad_planes_are_an_error_not_a_run(self):
        rc, lines = self._dry(["--planes", "vertex"])
        self.assertEqual(rc, 2)
        self.assertTrue(lines[0].startswith("ERROR: "))


class TestBaselineRunAgainstStubPlanes(unittest.TestCase):
    def _run(self, tmp, repeats=3, planes=None, stubs=None, model=OPUS56):
        stubs = stubs or _stub_planes()
        with _no_sleep(), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(
                    canary_baseline_run, "_caller_identity",
                    _Exploding("caller identity")):
            rc, name = run_baseline(
                model, repeats, planes=planes, out_dir=tmp,
                plane_clients=stubs, identity={"aws_account": None},
                stamp=STAMP,
            )
        return rc, name, stubs

    def test_files_records_manifest_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, name, stubs = self._run(tmp)
            self.assertEqual(rc, 0)
            self.assertEqual(name, f"canary-baseline-opus-5-6-{STAMP}")
            self.assertEqual(
                sorted(os.listdir(tmp)),
                [f"{name}.done.json", f"{name}.jsonl",
                 f"{name}.manifest.json"],
            )
            records = _read_jsonl(os.path.join(tmp, f"{name}.jsonl"))
            with open(os.path.join(tmp, f"{name}.manifest.json")) as fh:
                manifest = json.load(fh)
            with open(os.path.join(tmp, f"{name}.done.json")) as fh:
                done = json.load(fh)
        self.assertEqual(len(records), 27)
        per_cell = {}
        for record in records:
            per_cell.setdefault(record["cell"], []).append(record["repeat"])
            self.assertEqual(record["mode"], "canary-baseline")
            self.assertEqual(record["window"], "control")
            self.assertEqual(record["run_name"], name)
            self.assertEqual(record["schema"], 2)
            self.assertEqual(record["meta_model"], OPUS56)
            self.assertEqual(record["meta_thinking"], "adaptive")
            self.assertIs(record["meta_canary"], True)
            self.assertTrue(record["ok"])
        self.assertEqual(
            set(per_cell), {cell_key2(c) for c, _n in canary_cells(OPUS56)}
        )
        for repeats in per_cell.values():
            self.assertEqual(sorted(repeats), [0, 1, 2])
        self.assertEqual(manifest["mode"], "canary-baseline")
        self.assertEqual(manifest["baseline_model"], OPUS56)
        self.assertEqual(manifest["repeats_per_cell"], 3)
        self.assertEqual(manifest["n_items"], 27)
        self.assertEqual(manifest["n_cells"], 9)
        self.assertEqual(manifest["schema"], 2)
        self.assertEqual(
            manifest["planes"], ["anthropic_api", "bedrock", "p_aws"]
        )
        self.assertEqual(len(manifest["request_sha_by_cell"]), 9)
        self.assertEqual(
            manifest["bedrock_project_env"],
            {PROJECT_ENV: ["us.anthropic.claude-opus-5-6"]},
        )
        self.assertFalse(manifest["dry_run"])
        self.assertEqual(done["done"], 27)
        self.assertTrue(done["complete"])
        # the Bedrock stub was handed the model id, the bytes and the NAME
        # of the project variable; the Messages stubs were not
        self.assertEqual(
            {(model_id, tuple(sorted(kwargs.items())))
             for model_id, kwargs in stubs["bedrock"].calls},
            {("us.anthropic.claude-opus-5-6",
              (("project_env", PROJECT_ENV), ("stream", False)))},
        )
        for plane in ("p_aws", "anthropic_api"):
            self.assertEqual(
                {(model_id, tuple(kwargs.items()))
                 for model_id, kwargs in stubs[plane].calls},
                {("claude-opus-5-6", (("stream", False),))},
            )

    def test_record_shape_is_the_daily_canarys(self):
        """Same Engine, same stubs: a baseline record and a daily canary
        record of one cell have the same keys; only the run labels and the
        per-call values differ."""
        with tempfile.TemporaryDirectory() as tmp:
            _rc, name, stubs = self._run(tmp, repeats=1)
            baseline = {
                r["cell"]: r
                for r in _read_jsonl(os.path.join(tmp, f"{name}.jsonl"))
            }
            daily_items = [
                it for it in build_schedule("canary")
                if it["meta"]["model"] == OPUS56 and it["repeat"] == 0
            ]
            daily_path = os.path.join(tmp, "daily.jsonl")
            engine = Engine(
                daily_items, daily_path, 4, 1,
                run_info={"window": "canary", "mode": "canary",
                          "run_name": "canary-canary-x"},
                plane_clients=stubs,
            )
            engine._sleep = lambda seconds: None
            with contextlib.redirect_stdout(io.StringIO()):
                engine.run()
            daily = {r["cell"]: r for r in _read_jsonl(daily_path)}
        self.assertEqual(set(baseline), set(daily))
        labels = {"mode", "window", "run_name"}
        volatile = labels | {"schedule_index", "sent_at_utc",
                             "received_at_utc"}
        for cell, record in baseline.items():
            self.assertEqual(sorted(record), sorted(daily[cell]), cell)
            for key in record:
                if key not in volatile:
                    self.assertEqual(record[key], daily[cell][key], key)
            self.assertEqual(daily[cell]["mode"], "canary")

    def test_per_call_failures_exit_1_and_are_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, name, _stubs = self._run(
                tmp, stubs=_stub_planes(fail=("bedrock",))
            )
            records = _read_jsonl(os.path.join(tmp, f"{name}.jsonl"))
        self.assertEqual(rc, 1)
        failed = [r for r in records if not r["ok"]]
        self.assertEqual(len(failed), 9)
        self.assertEqual({r["plane"] for r in failed}, {"bedrock"})
        self.assertEqual({r["attempts"] for r in failed}, {1})

    def test_narrowed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, name, stubs = self._run(tmp, planes=["anthropic_api"])
            records = _read_jsonl(os.path.join(tmp, f"{name}.jsonl"))
            with open(os.path.join(tmp, f"{name}.manifest.json")) as fh:
                manifest = json.load(fh)
        self.assertEqual(rc, 0)
        self.assertEqual(len(records), 9)
        self.assertEqual(stubs["bedrock"].calls, [])
        self.assertEqual(stubs["p_aws"].calls, [])
        self.assertNotIn("bedrock_project_env", manifest)


class TestLiveRunStopsBeforeTheFirstCall(unittest.TestCase):
    def _live(self, environ, planes=None):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, environ, clear=True), \
                mock.patch.object(
                    canary_baseline_run, "Engine", _Exploding("Engine")), \
                mock.patch.object(
                    canary_baseline_run, "_caller_identity",
                    _Exploding("caller identity")), \
                mock.patch.object(
                    runner, "make_plane", _Exploding("make_plane")), \
                mock.patch.dict(sys.modules, {"boto3": _Exploding("boto3")}):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc, _name = run_baseline(
                    OPUS56, 100, planes=planes, out_dir=tmp, stamp=STAMP
                )
            written = os.listdir(tmp)
        return rc, out.getvalue().splitlines(), written

    def test_missing_credentials_and_project_variable(self):
        rc, lines, written = self._live({})
        self.assertEqual(rc, 3)
        self.assertEqual(lines, [
            "MISSING CREDENTIAL: ANTHROPIC_AWS_WORKSPACE_ID "
            "(Claude Platform on AWS)",
            "MISSING CREDENTIAL: ANTHROPIC_API_KEY "
            "(first-party plane, run-scoped)",
            f"MISSING SETTING: {PROJECT_ENV} "
            f"(Bedrock project id for us.anthropic.claude-opus-5-6)",
        ])
        self.assertEqual(written, [])

    def test_bedrock_only_run_without_the_project_variable(self):
        rc, lines, written = self._live({}, planes=["bedrock"])
        self.assertEqual(rc, 3)
        self.assertEqual(lines, [
            f"MISSING SETTING: {PROJECT_ENV} "
            f"(Bedrock project id for us.anthropic.claude-opus-5-6)",
        ])
        self.assertEqual(written, [])


# ------------------------------------------------------------- the merge --

class TestSerialization(unittest.TestCase):
    def test_committed_file_round_trips_byte_for_byte(self):
        raw, parsed = _committed()
        self.assertEqual(serialize_baselines(parsed).encode("ascii"), raw)
        self.assertTrue(raw.endswith(b"\n"))
        self.assertFalse(raw.endswith(b"\n\n"))


class TestMergeChangesNothingButTheNewKeys(unittest.TestCase):
    """The real committed file, a synthetic model."""

    def setUp(self):
        self.raw, self.existing = _committed()
        self.source = f"runs/canary-baseline-{TEST_MODEL}-{STAMP}.jsonl"
        self.merged, self.summary = merge_model_baselines(
            self.existing, _run_records(), TEST_MODEL, [self.source],
            merged_utc=WHEN,
        )
        self.new_cells = sorted(
            f"{TEST_MODEL}|{task}|{plane}|adaptive"
            for task in ("structured_json", "extraction", "classification")
            for plane in PLANES
        )

    def test_input_is_not_mutated(self):
        self.assertEqual(
            serialize_baselines(self.existing).encode("ascii"), self.raw
        )

    def test_every_existing_cell_is_byte_identical(self):
        self.assertGreaterEqual(len(self.existing["cells"]), 27)
        for cell, entry in self.existing["cells"].items():
            self.assertEqual(
                json.dumps(self.merged["cells"][cell], indent=2,
                           sort_keys=True),
                json.dumps(entry, indent=2, sort_keys=True),
                cell,
            )

    def test_only_the_named_models_cells_are_added(self):
        self.assertEqual(
            sorted(set(self.merged["cells"]) - set(self.existing["cells"])),
            self.new_cells,
        )
        self.assertEqual(self.summary["cells_added"], self.new_cells)
        for cell in self.new_cells:
            self.assertEqual(self.merged["cells"][cell]["n"], 20)
        sj = self.merged["cells"][f"{TEST_MODEL}|structured_json|bedrock|adaptive"]
        self.assertEqual(sj["fence_rate"], 0.0)
        self.assertEqual(len(sj["sj_semantic_goldens"]), 1)
        self.assertEqual(sj["byte_sha_corpus"], [_sha(GOOD_SJ)])
        cls = self.merged["cells"][f"{TEST_MODEL}|classification|p_aws|adaptive"]
        self.assertEqual(cls["golden_label"], "BILLING")
        self.assertEqual(cls["flip_rate"], 0.0)

    def test_top_level_values_are_untouched(self):
        self.assertEqual(sorted(self.merged), sorted(self.existing))
        for key in ("extraction_golden", "generated_utc"):
            self.assertEqual(
                json.dumps(self.merged[key]), json.dumps(self.existing[key])
            )
        self.assertEqual(self.merged["generated_utc"],
                         "2026-07-30T22:57:41.969674+00:00")

    def test_response_models_gain_one_entry(self):
        old, new = (self.existing["response_models"],
                    self.merged["response_models"])
        self.assertEqual(sorted(set(new) - set(old)), [TEST_MODEL])
        self.assertEqual(new[TEST_MODEL], [TEST_MODEL_ID])
        for model, ids in old.items():
            self.assertEqual(json.dumps(new[model]), json.dumps(ids))

    def test_provenance_is_appended(self):
        old_from = self.existing["generated_from"]
        self.assertEqual(
            self.merged["generated_from"], old_from + [self.source]
        )
        old_notes, new_notes = self.existing["notes"], self.merged["notes"]
        added = sorted(set(new_notes) - set(old_notes))
        self.assertEqual(added, [f"canary_only_{TEST_MODEL}_20261222T183000Z"])
        self.assertEqual(self.summary["note_key"], added[0])
        for key, text in old_notes.items():
            self.assertEqual(new_notes[key], text)
        note = new_notes[added[0]]
        self.assertIn(self.source, note)
        self.assertIn("2026-12-22T18:30:00+00:00", note)
        self.assertIn("Eligible n per cell 20-20 (180 of 180 records; "
                      "excluded: none)", note)
        note.encode("ascii")  # raises if not ASCII

    def test_file_text_is_the_old_text_plus_inserted_lines(self):
        """Line for line: every line of the committed file is still there,
        in order. The one line that differs is the previously last
        generated_from entry, which gains the comma a JSON list needs."""
        old_lines = self.raw.decode("ascii").splitlines()
        new_text = serialize_baselines(self.merged)
        new_lines = new_text.splitlines()
        last_from = "    " + json.dumps(self.existing["generated_from"][-1])
        self.assertEqual(old_lines.count(last_from), 1)
        expected = [
            line + "," if line == last_from else line for line in old_lines
        ]
        remaining = iter(new_lines)
        for line in expected:
            self.assertTrue(
                any(line == candidate for candidate in remaining),
                f"line lost or changed: {line!r}",
            )
        self.assertGreater(len(new_lines), len(old_lines))
        self.assertNotIn(last_from, new_lines)
        self.assertTrue(new_text.endswith("}\n"))
        self.assertEqual(json.loads(new_text), self.merged)

    def test_merged_file_drives_the_analyzer_green(self):
        daily = _run_records(n=10)  # 10 per cell is more than the probe
        result = evaluate_canary(daily, self.merged)
        self.assertEqual(result["status"], "GREEN")
        self.assertEqual(result["totals"]["cells_probed"], 9)


class TestMergeRefusals(unittest.TestCase):
    def setUp(self):
        self.raw, self.existing = _committed()

    def _refused(self, records, model=TEST_MODEL, **kwargs):
        with self.assertRaises(BaselineMergeError) as caught:
            merge_model_baselines(
                self.existing, records, model, ["runs/x.jsonl"],
                merged_utc=WHEN, **kwargs,
            )
        self.assertEqual(
            serialize_baselines(self.existing).encode("ascii"), self.raw
        )
        return str(caught.exception)

    def test_an_existing_cell_is_never_overwritten(self):
        message = self._refused(
            _run_records(model="opus-5", response_model="claude-opus-5"),
            model="opus-5",
        )
        self.assertIn("already have a baseline (not overwritten)", message)
        self.assertIn("opus-5|structured_json|bedrock|adaptive", message)

    def test_a_thin_cell(self):
        message = self._refused(_run_records(n=19))
        self.assertIn("fewer than 20 eligible records", message)
        merged, _summary = merge_model_baselines(
            self.existing, _run_records(n=19), TEST_MODEL, ["runs/x.jsonl"],
            merged_utc=WHEN, min_n=19,
        )
        self.assertIn(f"{TEST_MODEL}|extraction|bedrock|adaptive",
                      merged["cells"])

    def test_a_cell_whose_calls_all_failed(self):
        records = _run_records()
        for record in records:
            if record["cell"] == f"{TEST_MODEL}|extraction|bedrock|adaptive":
                record["ok"] = False
        message = self._refused(records)
        self.assertIn(f"'{TEST_MODEL}|extraction|bedrock|adaptive': 0", message)

    def test_a_one_call_smoke_file(self):
        self.assertIn("fewer than 20", self._refused(_run_records(n=1)))

    def test_nothing_eligible_even_with_the_floor_at_zero(self):
        records = _run_records()
        for record in records:
            record["ok"] = False
        self.assertIn(
            f"no eligible records for {TEST_MODEL}",
            self._refused(records, min_n=0),
        )

    def test_a_run_that_answers_extraction_differently(self):
        records = _run_records()
        for record in records:
            if record["meta_task"] == "extraction":
                record["text"] = "PO-83614-QN."
        message = self._refused(records)
        self.assertIn("is not the committed golden 'PO-83614-QN'", message)

    def test_no_records_for_the_model(self):
        self.assertIn(
            f"no records for model {TEST_MODEL}",
            self._refused(_run_records(model="some-other-model")),
        )

    def test_records_that_claim_another_models_cell(self):
        records = _run_records()
        records[0]["cell"] = "opus-5|structured_json|bedrock|adaptive"
        self.assertIn("carry cells of another model", self._refused(records))

    def test_no_response_model_observed(self):
        records = _run_records()
        for record in records:
            record["response_model"] = None
        self.assertIn("no response model id observed", self._refused(records))

    def test_other_models_records_in_the_files_are_ignored(self):
        records = _run_records() + _run_records(
            model="opus-5", response_model="claude-opus-5"
        )
        merged, summary = merge_model_baselines(
            self.existing, records, TEST_MODEL, ["runs/x.jsonl"],
            merged_utc=WHEN,
        )
        self.assertEqual(summary["records_in"], 360)
        self.assertEqual(summary["records_model"], 180)
        self.assertEqual(
            merged["response_models"]["opus-5"],
            self.existing["response_models"]["opus-5"],
        )


class TestMergeAccounting(unittest.TestCase):
    def setUp(self):
        _raw, self.existing = _committed()

    def test_refusals_and_failures_are_excluded_and_named(self):
        records = _run_records(n=25)
        cell = f"{TEST_MODEL}|structured_json|bedrock|adaptive"
        hit = [r for r in records if r["cell"] == cell]
        for record in hit[:3]:
            record["stop_reason"] = "refusal"
            record["stop_details"] = {"type": "refusal", "category": "cyber"}
        hit[3]["ok"] = False
        hit[4]["stop_reason"] = "max_tokens"
        merged, summary = merge_model_baselines(
            self.existing, records, TEST_MODEL, ["runs/x.jsonl"],
            merged_utc=WHEN,
        )
        self.assertEqual(merged["cells"][cell]["n"], 20)
        self.assertEqual(summary["eligible"], 9 * 25 - 5)
        self.assertEqual(summary["excluded"], {
            f"{cell} refusal:cyber": 3,
            f"{cell} stop_reason=max_tokens": 1,
            f"{cell} transport_failure": 1,
        })
        note = merged["notes"][summary["note_key"]]
        self.assertIn("Eligible n per cell 20-25 (220 of 225 records; "
                      "excluded: ", note)
        self.assertIn(f"3 x refusal:cyber in {cell}", note)

    def test_a_second_door_is_added_without_touching_the_first(self):
        first, _ = merge_model_baselines(
            self.existing,
            _run_records(planes=("p_aws", "anthropic_api")),
            TEST_MODEL, ["runs/first.jsonl"], merged_utc=WHEN,
        )
        second, summary = merge_model_baselines(
            first,
            _run_records(planes=("bedrock",),
                         response_model=f"anthropic.{TEST_MODEL_ID}"),
            TEST_MODEL, ["runs/second.jsonl"],
            merged_utc=WHEN.replace(hour=19),
        )
        self.assertEqual(len(summary["cells_added"]), 3)
        for cell, entry in first["cells"].items():
            self.assertEqual(
                json.dumps(second["cells"][cell], sort_keys=True),
                json.dumps(entry, sort_keys=True),
            )
        self.assertEqual(
            second["response_models"][TEST_MODEL],
            [f"anthropic.{TEST_MODEL_ID}", TEST_MODEL_ID],
        )
        self.assertEqual(
            second["generated_from"][-2:],
            ["runs/first.jsonl", "runs/second.jsonl"],
        )
        with self.assertRaises(BaselineMergeError):  # same door twice
            merge_model_baselines(
                second, _run_records(planes=("bedrock",)), TEST_MODEL,
                ["runs/third.jsonl"], merged_utc=WHEN.replace(hour=20),
            )

    def test_extraction_values_off_the_golden_are_counted(self):
        records = _run_records()
        extraction = [r for r in records if r["meta_task"] == "extraction"]
        extraction[0]["text"] = "PO-83614-QN "  # whitespace only: on golden
        extraction[1]["text"] = "PO-00000-XX"
        _merged, summary = merge_model_baselines(
            self.existing, records, TEST_MODEL, ["runs/x.jsonl"],
            merged_utc=WHEN,
        )
        self.assertEqual(summary["extraction_n"], 60)
        self.assertEqual(summary["extraction_off_golden"], 1)


class TestAssertOnlyAdditions(unittest.TestCase):
    def setUp(self):
        _raw, self.existing = _committed()
        self.merged, _ = merge_model_baselines(
            self.existing, _run_records(), TEST_MODEL, ["runs/x.jsonl"],
            merged_utc=WHEN,
        )

    def test_a_clean_merge_passes(self):
        assert_only_additions(self.existing, self.merged, TEST_MODEL)

    def _tampered(self, change):
        tampered = json.loads(json.dumps(self.merged))
        change(tampered)
        with self.assertRaises(BaselineMergeError):
            assert_only_additions(self.existing, tampered, TEST_MODEL)

    def test_every_kind_of_change_to_existing_content_is_caught(self):
        cell = "opus-5|classification|bedrock|adaptive"

        def retype_n(b):  # 200 -> 200.0: equal as a number, not as bytes
            b["cells"][cell]["n"] = float(b["cells"][cell]["n"])

        changes = (
            lambda b: b["cells"][cell].__setitem__("flip_rate", 0.5),
            retype_n,
            lambda b: b["cells"].pop(cell),
            lambda b: b.__setitem__("generated_utc", "2026-12-22T00:00:00"),
            lambda b: b.__setitem__("extraction_golden", "PO-00000-XX"),
            lambda b: b["response_models"]["opus-5"].append("claude-opus-9"),
            lambda b: b["response_models"].pop("sonnet-5"),
            lambda b: b["response_models"].__setitem__("other", ["x"]),
            lambda b: b["generated_from"].pop(0),
            lambda b: b["generated_from"].insert(0, "runs/first.jsonl"),
            lambda b: b["notes"].pop(sorted(self.existing["notes"])[0]),
            lambda b: b.__setitem__("new_key", 1),
            lambda b: b["cells"].__setitem__(
                "sonnet-5|open_generation|bedrock|adaptive", {"n": 1}),
        )
        for change in changes:
            self._tampered(change)


# --------------------------------------------------------------- the CLI --

def _merge_main(argv):
    old = sys.argv
    sys.argv = ["canary_baselines"] + argv
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            rc = canary_baselines.main()
    finally:
        sys.argv = old
    return rc, out.getvalue().splitlines()


class _TempRepo:
    """A scratch directory laid out like the repo root: a copy of the
    committed canary/baselines.json and a runs/ directory. The merge CLI
    resolves provenance paths against the working directory, so the tests
    run inside it."""

    def __enter__(self):
        self._cwd = os.getcwd()
        self.path = os.path.realpath(tempfile.mkdtemp())
        os.makedirs(os.path.join(self.path, "canary"))
        os.makedirs(os.path.join(self.path, "runs"))
        shutil.copyfile(COMMITTED, os.path.join(self.path, "canary",
                                                "baselines.json"))
        os.chdir(self.path)
        return self

    def __exit__(self, *exc_info):
        os.chdir(self._cwd)
        shutil.rmtree(self.path)
        return False

    def write_run(self, name, records):
        path = os.path.join("runs", name)
        with open(path, "w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        return path

    def baselines_bytes(self):
        with open(os.path.join("canary", "baselines.json"), "rb") as fh:
            return fh.read()


class TestMergeCli(unittest.TestCase):
    def setUp(self):
        self.raw, self.existing = _committed()

    def test_merge_in_place_and_full_coverage_exit_0(self):
        with _synthetic_canary_model(), _TempRepo() as repo:
            run = repo.write_run(f"canary-baseline-{TEST_MODEL}.jsonl",
                                 _run_records())
            rc, lines = _merge_main(["--merge-model", TEST_MODEL, run])
            written = repo.baselines_bytes()
            leftovers = sorted(os.listdir("canary"))
        self.assertEqual(rc, 0, lines)
        self.assertEqual(leftovers, ["baselines.json"])  # no .tmp left
        merged = json.loads(written)
        self.assertEqual(serialize_baselines(merged).encode("ascii"), written)
        assert_only_additions(self.existing, merged, TEST_MODEL)
        self.assertEqual(merged["generated_from"][-1], run)
        self.assertEqual(len(set(merged["cells"]) - set(self.existing["cells"])), 9)
        self.assertEqual(lines[0], f"MERGE {TEST_MODEL} -> canary/baselines.json")
        self.assertIn(
            f"  records: 180 read, 180 of {TEST_MODEL}, 180 eligible", lines
        )
        self.assertIn("  cells added (9):", lines)
        self.assertIn(
            f"  response_models[{TEST_MODEL}]: ['{TEST_MODEL_ID}']", lines
        )
        self.assertIn(
            "  extraction: 0 of 60 eligible values differ from the golden "
            "'PO-83614-QN'", lines,
        )
        self.assertIn("written: canary/baselines.json", lines)
        self.assertEqual(lines[-2:], [
            "self-check: the baseline run is not RED against the merged file",
            f"coverage: every canary cell of {TEST_MODEL} has a baseline",
        ])

    def test_a_baseline_that_would_itself_be_red_is_exit_1(self):
        """Baselines cannot absorb an answer the analyzer alarms on
        whatever they say. Three off-set labels in the baseline run: the
        merge is written, and the preview of the RED day is printed."""
        records = _run_records()
        cell = f"{TEST_MODEL}|classification|p_aws|adaptive"
        for record in [r for r in records if r["cell"] == cell][:3]:
            record["text"] = "BILLING."
        with _synthetic_canary_model(), _TempRepo() as repo:
            run = repo.write_run("r.jsonl", records)
            rc, lines = _merge_main(["--merge-model", TEST_MODEL, run])
            merged = json.loads(repo.baselines_bytes())
        self.assertEqual(rc, 1)
        self.assertIn("written: canary/baselines.json", lines)
        self.assertIn(
            "SELF-CHECK RED: judged by the merged file, the baseline run "
            "itself raises 1 RED findings. The daily canary raises the same "
            "whenever the model does this again:", lines,
        )
        self.assertIn(
            f"    classification_format:{cell}: off-set outputs ['BILLING.']",
            lines,
        )
        self.assertEqual(
            merged["cells"][cell]["label_counts"],
            {"BILLING": 17, "BILLING.": 3},
        )
        self.assertEqual(
            lines[-1],
            f"coverage: every canary cell of {TEST_MODEL} has a baseline",
        )

    def test_dry_run_writes_nothing(self):
        with _synthetic_canary_model(), _TempRepo() as repo:
            run = repo.write_run("r.jsonl", _run_records())
            rc, lines = _merge_main(
                ["--merge-model", TEST_MODEL, run, "--dry-run"]
            )
            after = repo.baselines_bytes()
        self.assertEqual(rc, 0)
        self.assertEqual(after, self.raw)
        self.assertIn("DRY RUN: nothing written", lines)
        self.assertNotIn("written: canary/baselines.json", lines)

    def test_two_doors_baselined_three_probed_is_exit_1(self):
        """The file is written, and the gap is loud: the canary would probe
        Bedrock cells that have no baseline."""
        with _synthetic_canary_model(), _TempRepo() as repo:
            run = repo.write_run(
                "r.jsonl", _run_records(planes=("p_aws", "anthropic_api"))
            )
            rc, lines = _merge_main(["--merge-model", TEST_MODEL, run])
            merged = json.loads(repo.baselines_bytes())
            still_missing = missing_canary_cells(merged, TEST_MODEL)
        self.assertEqual(rc, 1)
        self.assertIn("written: canary/baselines.json", lines)
        self.assertIn(
            f"INCOMPLETE COVERAGE: the canary probes 3 cells of "
            f"{TEST_MODEL} that still have no baseline:", lines,
        )
        self.assertIn(f"    {TEST_MODEL}|extraction|bedrock|adaptive", lines)
        self.assertEqual(
            still_missing,
            [f"{TEST_MODEL}|{task}|bedrock|adaptive"
             for task in ("structured_json", "extraction", "classification")],
        )

    def test_narrowed_model_with_matching_baseline_is_exit_0(self):
        with _synthetic_canary_model(), _TempRepo() as repo:
            run = repo.write_run(
                "r.jsonl", _run_records(planes=("p_aws", "anthropic_api"))
            )
            with mock.patch.dict(
                CANARY_ONLY_MODELS[TEST_MODEL],
                {"planes": ("p_aws", "anthropic_api")},
            ):
                rc, lines = _merge_main(["--merge-model", TEST_MODEL, run])
        self.assertEqual(rc, 0, lines)

    def test_refusals_exit_2_and_leave_the_file_alone(self):
        with _synthetic_canary_model(), _TempRepo() as repo:
            thin = repo.write_run("thin.jsonl", _run_records(n=1))
            good = repo.write_run("good.jsonl", _run_records())
            cases = (
                (["--merge-model", TEST_MODEL, thin], "fewer than 20"),
                (["--merge-model", "opus-9", good], "not a canary model"),
                (["--merge-model", "opus-5", good], "no records for model"),
                (["--merge-model", TEST_MODEL, "runs/absent.jsonl"],
                 "cannot read run records"),
                (["--merge-model", TEST_MODEL, good, "--out",
                  "canary/absent.json"], "cannot read baselines"),
            )
            for argv, expected in cases:
                rc, lines = _merge_main(argv)
                self.assertEqual(rc, 2, argv)
                self.assertTrue(lines[0].startswith("REFUSED: "), lines)
                self.assertIn(expected, lines[0])
                self.assertEqual(repo.baselines_bytes(), self.raw)
            # --min-n lets a deliberately thin baseline through
            rc, _lines = _merge_main(
                ["--merge-model", TEST_MODEL, thin, "--min-n", "1",
                 "--dry-run"]
            )
            self.assertEqual(rc, 0)

    def test_a_file_in_another_serialization_is_refused(self):
        with _synthetic_canary_model(), _TempRepo() as repo:
            run = repo.write_run("r.jsonl", _run_records())
            reformatted = json.dumps(self.existing, indent=4).encode("ascii")
            with open(os.path.join("canary", "baselines.json"), "wb") as fh:
                fh.write(reformatted)
            rc, lines = _merge_main(["--merge-model", TEST_MODEL, run])
            after = repo.baselines_bytes()
        self.assertEqual(rc, 2)
        self.assertIn("is not in the committed serialization", lines[0])
        self.assertEqual(after, reformatted)

    def test_a_run_file_outside_the_repo_is_refused(self):
        with _synthetic_canary_model(), _TempRepo() as repo, \
                tempfile.TemporaryDirectory() as elsewhere:
            outside = os.path.join(elsewhere, "r.jsonl")
            with open(outside, "w", encoding="utf-8") as fh:
                for record in _run_records():
                    fh.write(json.dumps(record) + "\n")
            rc, lines = _merge_main(["--merge-model", TEST_MODEL, outside])
            after = repo.baselines_bytes()
        self.assertEqual(rc, 2)
        self.assertIn("is outside the working directory", lines[0])
        self.assertEqual(after, self.raw)

    def test_absolute_path_inside_the_repo_is_recorded_relative(self):
        with _synthetic_canary_model(), _TempRepo() as repo:
            run = repo.write_run("r.jsonl", _run_records())
            rc, _lines = _merge_main(
                ["--merge-model", TEST_MODEL, os.path.abspath(run)]
            )
            merged = json.loads(repo.baselines_bytes())
        self.assertEqual(rc, 0)
        self.assertEqual(merged["generated_from"][-1], "runs/r.jsonl")

    def test_study_2_rebuild_path_is_what_it_was(self):
        """Without --merge-model the command is the original builder: it
        writes build_baselines() of the given records, sorted keys, indent
        2, NO trailing newline."""
        with _TempRepo() as repo:
            run = repo.write_run(
                "study.jsonl",
                _run_records(model="opus-5", response_model="claude-opus-5"),
            )
            out_path = os.path.join("canary", "rebuilt.json")
            rc, lines = _merge_main([run, "--out", out_path])
            with open(out_path, "rb") as fh:
                written = fh.read()
            untouched = repo.baselines_bytes()
        self.assertEqual(rc, 0)
        self.assertEqual(untouched, self.raw)
        rebuilt = json.loads(written)
        self.assertEqual(
            written, json.dumps(rebuilt, indent=2, sort_keys=True).encode()
        )
        self.assertFalse(written.endswith(b"\n"))
        self.assertEqual(
            sorted(rebuilt),
            ["cells", "extraction_golden", "generated_from", "generated_utc",
             "response_models"],
        )
        self.assertEqual(rebuilt["generated_from"], [run])
        self.assertEqual(len(rebuilt["cells"]), 9)
        self.assertEqual(
            lines,
            [f"baselines: 9 cells, extraction golden 'PO-83614-QN' -> "
             f"{out_path}"],
        )


class TestRunThenMergeThenProbe(unittest.TestCase):
    def test_a_stubbed_baseline_run_feeds_the_merge_and_the_analyzer(self):
        with _synthetic_canary_model(), _TempRepo() as repo:
            stubs = _stub_planes(response_model=TEST_MODEL_ID)
            with _no_sleep(), contextlib.redirect_stdout(io.StringIO()):
                rc, name = run_baseline(
                    TEST_MODEL, 20, out_dir="runs", plane_clients=stubs,
                    identity={"aws_account": None}, stamp=STAMP,
                )
                self.assertEqual(rc, 0)
                # one day's probe of the same model, same stubs
                daily_items = [
                    it for it in build_schedule("canary")
                    if it["meta"]["model"] == TEST_MODEL
                ]
                engine = Engine(
                    daily_items, os.path.join("runs", "daily.jsonl"), 4, 1,
                    run_info={"window": "canary", "mode": "canary",
                              "run_name": "canary-canary-x"},
                    plane_clients=stubs,
                )
                engine.run()
            run_path = os.path.join("runs", f"{name}.jsonl")
            self.assertEqual(len(_read_jsonl(run_path)), 180)
            rc, lines = _merge_main(["--merge-model", TEST_MODEL, run_path])
            self.assertEqual(rc, 0, lines)
            merged = json.loads(repo.baselines_bytes())
            daily = _read_jsonl(os.path.join("runs", "daily.jsonl"))
        self.assertEqual(len(daily), 48)
        self.assertEqual(
            merged["generated_from"][-1],
            f"runs/canary-baseline-{TEST_MODEL}-{STAMP}.jsonl",
        )
        result = evaluate_canary(daily, merged)
        self.assertEqual(result["status"], "GREEN", result)
        self.assertEqual(result["totals"]["cells_probed"], 9)


# ---------------------------------------------- the committed baselines --

class TestCommittedBaselinesCoverTheCanary(unittest.TestCase):
    def setUp(self):
        _raw, self.committed = _committed()

    def test_study_models_are_fully_covered(self):
        for model in MODELS:
            self.assertEqual(missing_canary_cells(self.committed, model), [])
            self.assertTrue(self.committed["response_models"][model])

    def test_a_canary_only_model_is_covered_fully_or_not_yet(self):
        """Half a baseline is a daily alarm: once any cell or the identity
        entry of a canary-only model is committed, every cell the canary
        probes for it AS COMMITTED must be. Until the first merge this
        test skips, and says so."""
        pending = []
        with as_committed():
            for model in CANARY_ONLY_MODELS:
                cells = [cell_key2(cell) for cell, _n in canary_cells(model)]
                present = [c for c in cells if c in self.committed["cells"]]
                identity = self.committed["response_models"].get(model)
                if not present and not identity:
                    pending.append(model)
                    continue
                self.assertEqual(
                    missing_canary_cells(self.committed, model), [],
                    f"{model}: baseline covers {len(present)} of "
                    f"{len(cells)} cells the canary probes",
                )
                self.assertTrue(
                    identity, f"{model}: no response_models entry"
                )
        if pending:
            self.skipTest(
                f"no committed baseline yet for {pending}: run "
                f"harness.canary_baseline_run and merge it BEFORE this "
                f"code reaches the daily canary (a probed model without a "
                f"baseline is RED on identity)"
            )


# ------------------------------------------------------ the daily script --

BLOCK_START = "# Bedrock project id for Opus 5.6"
FAKE_PLIST_VALUE = "plist-project-id-not-real"


def _script_text():
    with open(DAILY_SCRIPT, encoding="utf-8") as fh:
        return fh.read()


def _project_block():
    """The script's project-variable check: from its comment to the blank
    line that ends it."""
    lines = _script_text().splitlines()
    start = next(i for i, line in enumerate(lines)
                 if line.startswith(BLOCK_START))
    end = next(i for i in range(start, len(lines)) if not lines[i].strip())
    return "\n".join(lines[start:end])


class TestDailyScriptProjectCheck(unittest.TestCase):
    def test_script_checks_exactly_the_variables_the_canary_needs(self):
        """Against the configuration AS COMMITTED: a variable the canary
        needs and the script does not check runs into per-call failures; a
        variable the script demands and the canary no longer needs stops
        the whole canary for nothing. Change both together."""
        script = _script_text()
        read_from_plist = set(
            re.findall(r"Print :EnvironmentVariables:([A-Z0-9_]+)", script)
        ) - {"SLACK_BOT_TOKEN"}
        self.assertEqual(
            read_from_plist, set(COMMITTED_PROJECT_ENVS.values())
        )
        for name in read_from_plist:
            self.assertIn(f'FATAL: {name} not set (plist env)', script)
            self.assertIn(f"export {name}", script)

    def test_check_sits_beside_the_workspace_check_before_the_run(self):
        script = _script_text()
        workspace = script.index('FATAL: ANTHROPIC_AWS_WORKSPACE_ID not set')
        project = script.index(BLOCK_START)
        run = script.index('"$PY" -m harness.runner --mode canary')
        self.assertLess(workspace, project)
        self.assertLess(project, run)

    def test_no_line_prints_the_value(self):
        for line in _script_text().splitlines():
            if "echo" in line or "post_slack" in line or "print" in line:
                self.assertNotIn("$CANARY_BEDROCK_PROJECT", line)
                self.assertNotIn("${CANARY_BEDROCK_PROJECT", line)

    def test_existing_checks_and_formats_are_untouched(self):
        script = _script_text()
        for expected in (
            'echo "[canary $STAMP] FATAL: ANTHROPIC_AWS_WORKSPACE_ID not set (plist env)"',
            'post_slack ":rotating_light:" "FATAL — workspace id unset; canary did not run"',
            '"$PY" -m harness.runner --mode canary --window canary --out runs',
            'SUMMARY=$(grep -m1 "^CANARY " "$SUMMARY_FILE" || echo "CANARY UNKNOWN")',
            'DETAIL=$(grep -E "^  (RED|YELLOW) " "$SUMMARY_FILE" | head -4)',
        ):
            self.assertIn(expected, script)


@unittest.skipUnless(
    os.path.exists("/usr/libexec/PlistBuddy") and os.path.exists("/bin/bash"),
    "needs macOS PlistBuddy and bash",
)
class TestDailyScriptProjectBlockRuns(unittest.TestCase):
    """The block itself, cut out of the script and run by bash under a
    scratch HOME, so the only plist it can see is one this test wrote."""

    def _run_block(self, home, environ):
        harness = "\n".join([
            "set -u",
            "STAMP=test",
            'post_slack() { echo "SLACK $1 $2"; }',
            _project_block(),
            'echo "CONTINUED"',
            "/bin/sh -c '[ -n \"${" + PROJECT_ENV + ":-}\" ] "
            "&& echo EXPORTED || echo NOT-EXPORTED'",
        ])
        env = {"HOME": home, "PATH": "/usr/bin:/bin"}
        env.update(environ)
        done = subprocess.run(
            ["/bin/bash", "-c", harness], env=env, capture_output=True,
            text=True, timeout=30,
        )
        return done.returncode, done.stdout.splitlines(), done.stderr

    def _write_plist(self, home, variables):
        agents = os.path.join(home, "Library", "LaunchAgents")
        os.makedirs(agents)
        path = os.path.join(agents, "com.isimplifyme.determinism-canary.plist")
        with open(path, "wb") as fh:
            plistlib.dump({"EnvironmentVariables": variables}, fh)

    def test_set_in_the_environment(self):
        with tempfile.TemporaryDirectory() as home:
            rc, out, err = self._run_block(home, {PROJECT_ENV: "env-value"})
        self.assertEqual((rc, out, err), (0, ["CONTINUED", "EXPORTED"], ""))

    def test_unset_everywhere_is_fatal_exit_3(self):
        """No plist at all: PlistBuddy exits 1 yet prints a notice on
        stdout. That notice must not be taken for a project id."""
        with tempfile.TemporaryDirectory() as home:
            rc, out, _err = self._run_block(home, {})
            self.assertEqual(os.listdir(home), [])  # and nothing created
        self.assertEqual(rc, 3)
        self.assertEqual(out, [
            f"[canary test] FATAL: {PROJECT_ENV} not set (plist env)",
            "SLACK :rotating_light: FATAL — Bedrock project id unset; "
            "canary did not run",
        ])

    def test_empty_in_the_environment_and_absent_from_the_plist(self):
        with tempfile.TemporaryDirectory() as home:
            self._write_plist(home, {"SOMETHING_ELSE": "x"})
            rc, out, _err = self._run_block(home, {PROJECT_ENV: ""})
        self.assertEqual(rc, 3)
        self.assertIn("FATAL", out[0])

    def test_read_from_the_plist_exported_and_never_printed(self):
        with tempfile.TemporaryDirectory() as home:
            self._write_plist(home, {PROJECT_ENV: FAKE_PLIST_VALUE})
            rc, out, err = self._run_block(home, {})
        self.assertEqual((rc, out), (0, ["CONTINUED", "EXPORTED"]))
        self.assertNotIn(FAKE_PLIST_VALUE, "\n".join(out) + err)


if __name__ == "__main__":
    unittest.main()
