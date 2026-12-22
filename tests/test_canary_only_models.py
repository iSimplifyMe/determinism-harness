"""Canary-only models: the table, the schedule, the request, the order.

Claude Opus 5.6 joined the daily canary on 2026-12-22 as a canary-only
model (harness.config.CANARY_ONLY_MODELS): probed every day, part of no
study. These tests cover what that added. tests/test_study_grids_frozen.py
proves the study schedules did not move; tests/test_canary_analyzer_contract.py
that the analyzer needed no change.

Stdlib, stub planes, dry runs: no network, no SDK client, no credential.

Everything here runs against the reference configuration of opus-5-6 (all
three planes, project variable set: tests/canary_reference.py), so a
deployment change such as dropping a door does not disturb the tests of the
machinery. TestCommittedCanaryPlan pins the plan as committed.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from harness import runner
from harness.config import (
    CANARY,
    CANARY_ONLY_MESSAGES_MODEL_IDS,
    CANARY_ONLY_MODELS,
    MESSAGES_MODEL_IDS,
    MODELS,
    PLANES,
    canary_bedrock_project_env,
    canary_bedrock_project_envs,
    canary_cells,
    canary_model_cfg,
    canary_plane_model_id,
    canary_planes,
    canary_thinking_arm,
    cell_key2,
    plane_model_id,
)
from harness.request_builder import canonical_bytes, sha256_hex
from harness.runner import (
    Engine,
    bedrock_project_envs,
    build_schedule,
    missing_bedrock_project_envs,
    missing_plane_credentials,
    order_canary_schedule,
    schedule_digest,
)
from harness.tasks import TASKS
from tests.canary_reference import (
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


TASK_KEYS = ("structured_json", "extraction", "classification")
SAMPLING_KEYS = ("temperature", "top_p", "top_k")
SEED = 20260727

# schedule_sha256 of every canary manifest from 2026-07-30 to 2026-12-22:
# the study-model calls in their shuffled order (144 calls, 27 cells).
HISTORICAL_CANARY_ORDER_SHA256 = (
    "37006eaeda3c213508a611c20af9e20bbe29946db9a600087e4370fc4ba15fa5"
)


def _opus56_items(items=None):
    items = build_schedule("canary") if items is None else items
    return [it for it in items if it["meta"]["model"] == OPUS56]


def _narrow_planes(*planes):
    """Give opus-5-6 a `planes` entry for the duration of a `with`."""
    return mock.patch.dict(CANARY_ONLY_MODELS[OPUS56], {"planes": planes})


class TestCommittedCanaryPlan(unittest.TestCase):
    """The plan AS COMMITTED. Change these assertions, on purpose, when a
    door is added to or dropped from a canary-only model; nothing else in
    this module depends on that choice."""

    def test_opus_5_6_is_probed_on_all_three_planes_192_calls_a_day(self):
        with as_committed():
            self.assertEqual(canary_planes(OPUS56), PLANES)
            items = build_schedule("canary")
        self.assertEqual(len(items), 144 + 48)
        self.assertEqual(len({it["cell"] for it in items}), 27 + 9)

    def test_its_bedrock_calls_name_the_project_variable(self):
        with as_committed():
            self.assertEqual(
                canary_bedrock_project_envs(), {OPUS56: PROJECT_ENV}
            )


class TestCanaryOnlyTable(unittest.TestCase):
    def test_tables_are_disjoint_from_the_study_tables(self):
        self.assertEqual(set(CANARY_ONLY_MODELS) & set(MODELS), set())
        self.assertEqual(
            set(CANARY_ONLY_MESSAGES_MODEL_IDS), set(CANARY_ONLY_MODELS)
        )
        self.assertEqual(
            set(CANARY_ONLY_MESSAGES_MODEL_IDS) & set(MESSAGES_MODEL_IDS),
            set(),
        )

    def test_opus_5_6_facts(self):
        cfg = CANARY_ONLY_MODELS[OPUS56]
        self.assertEqual(cfg["thinking_arms"], ("adaptive",))  # ONE arm
        self.assertEqual(cfg["effort"], "medium")
        self.assertEqual(cfg["max_tokens"], MODELS["opus-5"]["max_tokens"])
        self.assertEqual(cfg["max_tokens"], 16000)
        self.assertFalse(cfg["supports_sampling"])
        self.assertEqual(cfg["family"], "claude-5")
        self.assertEqual(
            CANARY_ONLY_MESSAGES_MODEL_IDS[OPUS56], "claude-opus-5-6"
        )

    def test_bedrock_is_the_us_profile_and_only_that(self):
        cfg = CANARY_ONLY_MODELS[OPUS56]
        self.assertEqual(
            cfg["profiles"], {"us": "us.anthropic.claude-opus-5-6"}
        )
        self.assertEqual(
            canary_plane_model_id("bedrock", OPUS56),
            "us.anthropic.claude-opus-5-6",
        )
        for item in _opus56_items():
            self.assertNotIn("global.", item["model_id"])

    def test_canary_lists_it_after_the_three_study_models(self):
        self.assertEqual(
            CANARY["models"], ("opus-5", "sonnet-5", "haiku-4-5", OPUS56)
        )

    def test_one_lookup_serves_both_kinds_of_model(self):
        for key in MODELS:
            self.assertIs(canary_model_cfg(key), MODELS[key])
            for plane in PLANES:
                self.assertEqual(
                    canary_plane_model_id(plane, key),
                    plane_model_id(plane, key),
                )
        self.assertIs(canary_model_cfg(OPUS56), CANARY_ONLY_MODELS[OPUS56])
        for plane in ("p_aws", "anthropic_api"):
            self.assertEqual(
                canary_plane_model_id(plane, OPUS56), "claude-opus-5-6"
            )
        with self.assertRaises(KeyError):
            canary_model_cfg("opus-9")
        with self.assertRaises(ValueError):
            canary_plane_model_id("vertex", OPUS56)

    def test_arm_per_model(self):
        self.assertEqual(canary_thinking_arm("opus-5"), "adaptive")
        self.assertEqual(canary_thinking_arm("sonnet-5"), "adaptive")
        self.assertEqual(canary_thinking_arm("haiku-4-5"), "none")
        self.assertEqual(canary_thinking_arm(OPUS56), "adaptive")

    def test_an_arm_the_model_does_not_list_is_refused(self):
        """A 5-family model whose only arm were `disabled`, or a non-5
        model listed as adaptive-only, must not be scheduled at all."""
        for family, arms in (("claude-5", ("disabled",)),
                             ("claude-4x", ("adaptive",))):
            with mock.patch.dict(
                CANARY_ONLY_MODELS[OPUS56],
                {"family": family, "thinking_arms": arms},
            ):
                with self.assertRaises(ValueError):
                    canary_thinking_arm(OPUS56)
                with self.assertRaises(ValueError):
                    build_schedule("canary")


class TestCanarySchedule(unittest.TestCase):
    def test_192_calls_36_cells_with_all_three_planes(self):
        items = build_schedule("canary")
        self.assertEqual(len(items), 144 + 48)
        self.assertEqual(len({it["cell"] for it in items}), 27 + 9)
        mine = _opus56_items(items)
        self.assertEqual(len(mine), 48)
        self.assertEqual(
            {it["cell"] for it in mine},
            {
                f"{OPUS56}|{task}|{plane}|adaptive"
                for task in TASK_KEYS for plane in PLANES
            },
        )
        per_cell = {}
        for it in mine:
            per_cell.setdefault(it["cell"], []).append(it["repeat"])
        for cell, repeats in per_cell.items():
            n = 10 if "|structured_json|" in cell else 3
            self.assertEqual(sorted(repeats), list(range(n)), cell)

    def test_study_model_items_come_first_in_their_old_order(self):
        items = build_schedule("canary")
        self.assertTrue(
            all(it["meta"]["model"] in MODELS for it in items[:144])
        )
        self.assertEqual(_opus56_items(items), items[144:])

    def test_cells_and_meta_match_the_config_enumeration(self):
        cells = [cell for cell, _n in canary_cells(OPUS56)]
        self.assertEqual(len(cells), 9)
        by_cell = {it["cell"]: it for it in _opus56_items()}
        for cell in cells:
            item = by_cell[cell_key2(cell)]
            self.assertEqual(item["meta"], cell)
            self.assertEqual(item["meta"]["canary"], True)
            self.assertEqual(item["plane"], cell["plane"])

    def test_one_planned_request_per_cell(self):
        shas = {}
        for it in _opus56_items():
            shas.setdefault(it["cell"], set()).add(it["sha"])
        for cell, seen in shas.items():
            self.assertEqual(len(seen), 1, cell)


class TestOpus56RequestIsLegal(unittest.TestCase):
    """Adaptive thinking, effort medium, no sampling parameter, no
    disabled-thinking arm, max_tokens 16000: the request the vendor
    documentation allows, on every plane."""

    def _check_body(self, body, task):
        self.assertEqual(body["thinking"], {"type": "adaptive"})
        self.assertEqual(body["output_config"], {"effort": "medium"})
        self.assertEqual(body["max_tokens"], 16000)
        self.assertEqual(
            body["messages"],
            [{"role": "user", "content": [
                {"type": "text", "text": TASKS[task]["prompt"]}
            ]}],
        )
        for key in SAMPLING_KEYS:
            self.assertNotIn(key, body)

    def test_bedrock_bodies(self):
        seen = 0
        for it in _opus56_items():
            if it["plane"] != "bedrock":
                continue
            seen += 1
            self.assertEqual(it["model_id"], "us.anthropic.claude-opus-5-6")
            self.assertIsInstance(it["payload"], bytes)
            body = json.loads(it["payload"])
            self.assertEqual(
                set(body),
                {"anthropic_version", "max_tokens", "messages",
                 "output_config", "thinking"},
            )
            self.assertEqual(body["anthropic_version"], "bedrock-2023-05-31")
            self._check_body(body, it["meta"]["task"])
            self.assertEqual(it["sha"], sha256_hex(it["payload"]))
        self.assertEqual(seen, 16)

    def test_messages_plane_params(self):
        seen = 0
        for it in _opus56_items():
            if it["plane"] == "bedrock":
                continue
            seen += 1
            self.assertEqual(it["model_id"], "claude-opus-5-6")
            params = it["payload"]
            self.assertEqual(
                set(params),
                {"model", "max_tokens", "messages", "output_config",
                 "thinking"},
            )
            self.assertEqual(params["model"], "claude-opus-5-6")
            self._check_body(params, it["meta"]["task"])
            self.assertEqual(
                it["sha"], sha256_hex(canonical_bytes(params))
            )
        self.assertEqual(seen, 32)

    def test_no_disabled_thinking_anywhere(self):
        for it in _opus56_items():
            self.assertEqual(it["meta"]["thinking"], "adaptive")
            payload = it["payload"]
            if isinstance(payload, bytes):
                payload = json.loads(payload)
            self.assertNotEqual(payload["thinking"].get("type"), "disabled")

    def test_same_payload_path_as_opus_5_adaptive(self):
        """Bedrock bodies carry no model field, so the opus-5-6 body is the
        opus-5 adaptive body byte for byte; on the Messages planes the two
        differ in `model` alone. The two Messages planes plan one request."""
        by_cell = {it["cell"]: it for it in build_schedule("canary")}
        for task in TASK_KEYS:
            new = by_cell[f"{OPUS56}|{task}|bedrock|adaptive"]
            old = by_cell[f"opus-5|{task}|bedrock|adaptive"]
            self.assertEqual(new["payload"], old["payload"])
            self.assertEqual(new["sha"], old["sha"])
            for plane in ("p_aws", "anthropic_api"):
                new = dict(by_cell[f"{OPUS56}|{task}|{plane}|adaptive"]["payload"])
                old = dict(by_cell[f"opus-5|{task}|{plane}|adaptive"]["payload"])
                self.assertEqual(new.pop("model"), "claude-opus-5-6")
                self.assertEqual(old.pop("model"), "claude-opus-5")
                self.assertEqual(new, old)
            self.assertEqual(
                by_cell[f"{OPUS56}|{task}|p_aws|adaptive"]["sha"],
                by_cell[f"{OPUS56}|{task}|anthropic_api|adaptive"]["sha"],
            )


class TestPerModelPlanes(unittest.TestCase):
    def test_without_a_planes_entry_every_plane_is_probed(self):
        self.assertNotIn("planes", CANARY_ONLY_MODELS[OPUS56])
        self.assertEqual(canary_planes(OPUS56), PLANES)
        for key in MODELS:
            self.assertEqual(canary_planes(key), PLANES)

    def test_a_subset_drops_that_doors_cells_and_nothing_else(self):
        full = build_schedule("canary")
        with _narrow_planes("p_aws", "anthropic_api"):
            self.assertEqual(
                canary_planes(OPUS56), ("p_aws", "anthropic_api")
            )
            items = build_schedule("canary")
        self.assertEqual(len(items), 144 + 32)
        self.assertEqual(len({it["cell"] for it in items}), 27 + 6)
        self.assertEqual(
            {it["plane"] for it in _opus56_items(items)},
            {"p_aws", "anthropic_api"},
        )
        key = lambda it: (it["cell"], it["repeat"], it["sha"], it["model_id"])
        self.assertEqual(
            [key(it) for it in items[:144]], [key(it) for it in full[:144]]
        )

    def test_order_follows_planes_however_the_subset_is_written(self):
        with _narrow_planes("anthropic_api", "bedrock"):
            self.assertEqual(
                canary_planes(OPUS56), ("bedrock", "anthropic_api")
            )

    def test_unknown_or_empty_subset_is_refused(self):
        for bad in (("vertex",), ("bedrock", "vertex"), ()):
            with _narrow_planes(*bad):
                with self.assertRaises(ValueError):
                    canary_planes(OPUS56)
                with self.assertRaises(ValueError):
                    build_schedule("canary")

    def test_study_models_always_get_every_plane(self):
        with _narrow_planes("p_aws"):
            for key in MODELS:
                self.assertEqual(canary_planes(key), PLANES)


class TestCanaryOrder(unittest.TestCase):
    def test_study_block_is_the_order_of_every_run_since_july(self):
        ordered = order_canary_schedule(build_schedule("canary"), SEED)
        self.assertEqual(len(ordered), 192)
        self.assertEqual(
            schedule_digest(ordered[:144]), HISTORICAL_CANARY_ORDER_SHA256
        )
        self.assertEqual(
            {it["meta"]["model"] for it in ordered[144:]}, {OPUS56}
        )

    def test_it_is_a_seeded_permutation(self):
        items = build_schedule("canary")
        first = order_canary_schedule(items, SEED)
        again = order_canary_schedule(build_schedule("canary"), SEED)
        ident = lambda it: (it["cell"], it["repeat"])
        self.assertEqual(
            [ident(it) for it in first], [ident(it) for it in again]
        )
        self.assertEqual(
            sorted(ident(it) for it in first),
            sorted(ident(it) for it in items),
        )
        tail = [ident(it) for it in first[144:]]
        self.assertNotEqual(tail, [ident(it) for it in items[144:]])
        other = order_canary_schedule(build_schedule("canary"), SEED + 1)
        self.assertNotEqual(
            [ident(it) for it in other[:144]],
            [ident(it) for it in first[:144]],
        )

    def test_narrowing_a_canary_only_model_does_not_move_a_study_call(self):
        with _narrow_planes("anthropic_api"):
            ordered = order_canary_schedule(build_schedule("canary"), SEED)
        self.assertEqual(len(ordered), 144 + 16)
        self.assertEqual(
            schedule_digest(ordered[:144]), HISTORICAL_CANARY_ORDER_SHA256
        )


def _run_main(argv):
    old = sys.argv
    sys.argv = ["runner"] + argv
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            rc = runner.main()
    finally:
        sys.argv = old
    return rc, out.getvalue().splitlines()


class TestRunnerDryRun(unittest.TestCase):
    def test_canary_dry_run_plans_192_and_names_what_it_needs(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, lines = _run_main([
                "--mode", "canary", "--window", "canary", "--dry-run",
                "--out", tmp,
            ])
            names = os.listdir(tmp)
            self.assertEqual(len(names), 1)
            self.assertTrue(names[0].startswith("canary-canary-"))
            self.assertTrue(names[0].endswith(".dryrun.manifest.json"))
            with open(os.path.join(tmp, names[0]), encoding="utf-8") as fh:
                manifest = json.load(fh)
        self.assertEqual(rc, 0)
        self.assertEqual(lines[0], "DRY RUN: 192 calls across 36 cells")
        self.assertIn(
            f"a live run needs {PROJECT_ENV} in its environment (Bedrock "
            f"project id for us.anthropic.claude-opus-5-6; the value is "
            f"never printed or recorded)",
            lines,
        )
        self.assertEqual(manifest["n_items"], 192)
        self.assertEqual(manifest["n_cells"], 36)
        self.assertEqual(manifest["mode"], "canary")
        self.assertEqual(manifest["schema"], 2)
        self.assertEqual(
            manifest["planes"], ["anthropic_api", "bedrock", "p_aws"]
        )
        self.assertEqual(
            manifest["schedule_blocking"], "study-models-then-canary-only"
        )
        self.assertEqual(
            manifest["study_block_schedule_sha256"],
            HISTORICAL_CANARY_ORDER_SHA256,
        )
        self.assertEqual(
            manifest["bedrock_project_env"],
            {PROJECT_ENV: ["us.anthropic.claude-opus-5-6"]},
        )
        self.assertEqual(
            manifest["schedule_sha256"],
            schedule_digest(
                order_canary_schedule(build_schedule("canary"), SEED)
            ),
        )

    def test_study_dry_run_manifest_gains_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, lines = _run_main([
                "--mode", "study2-pilot", "--window", "pilot", "--dry-run",
                "--out", tmp,
            ])
            with open(
                os.path.join(tmp, os.listdir(tmp)[0]), encoding="utf-8"
            ) as fh:
                manifest = json.load(fh)
        self.assertEqual(rc, 0)
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], "DRY RUN: 1200 calls across 60 cells")
        for key in ("schedule_blocking", "study_block_schedule_sha256",
                    "bedrock_project_env"):
            self.assertNotIn(key, manifest)


class _Exploding:
    """Stands in for anything a test must never reach."""

    def __init__(self, what):
        self._what = what

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"{self._what} must not be reached")

    def __getattr__(self, name):
        raise AssertionError(f"{self._what}.{name} must not be reached")


class TestRunStopsBeforeTheFirstCall(unittest.TestCase):
    """A live canary run that lacks a credential or the project variable
    exits 3 before any client exists. Everything past that point is
    replaced by an object that fails the test if touched."""

    def _live(self, environ):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, environ, clear=True), \
                mock.patch.object(runner, "Engine", _Exploding("Engine")), \
                mock.patch.object(
                    runner, "make_plane", _Exploding("make_plane")), \
                mock.patch.dict(sys.modules, {"boto3": _Exploding("boto3")}):
            rc, lines = _run_main([
                "--mode", "canary", "--window", "canary", "--out", tmp,
            ])
            written = os.listdir(tmp)
        return rc, lines, written

    def test_nothing_set(self):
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

    def test_only_the_project_variable_missing_or_empty(self):
        for extra in ({}, {PROJECT_ENV: ""}):
            environ = {
                "ANTHROPIC_AWS_WORKSPACE_ID": "placeholder",
                "ANTHROPIC_API_KEY": "placeholder",
            }
            environ.update(extra)
            rc, lines, written = self._live(environ)
            self.assertEqual(rc, 3)
            self.assertEqual(lines, [
                f"MISSING SETTING: {PROJECT_ENV} "
                f"(Bedrock project id for us.anthropic.claude-opus-5-6)",
            ])
            self.assertEqual(written, [])


class TestRequirementHelpers(unittest.TestCase):
    def test_missing_plane_credentials_by_name(self):
        both = {"p_aws", "anthropic_api", "bedrock"}
        self.assertEqual(
            missing_plane_credentials(both, environ={}),
            [
                "ANTHROPIC_AWS_WORKSPACE_ID (Claude Platform on AWS)",
                "ANTHROPIC_API_KEY (first-party plane, run-scoped)",
            ],
        )
        self.assertEqual(
            missing_plane_credentials(
                both,
                environ={"ANTHROPIC_AWS_WORKSPACE_ID": "w",
                         "ANTHROPIC_API_KEY": "k"},
            ),
            [],
        )
        self.assertEqual(missing_plane_credentials({"bedrock"}, environ={}), [])
        self.assertEqual(
            missing_plane_credentials(
                {"p_aws"}, environ={"ANTHROPIC_AWS_WORKSPACE_ID": ""}
            ),
            ["ANTHROPIC_AWS_WORKSPACE_ID (Claude Platform on AWS)"],
        )

    def test_bedrock_project_variable_by_name(self):
        schedule = build_schedule("canary")
        self.assertEqual(
            bedrock_project_envs(schedule),
            {PROJECT_ENV: ["us.anthropic.claude-opus-5-6"]},
        )
        label = (
            f"{PROJECT_ENV} "
            f"(Bedrock project id for us.anthropic.claude-opus-5-6)"
        )
        self.assertEqual(
            missing_bedrock_project_envs(schedule, environ={}), [label]
        )
        for empty in ("", "   "):
            self.assertEqual(
                missing_bedrock_project_envs(
                    schedule, environ={PROJECT_ENV: empty}
                ),
                [label],
            )
        self.assertEqual(
            missing_bedrock_project_envs(
                schedule, environ={PROJECT_ENV: "placeholder"}
            ),
            [],
        )

    def test_study_schedules_need_no_project_variable(self):
        for mode in ("pilot", "study2-pilot", "study2-positive-control",
                     "study2-q3-streaming", "study2-q4-lengths"):
            schedule = build_schedule(mode)
            self.assertEqual(bedrock_project_envs(schedule), {}, mode)
            self.assertEqual(
                missing_bedrock_project_envs(schedule, environ={}), [], mode
            )


class TestBedrockProjectSetting(unittest.TestCase):
    def test_only_opus_5_6_has_it_and_it_is_a_variable_name(self):
        self.assertEqual(canary_bedrock_project_env(OPUS56), PROJECT_ENV)
        self.assertRegex(PROJECT_ENV, r"^[A-Z][A-Z0-9_]*$")
        for key in MODELS:
            self.assertIsNone(canary_bedrock_project_env(key))
            self.assertNotIn("bedrock_project_env", MODELS[key])
        self.assertEqual(canary_bedrock_project_envs(), {OPUS56: PROJECT_ENV})

    def test_not_needed_when_bedrock_is_not_probed(self):
        with _narrow_planes("p_aws", "anthropic_api"):
            self.assertEqual(canary_bedrock_project_envs(), {})
            self.assertEqual(bedrock_project_envs(build_schedule("canary")), {})

    def test_only_its_bedrock_items_carry_the_variable_name(self):
        for it in build_schedule("canary"):
            mine = it["meta"]["model"] == OPUS56 and it["plane"] == "bedrock"
            if mine:
                self.assertEqual(it["bedrock_project_env"], PROJECT_ENV)
            else:
                self.assertNotIn("bedrock_project_env", it)

    def test_the_setting_changes_no_request_byte(self):
        """A header, not a body field: with and without the setting the
        planned payload and its hash are identical."""
        with_setting = {
            it["cell"]: (it["payload"], it["sha"], it["model_id"])
            for it in _opus56_items()
        }
        cfg = dict(CANARY_ONLY_MODELS[OPUS56])
        del cfg["bedrock_project_env"]
        with mock.patch.dict(CANARY_ONLY_MODELS, {OPUS56: cfg}):
            items = _opus56_items()
            without = {
                it["cell"]: (it["payload"], it["sha"], it["model_id"])
                for it in items
            }
            self.assertTrue(
                all("bedrock_project_env" not in it for it in items)
            )
        self.assertEqual(with_setting, without)


class _RecordingPlane:
    def __init__(self):
        self.calls = []

    def invoke(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return {
            "ok": True, "latency_ms": 1, "request_id": "req",
            "response_id": "msg", "response_model": "m",
            "stop_reason": "end_turn", "usage": {}, "text": "T",
            "text_sha256": "ts", "wire_sha256": "ws",
        }


class TestEnginePassesTheVariableName(unittest.TestCase):
    def test_project_env_reaches_the_plane_for_opus_5_6_only(self):
        wanted = (
            f"{OPUS56}|extraction|bedrock|adaptive",
            "opus-5|extraction|bedrock|adaptive",
            "haiku-4-5|extraction|bedrock|none",
        )
        items = [it for it in build_schedule("canary") if it["cell"] in wanted]
        self.assertEqual(len(items), 9)
        plane = _RecordingPlane()
        with tempfile.TemporaryDirectory() as tmp:
            engine = Engine(
                items, os.path.join(tmp, "out.jsonl"), concurrency=3, seed=1,
                run_info={"mode": "test"}, plane_clients={"bedrock": plane},
            )
            engine._sleep = lambda seconds: None
            with contextlib.redirect_stdout(io.StringIO()):
                summary = engine.run()
        self.assertEqual(summary["done"], 9)
        self.assertEqual(summary["failures"], 0)
        seen = {"with": 0, "without": 0}
        for (model_id, payload), kwargs in plane.calls:
            self.assertIsInstance(payload, bytes)
            if model_id == "us.anthropic.claude-opus-5-6":
                self.assertEqual(
                    kwargs, {"stream": False, "project_env": PROJECT_ENV}
                )
                seen["with"] += 1
            else:
                # exactly the call a study model got before the change
                self.assertEqual(kwargs, {"stream": False})
                seen["without"] += 1
        self.assertEqual(seen, {"with": 3, "without": 6})


if __name__ == "__main__":
    unittest.main()
