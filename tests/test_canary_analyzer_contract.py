"""The canary analyzer's contract, pinned.

Two things read the analyzer's output and must keep working when a model is
added to the canary: scripts/canary_daily.sh posts the first `CANARY ...`
line plus up to four `  RED|YELLOW ...` lines to Slack, and a watcher
classifies that message by regex. So the line formats are an interface.

Claude Opus 5.6 joined the canary on 2026-12-22 as a canary-only model. The
analyzer is generic over cell ids and model keys and needed NO change for
it; this module is the evidence. It uses nothing the change added, and it
passes unmodified on the tree before the change: the expected lines below
are what the analyzer printed then.

Synthetic records only: stdlib, no network.
"""
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import unittest

from analysis import analyze_canary
from analysis.analyze_canary import evaluate_canary
from harness.canary_baselines import build_baselines

PLANES = ("bedrock", "p_aws", "anthropic_api")
SJ = {
    "sku": "CS220-BDG-K",
    "name": "Corvid CS-220 badge printer",
    "quantity_on_hand": 17,
    "unit_price_usd": 349.50,
    "reorder_threshold": 6,
    "in_stock": True,
}
GOOD_SJ = json.dumps(SJ)
PO = "PO-83614-QN"

# model key -> (thinking arm, response model id the door returns)
MODELS = {
    "opus-5": ("adaptive", "claude-opus-5"),
    "sonnet-5": ("adaptive", "claude-sonnet-5"),
    "haiku-4-5": ("none", "claude-haiku-4-5-20251001"),
    "opus-5-6": ("adaptive", "claude-opus-5-6"),
}

# The watcher's rules for this producer, copied 2026-12-22 from the private
# ~/scripts/slack-watch.py (compiled there with re.I | re.S, searched in
# this order, first match wins). Kept here so a format change that would
# re-route a canary message fails a test in this repo.
WATCHER_RULES = (
    ("canary-green", r"\*Determinism canary\* CANARY GREEN"),
    ("canary-yellow", r"\*Determinism canary\* CANARY YELLOW"),
    ("canary-refusal-known",
     r"\*Determinism canary\* CANARY RED \S+ red=1 yellow=\d+ over \d+ calls "
     r"\(0 transport failures, [1-4] refusals, 0 abnormal stops\)"
     r"\s*\n\s*RED\s+refusal:opus-5\|structured_json\|bedrock\|adaptive: "
     r"[1-4] of \d+ calls returned stop_reason=refusal "
     r"\[category: cyber=[1-4]\](?![^\n])"),
    ("canary-bad", r"\*Determinism canary\*"),
)


def rec(model, task, plane, text, **over):
    thinking, response_model = MODELS[model]
    record = {
        "schema": 2,
        "cell": f"{model}|{task}|{plane}|{thinking}",
        "plane": plane,
        "meta_model": model,
        "meta_task": task,
        "meta_plane": plane,
        "meta_thinking": thinking,
        "meta_canary": True,
        "ok": True,
        "stop_reason": "end_turn",
        "stop_details": None,
        "text": text,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "response_model": response_model,
        "latency_ms": 1500,
        "usage": {"output_tokens": 40},
    }
    record.update(over)
    return record


def probe(model, n_sj=10, n_extraction=3, n_classification=3, planes=PLANES):
    """Clean records for one model: per plane, the three canary tasks."""
    records = []
    for plane in planes:
        records += [
            rec(model, "structured_json", plane, GOOD_SJ) for _ in range(n_sj)
        ]
        records += [
            rec(model, "extraction", plane, PO) for _ in range(n_extraction)
        ]
        records += [
            rec(model, "classification", plane, "BILLING")
            for _ in range(n_classification)
        ]
    return records


def baselines_for(*models):
    records = []
    for model in models:
        records += probe(model, 20, 20, 20)
    return build_baselines(records)


def refusal(model, plane, category="cyber"):
    return rec(
        model, "structured_json", plane, "", stop_reason="refusal",
        stop_details={"type": "refusal", "category": category},
    )


def run_analyzer(records, baselines):
    """analysis.analyze_canary.main() on temp files -> (exit code, stdout
    lines). The last line is the `log -> path` pointer."""
    with tempfile.TemporaryDirectory() as tmp:
        run_path = os.path.join(tmp, "canary-canary-synthetic.jsonl")
        with open(run_path, "w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        baselines_path = os.path.join(tmp, "baselines.json")
        with open(baselines_path, "w", encoding="utf-8") as fh:
            json.dump(baselines, fh)
        log_dir = os.path.join(tmp, "log")
        argv = sys.argv
        sys.argv = [
            "analyze_canary", run_path,
            "--baselines", baselines_path, "--out", log_dir,
        ]
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                rc = analyze_canary.main()
        finally:
            sys.argv = argv
        logs = os.listdir(log_dir)
    return rc, out.getvalue().splitlines(), logs


def slack_text(stdout_lines, icon=":rotating_light:"):
    """The message scripts/canary_daily.sh posts, rebuilt from the
    analyzer's stdout the way the script does it."""
    summary = next(
        (line for line in stdout_lines if line.startswith("CANARY ")),
        "CANARY UNKNOWN",
    )
    detail = [
        line for line in stdout_lines if re.match(r"^  (RED|YELLOW) ", line)
    ][:4]
    message = summary
    if detail:
        message += "\n" + "\n".join(detail)
    return f"{icon} *Determinism canary* {message}"


def watcher_rule(text):
    for rule_id, pattern in WATCHER_RULES:
        if re.compile(pattern, re.I | re.S).search(text):
            return rule_id
    return None


class TestOpus56NeedsNoAnalyzerChange(unittest.TestCase):
    def test_cells_with_a_baseline_are_green_on_matching_records(self):
        baselines = baselines_for("opus-5-6")
        result = evaluate_canary(probe("opus-5-6"), baselines)
        self.assertEqual(result["status"], "GREEN")
        self.assertEqual(result["red"], [])
        self.assertEqual(result["yellow"], [])
        self.assertEqual(result["totals"]["cells_probed"], 9)
        self.assertEqual(result["totals"]["records_in"], 48)
        self.assertEqual(
            result["cells"]["opus-5-6|structured_json|bedrock|adaptive"]["n"],
            10,
        )

    def test_a_response_model_other_than_the_baselines_is_red(self):
        baselines = baselines_for("opus-5-6")
        records = probe("opus-5-6")
        records.append(rec(
            "opus-5-6", "classification", "p_aws", "BILLING",
            response_model="claude-opus-5-6-20270101",
        ))
        result = evaluate_canary(records, baselines)
        self.assertEqual(result["status"], "RED")
        self.assertEqual(result["yellow"], [])
        self.assertEqual(result["red"], [{
            "check": "response_model:opus-5-6",
            "detail": "unexpected ids ['claude-opus-5-6-20270101'] "
                      "(allowed ['claude-opus-5-6'])",
        }])

    def test_its_ids_and_cells_are_its_own_not_opus_5s(self):
        """`opus-5` is a prefix of `opus-5-6`: lookups are exact, so
        neither model's baseline or identity covers the other."""
        baselines = baselines_for("opus-5", "opus-5-6")
        records = probe("opus-5") + probe("opus-5-6")
        self.assertEqual(evaluate_canary(records, baselines)["status"], "GREEN")
        records.append(rec(
            "opus-5", "classification", "bedrock", "BILLING",
            response_model="claude-opus-5-6",
        ))
        result = evaluate_canary(records, baselines)
        self.assertEqual(result["red"], [{
            "check": "response_model:opus-5",
            "detail": "unexpected ids ['claude-opus-5-6'] "
                      "(allowed ['claude-opus-5'])",
        }])

    def test_probed_without_a_baseline_it_is_red_not_just_yellow(self):
        """Why the baseline has to reach the committed file before, or
        with, the code that probes the model: nine no-baseline YELLOWs, and
        the identity check has no allowed id, which is RED."""
        baselines = baselines_for("opus-5")
        result = evaluate_canary(probe("opus-5") + probe("opus-5-6"), baselines)
        self.assertEqual(result["status"], "RED")
        self.assertEqual(result["red"], [{
            "check": "response_model:opus-5-6",
            "detail": "unexpected ids ['claude-opus-5-6'] (allowed [])",
        }])
        self.assertEqual(
            [item["check"] for item in result["yellow"]],
            [
                f"no_baseline:opus-5-6|{task}|{plane}|adaptive"
                for task in ("classification", "extraction", "structured_json")
                for plane in sorted(PLANES)
            ],
        )


class TestLineFormatsAreByteForByte(unittest.TestCase):
    """Existing cells only. Every expected line is the analyzer's output on
    the tree before 2026-12-22."""

    def test_green_summary_line_and_log_pointer(self):
        rc, lines, logs = run_analyzer(probe("opus-5"), baselines_for("opus-5"))
        self.assertEqual(rc, 0)
        self.assertEqual(len(lines), 2)
        self.assertEqual(
            lines[0],
            "CANARY GREEN — red=0 yellow=0 over 48 calls "
            "(0 transport failures, 0 refusals, 0 abnormal stops)",
        )
        self.assertTrue(lines[1].startswith("log -> "))
        self.assertEqual(len(logs), 1)
        self.assertRegex(logs[0], r"^canary-\d{8}T\d{6}Z\.json$")

    def test_every_kind_of_detail_line(self):
        baselines = baselines_for("opus-5")
        baselines["response_models"]["sonnet-5"] = ["claude-sonnet-5"]
        records = probe("opus-5")
        records += [
            rec("opus-5", "extraction", "bedrock", "", ok=False)
            for _ in range(2)
        ]
        records.append(refusal("opus-5", "bedrock"))
        records.append(rec(
            "opus-5", "extraction", "p_aws", "PO-836", stop_reason="max_tokens",
        ))
        records.append(rec(
            "opus-5", "classification", "anthropic_api", "BILLING",
            response_model="claude-opus-5-20270101",
        ))
        records.append(rec("opus-5", "extraction", "anthropic_api", "PO-00000-XX"))
        records.append(rec("opus-5", "classification", "bedrock", "REFUND"))
        records.append(rec("opus-5", "classification", "p_aws", "TECHNICAL"))
        records.append(rec("opus-5", "structured_json", "p_aws", "not json"))
        records.append(rec(
            "opus-5", "structured_json", "p_aws",
            json.dumps({k: v for k, v in SJ.items() if k != "in_stock"}),
        ))
        records.append(rec(
            "opus-5", "structured_json", "anthropic_api",
            json.dumps(dict(SJ, quantity_on_hand=99)),
        ))
        records.append(rec(
            "opus-5", "structured_json", "anthropic_api", GOOD_SJ + "\n",
        ))
        records.append(rec(
            "opus-5", "structured_json", "bedrock",
            "```json\n" + GOOD_SJ + "\n```",
        ))
        records.append(rec("sonnet-5", "extraction", "bedrock", PO))

        rc, lines, _logs = run_analyzer(records, baselines)
        self.assertEqual(rc, 2)
        self.assertEqual(lines[:-1], [
            "CANARY RED — red=9 yellow=5 over 62 calls "
            "(2 transport failures, 1 refusals, 1 abnormal stops)",
            "  RED    transport: 2 failed calls",
            "  RED    abnormal_stop:opus-5|extraction|p_aws|adaptive: "
            "1 of 4 calls returned stop_reason=max_tokens",
            "  RED    refusal:opus-5|structured_json|bedrock|adaptive: "
            "1 of 12 calls returned stop_reason=refusal [category: cyber=1]",
            "  RED    response_model:opus-5: unexpected ids "
            "['claude-opus-5-20270101'] (allowed ['claude-opus-5'])",
            "  RED    classification_format:opus-5|classification|bedrock"
            "|adaptive: off-set outputs ['REFUND']",
            "  RED    extraction:opus-5|extraction|anthropic_api|adaptive: "
            "1 values != golden: ['PO-00000-XX']",
            "  RED    sj_semantic:opus-5|structured_json|anthropic_api"
            "|adaptive: object outside the baseline golden set",
            "  RED    sj_parse:opus-5|structured_json|p_aws|adaptive: "
            "response failed to parse",
            "  RED    sj_schema:opus-5|structured_json|p_aws|adaptive: "
            "parsed object violates the schema",
            "  YELLOW label_flip:opus-5|classification|p_aws|adaptive: "
            "1 valid-but-nonmodal labels on a cell whose baseline never flips",
            "  YELLOW novel_variant:opus-5|structured_json|anthropic_api"
            "|adaptive: 1 byte-variants outside the corpus (golden "
            "semantics): ['62198b6a0ef03b127fd0b8e10b4e2c41944a9237b05"
            "09853a74e36ba2ade3b40']",
            "  YELLOW novel_variant:opus-5|structured_json|bedrock|adaptive: "
            "1 byte-variants outside the corpus (golden semantics): "
            "['6a682876718b1ab0db2396674e8f7e8c757af1958aeba12a1cbe19397132"
            "d293']",
            "  YELLOW fence_rate:opus-5|structured_json|bedrock|adaptive: "
            "fenced 1/11 outside baseline band [0, 0] (p=0.000)",
            "  YELLOW no_baseline:sonnet-5|extraction|bedrock|adaptive: "
            "probed cell has no committed baseline",
        ])
        self.assertTrue(lines[-1].startswith("log -> "))

    def test_yellow_exit_code_and_summary(self):
        records = probe("opus-5")
        records.append(rec("opus-5", "classification", "p_aws", "TECHNICAL"))
        rc, lines, _logs = run_analyzer(records, baselines_for("opus-5"))
        self.assertEqual(rc, 1)
        self.assertEqual(
            lines[0],
            "CANARY YELLOW — red=0 yellow=1 over 49 calls "
            "(0 transport failures, 0 refusals, 0 abnormal stops)",
        )


class TestSlackWatcherContract(unittest.TestCase):
    """A full day with Opus 5.6 in it: 4 models x 3 planes x 16 = 192."""

    ALL = ("opus-5", "sonnet-5", "haiku-4-5", "opus-5-6")

    def _day(self):
        records = []
        for model in self.ALL:
            records += probe(model)
        return records

    def test_daily_script_still_selects_lines_the_way_this_module_does(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(
            os.path.join(root, "scripts", "canary_daily.sh"), encoding="utf-8"
        ) as fh:
            script = fh.read()
        self.assertIn('grep -m1 "^CANARY " "$SUMMARY_FILE"', script)
        self.assertIn(
            'grep -E "^  (RED|YELLOW) " "$SUMMARY_FILE" | head -4', script
        )
        self.assertIn('" *Determinism canary* "', script)
        self.assertIn("ls -t runs/canary-canary-*.jsonl", script)

    def test_green_day_of_192_calls_is_canary_green(self):
        rc, lines, _logs = run_analyzer(self._day(), baselines_for(*self.ALL))
        self.assertEqual(rc, 0)
        self.assertEqual(
            lines[0],
            "CANARY GREEN — red=0 yellow=0 over 192 calls "
            "(0 transport failures, 0 refusals, 0 abnormal stops)",
        )
        self.assertEqual(watcher_rule(slack_text(lines)), "canary-green")

    def test_yellow_day_is_canary_yellow(self):
        records = self._day()
        records.append(rec("opus-5-6", "classification", "p_aws", "TECHNICAL"))
        rc, lines, _logs = run_analyzer(records, baselines_for(*self.ALL))
        self.assertEqual(rc, 1)
        self.assertEqual(watcher_rule(slack_text(lines)), "canary-yellow")

    def test_the_known_opus_5_refusal_is_still_demoted_at_192_calls(self):
        records = self._day()
        index = next(
            i for i, r in enumerate(records)
            if r["cell"] == "opus-5|structured_json|bedrock|adaptive"
        )
        records[index] = refusal("opus-5", "bedrock")
        rc, lines, _logs = run_analyzer(records, baselines_for(*self.ALL))
        self.assertEqual(rc, 2)
        self.assertEqual(lines[:-1], [
            "CANARY RED — red=1 yellow=0 over 192 calls "
            "(0 transport failures, 1 refusals, 0 abnormal stops)",
            "  RED    refusal:opus-5|structured_json|bedrock|adaptive: "
            "1 of 10 calls returned stop_reason=refusal [category: cyber=1]",
        ])
        self.assertEqual(
            watcher_rule(slack_text(lines)), "canary-refusal-known"
        )

    def test_the_same_refusal_on_an_opus_5_6_cell_pages(self):
        """The demotion names one cell. A refusal on an Opus 5.6 cell, for
        the same reason, is not known and must reach a person."""
        records = self._day()
        index = next(
            i for i, r in enumerate(records)
            if r["cell"] == "opus-5-6|structured_json|bedrock|adaptive"
        )
        records[index] = refusal("opus-5-6", "bedrock")
        rc, lines, _logs = run_analyzer(records, baselines_for(*self.ALL))
        self.assertEqual(rc, 2)
        self.assertEqual(
            lines[1],
            "  RED    refusal:opus-5-6|structured_json|bedrock|adaptive: "
            "1 of 10 calls returned stop_reason=refusal [category: cyber=1]",
        )
        self.assertEqual(watcher_rule(slack_text(lines)), "canary-bad")


if __name__ == "__main__":
    unittest.main()
