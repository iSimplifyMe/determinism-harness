"""The study grids and schedules are frozen quantities: pin them.

Claude Opus 5.6 joined the daily canary on 2026-12-22 as a canary-only
model. This module proves that the change left every study schedule alone:
the fingerprints below were computed on the tree BEFORE the change
(origin/main 312ac0c) and this module imports nothing the change added, so
it passes on the old tree and on the new one, byte for byte.

A fingerprint covers the schedule itself (every cell#repeat, in order) and
the planned requests (every cell's request hash and model id).
"""
import unittest

from harness.config import (
    EFFORT_SWEEP,
    MESSAGES_MODEL_IDS,
    MODELS,
    POSITIVE_CONTROL,
    Q3_STREAMING,
    Q4_LENGTHS,
    grid_cells,
    grid_cells_study2,
)
from harness.request_builder import canonical_bytes, sha256_hex
from harness.runner import MODES, build_schedule, schedule_digest

CANARY_ONLY = "opus-5-6"


def fingerprint(items):
    requests = sorted(
        {f'{it["cell"]}\t{it["sha"]}\t{it["model_id"]}' for it in items}
    )
    return {
        "n_items": len(items),
        "n_cells": len({it["cell"] for it in items}),
        "schedule_sha256": schedule_digest(items),
        "requests_sha256": sha256_hex("\n".join(requests).encode("utf-8")),
    }


# Computed on origin/main 312ac0c (2026-12-22), before canary-only models.
PINNED = {
    "pilot": {
        "n_items": 800,
        "n_cells": 40,
        "schedule_sha256":
            "019c020cac7cde9ba521ca042fffbb8106fab055eb82061e05f21de057ade45e",
        "requests_sha256":
            "1572320e0246e6a53ec0ff01b27c127ed620360a74188e6ea00a35b60dd04007",
    },
    "full": {
        "n_items": 4000,
        "n_cells": 40,
        "schedule_sha256":
            "d1ddc27341bb68eaa16249a22fedac9b2613a22033d91ec52143da7d173ef9e8",
        "requests_sha256":
            "1572320e0246e6a53ec0ff01b27c127ed620360a74188e6ea00a35b60dd04007",
    },
    "positive-control": {
        "n_items": 100,
        "n_cells": 1,
        "schedule_sha256":
            "9dafedfa08ed1a46cd526fd7aa9a20a548b7e774b124ec096827e4d2dc59fb6f",
        "requests_sha256":
            "a8d716bda6d0e9166f0373b0943a02fe3506a4407969dcc2321b4eb4ce1ecad6",
    },
    "effort-sweep": {
        "n_items": 1000,
        "n_cells": 10,
        "schedule_sha256":
            "1992e82c44e5755c6ac9c25b7089f160e2c31b7e50818c187e6945c1f01b058e",
        "requests_sha256":
            "1cf354bf17c2637ebb2d8020b67febfa247d344f8f026d08dc3240f369d6912a",
    },
    "study2-pilot": {
        "n_items": 1200,
        "n_cells": 60,
        "schedule_sha256":
            "a66750ff1f5832ac2f8d3b34c1d0dee3c8169b53bfbd1eb040bc88f4470e9492",
        "requests_sha256":
            "ad24779cc25ef6c4545519894d9640557efd9e0709ca56f5ac99f73ca53d3482",
    },
    "study2-full": {
        "n_items": 6000,
        "n_cells": 60,
        "schedule_sha256":
            "ffd9edef018816883491c1b4bbce50e18f91f202942626eb75a460be540176c0",
        "requests_sha256":
            "ad24779cc25ef6c4545519894d9640557efd9e0709ca56f5ac99f73ca53d3482",
    },
    "study2-positive-control": {
        "n_items": 300,
        "n_cells": 3,
        "schedule_sha256":
            "d6e4436d5f71db3bb52afa6078ee20bd745cc270c5998b3cf75bd4576cc24f6a",
        "requests_sha256":
            "0a2cd2fe7400fe939dafbf8c18ed64aad63cad9177f53fc8203f65e82c11025c",
    },
    "study2-q3-streaming": {
        "n_items": 1200,
        "n_cells": 12,
        "schedule_sha256":
            "57432721709a2754f22b3ba27ea70bf11400e86c474cc945efef3c1d43963447",
        "requests_sha256":
            "74710b2665e51b8f042f6985d57846615fc7f3d9425be9d1fb387bfe449f0512",
    },
    "study2-q4-lengths": {
        "n_items": 450,
        "n_cells": 18,
        "schedule_sha256":
            "0f505fdfe13acf71a00f5f9329b9b5e05f164ea348d170ff830ea6476e35a0c6",
        "requests_sha256":
            "4b662c6dad54c749a3f22777c6377f1bd948ba1684c7eabe7cd8e191386d7be7",
    },
}

# The canary's study-model slice (3 models x 3 tasks x 3 planes, unshuffled):
# the whole canary schedule before the change, a strict subset of it after.
PINNED_CANARY_STUDY_SLICE = {
    "n_items": 144,
    "n_cells": 27,
    "schedule_sha256":
        "2197979b7b21bb8dafc551ea1f8a7f6d120564218933063b8d90517b9d047a10",
    "requests_sha256":
        "ef3514822f324d36657c9f477fdce2811e44ec21db79156a608e402bcd05d73e",
}


def _schedules_of(mode):
    """Every schedule a mode can build: one for the API modes, one per
    hardware box for the study-3 modes (a box a mode does not run on is
    skipped)."""
    try:
        return [build_schedule(mode)]
    except ValueError:
        built = []
        for box in ("metal", "cuda"):
            try:
                built.append(build_schedule(mode, box=box))
            except ValueError:
                continue
        return built


def _mentions(item, needle):
    payload = item.get("payload", item.get("body"))
    if not isinstance(payload, bytes):
        payload = canonical_bytes(payload)
    haystack = [
        item["cell"],
        str(item["model_id"]),
        payload.decode("ascii"),
        *(str(value) for value in item["meta"].values()),
    ]
    return any(needle in text for text in haystack)


class TestStudySchedulesFrozen(unittest.TestCase):
    def test_study_schedules_match_the_pre_change_fingerprints(self):
        for mode, expected in PINNED.items():
            self.assertEqual(fingerprint(build_schedule(mode)), expected, mode)

    def test_canary_study_model_slice_matches_the_pre_change_canary(self):
        items = [
            it for it in build_schedule("canary")
            if it["meta"]["model"] in MODELS
        ]
        self.assertEqual(fingerprint(items), PINNED_CANARY_STUDY_SLICE)

    def test_grid_sizes(self):
        self.assertEqual(len(list(grid_cells())), 40)
        self.assertEqual(len(list(grid_cells_study2())), 60)


class TestCanaryOnlyModelStaysOutOfTheStudies(unittest.TestCase):
    def test_opus_5_6_appears_in_no_study_schedule(self):
        checked = 0
        for mode in MODES:
            if mode == "canary":
                continue
            schedules = _schedules_of(mode)
            self.assertTrue(schedules, f"{mode}: no schedule could be built")
            for items in schedules:
                self.assertTrue(items, mode)
                seen = set()
                for item in items:
                    key = (item["cell"], item["sha"])
                    if key in seen:  # one representative request per cell
                        continue
                    seen.add(key)
                    self.assertFalse(
                        _mentions(item, CANARY_ONLY),
                        f"{mode}: {item['cell']} mentions {CANARY_ONLY}",
                    )
                    checked += 1
        self.assertGreater(checked, 250)

    def test_study_tables_do_not_list_it(self):
        self.assertNotIn(CANARY_ONLY, MODELS)
        self.assertNotIn(CANARY_ONLY, MESSAGES_MODEL_IDS)
        self.assertEqual(set(MODELS), {"opus-5", "sonnet-5", "haiku-4-5"})
        for cell in list(grid_cells()) + list(grid_cells_study2()):
            self.assertNotEqual(cell["model"], CANARY_ONLY)
        self.assertNotEqual(POSITIVE_CONTROL["model"], CANARY_ONLY)
        self.assertNotEqual(EFFORT_SWEEP["model"], CANARY_ONLY)
        self.assertNotIn(CANARY_ONLY, Q3_STREAMING["models"])
        self.assertNotIn(CANARY_ONLY, Q4_LENGTHS["models"])


if __name__ == "__main__":
    unittest.main()
