"""Reference configuration for the canary-only model tests (not a test).

harness.config lets a canary-only model be narrowed to some of the serving
planes (`planes`) and be given a Bedrock project variable
(`bedrock_project_env`). Both are deployment choices that can change with
one line of config. The tests of the machinery should not change with
them, so they run against ONE reference configuration of opus-5-6: probed
on all three planes, Bedrock project variable as named below.

The configuration as committed is pinned separately and on purpose, in the
few tests that use as_committed() or COMMITTED_PROJECT_ENVS. Those are the
assertions to update when a door is added or dropped.
"""
import contextlib
from unittest import mock

from harness.config import CANARY_ONLY_MODELS, canary_bedrock_project_envs

OPUS56 = "opus-5-6"
PROJECT_ENV = "CANARY_BEDROCK_PROJECT_OPUS_5_6"

# Captured at import, before any test patches the table.
COMMITTED_CFG = dict(CANARY_ONLY_MODELS[OPUS56])
COMMITTED_PROJECT_ENVS = canary_bedrock_project_envs()


def reference_config():
    """A patcher that puts opus-5-6 in the reference configuration. Start
    it in setUpModule and stop it in tearDownModule."""
    cfg = dict(COMMITTED_CFG)
    cfg.pop("planes", None)
    cfg["bedrock_project_env"] = PROJECT_ENV
    return mock.patch.dict(CANARY_ONLY_MODELS, {OPUS56: cfg})


@contextlib.contextmanager
def as_committed():
    """The opus-5-6 table entry exactly as committed."""
    with mock.patch.dict(CANARY_ONLY_MODELS, {OPUS56: dict(COMMITTED_CFG)}):
        yield
