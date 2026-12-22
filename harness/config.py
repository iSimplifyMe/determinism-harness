"""Frozen experimental configuration.

Everything here is a pre-registered quantity once PREREGISTRATION.md is
frozen — change nothing between the freeze commit and the confirmatory runs
without recording a deviation.

Profile IDs were verified live on 2026-07-27 against account 024033896674
(us-east-1): `aws bedrock list-foundation-models` reports
inferenceTypesSupported=["INFERENCE_PROFILE"] for all three target models —
there is no single-region ON_DEMAND path — and `list-inference-profiles`
reports both the `us.` and `global.` system-defined profiles ACTIVE for all
three. Q2 is therefore US-bounded vs global routing, not profile vs bare ID.
See evidence/inference-profiles.json.

Thinking arms: adaptive vs disabled exists only on the Claude 5 family.
Haiku 4.5 predates adaptive thinking (its thinking form is budget_tokens,
a different manipulation) and rejects the effort parameter, so it runs a
single arm with both fields omitted — its roles are dated-version anchor
(the only model where a silent point-version roll is detectable from the
ID) and positive-control host (the only grid model that still accepts
sampling parameters).

Effort is pinned at "medium" on the 5-family arms because thinking:disabled
is illegal above effort "high" on Opus 5 — a fixed low-enough effort is the
only way to keep thinking a clean two-level factor.
"""

REGION = "us-east-1"

REPEATS_FULL = 100   # confirmatory, per cell per window; pilot may revise (prereg)
REPEATS_PILOT = 20   # single-window pilot, per spec section 5
REPEATS_Q4 = 25      # study-2 Q4 sparse ladder, reduced-n (prereg v2)

PROFILES = ("us", "global")

MODELS = {
    "opus-5": {
        "profiles": {
            "us": "us.anthropic.claude-opus-5",
            "global": "global.anthropic.claude-opus-5",
        },
        "family": "claude-5",
        "thinking_arms": ("adaptive", "disabled"),
        "effort": "medium",
        "max_tokens": 16000,
        "supports_sampling": False,
        "dated_id": False,
    },
    "sonnet-5": {
        "profiles": {
            "us": "us.anthropic.claude-sonnet-5",
            "global": "global.anthropic.claude-sonnet-5",
        },
        "family": "claude-5",
        "thinking_arms": ("adaptive", "disabled"),
        "effort": "medium",
        "max_tokens": 16000,
        "supports_sampling": False,
        "dated_id": False,
    },
    "haiku-4-5": {
        "profiles": {
            "us": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
            "global": "global.anthropic.claude-haiku-4-5-20251001-v1:0",
        },
        "family": "claude-4x",
        "thinking_arms": ("none",),
        "effort": None,
        "max_tokens": 8192,
        "supports_sampling": True,
        "dated_id": True,
    },
}

# --- Study 2 (cross-plane attribution, PREREGISTRATION-v2 DRAFT) ---------
# Plane is the routing-analog factor; Bedrock is pinned to the `us.` profile
# (v2 section 4). The Messages planes (Claude Platform on AWS, first-party
# API) take bare model IDs with no provider prefix. Haiku keeps a dated ID on
# every plane so the version-drift anchor survives the plane factor — on the
# Messages planes that is the published dated full ID, not a constructed one.

PLANES = ("bedrock", "p_aws", "anthropic_api")

MESSAGES_MODEL_IDS = {
    "opus-5": "claude-opus-5",
    "sonnet-5": "claude-sonnet-5",
    "haiku-4-5": "claude-haiku-4-5-20251001",
}


def plane_model_id(plane, model_key):
    """Model ID to send for a (plane, model) pair. Bedrock: `us.` inference
    profile (study-2 pin). Messages planes: bare / dated-full ID."""
    if plane == "bedrock":
        return MODELS[model_key]["profiles"]["us"]
    if plane in ("p_aws", "anthropic_api"):
        return MESSAGES_MODEL_IDS[model_key]
    raise ValueError(f"unknown plane: {plane}")


# Study 2 Q3 (exploratory): streamed delivery on the divergence-prone tasks,
# adaptive thinking pinned; the non-streamed comparators are the main grid's
# own cells. Runs in a control window.
Q3_STREAMING = {
    "models": ("opus-5", "sonnet-5"),
    "tasks": ("structured_json", "open_generation"),
    "thinking": "adaptive",
    "repeats": REPEATS_FULL,
}

# Study 2 Q4 (exploratory): sparse input-length ladder on extraction,
# adaptive thinking pinned, reduced repeats, cost-bounded. Control window.
Q4_LENGTHS = {
    "models": ("opus-5", "sonnet-5"),
    "labels": ("1k", "10k", "50k"),
    "thinking": "adaptive",
    "repeats": REPEATS_Q4,
}

# Instrument-validity control: sampling parameters are removed on the Claude 5
# family, so the divergence-detection check runs on Haiku 4.5 at temperature
# 0.7 — a cross-model control, disclosed as such in the prereg.
POSITIVE_CONTROL = {
    "model": "haiku-4-5",
    "task": "open_generation",
    "profile": "us",
    "thinking": "none",
    "extra": {"temperature": 0.7},
    "repeats": 100,
}

# Follow-on: does effort level stabilize or destabilize the answer? Runs with
# adaptive thinking only, so all five levels are legal on Opus 5.
EFFORT_SWEEP = {
    "model": "opus-5",
    "tasks": ("classification", "open_generation"),
    "efforts": ("low", "medium", "high", "xhigh", "max"),
    "profile": "us",
    "thinking": "adaptive",
    "repeats": 100,
}

# Load windows, defined in UTC against US traffic patterns. Runs should be
# compressed (hours, not days) to shrink the undetectable-version-roll window
# on the undated 5-family IDs.
WINDOWS = {
    "low": "07:00-10:00 UTC (US night)",
    "mid": "00:00-03:00 UTC (US evening)",
    "peak": "15:00-19:00 UTC (US business morning/midday)",
    "pilot": "any single window, recorded in the manifest",
    "control": "any, recorded in the manifest",
    "local": "owner-approved window on the target box, recorded in the manifest",
    "canary": (
        "daily fixed-hour probe (scheduler is local-time; the actual UTC "
        "window rides in each manifest)"
    ),
}

# --- Reproducibility canary (design doc 2026-07-30, owner-approved) --------
# Daily probe battery re-running a fixed slice of the frozen task ladder
# against all three serving doors, compared against baselines computed from
# the committed study-2 confirmatory records. Deterministic-config cells
# only; no open generation (no golden exists); no sampling.
CANARY = {
    "models": ("opus-5", "sonnet-5", "haiku-4-5", "opus-5-6"),
    "n_sj": 10,
    "n_extraction": 3,
    "n_classification": 3,
}

# Daily probe size per task: (task key, CANARY key holding its n).
CANARY_TASK_COUNTS = (
    ("structured_json", "n_sj"),
    ("extraction", "n_extraction"),
    ("classification", "n_classification"),
)

# --- Canary-only models (added 2026-12-22) ---------------------------------
# Models the daily canary probes that belong to NO pre-registered study. They
# live outside MODELS and MESSAGES_MODEL_IDS on purpose: those two tables
# feed grid_cells(), grid_cells_study2() and every study schedule, whose
# shapes are frozen quantities (40 and 60 cells). Same pattern as
# GPT_OSS_120B / local_model_cfg() below. The canary reaches both kinds of
# model through canary_model_cfg() and canary_plane_model_id(); no study
# mode reads these tables.
#
# opus-5-6 (Claude Opus 5.6) joined the canary because the production
# default moved to it. Its request facts come from the vendor documentation
# read on 2026-12-22, not from a live call by this harness: thinking cannot
# be turned off (thinking {"type": "disabled"} is a 400), so the model has
# ONE arm, adaptive; sampling parameters are rejected; effort rides in
# output_config.effort and is pinned to "medium" like the other 5-family
# canary cells; max_tokens as opus-5. Bedrock serves it through
# bedrock-runtime InvokeModel behind the `us.` inference profile ONLY (the
# study-2 pin; no `global.` entry exists for it here, so the canary cannot
# send one); the Messages planes take the bare id.
#
# Optional settings, for canary-only models only:
# `planes`              the subset of PLANES the canary probes for the
#                       model, for a model one door does not serve. Absent
#                       means all of PLANES.
# `bedrock_project_env` the NAME of the environment variable that holds a
#                       Bedrock project id. A model with this setting is
#                       invoked on Bedrock inside that project: the Bedrock
#                       plane sends the id as a signed header on this
#                       model's InvokeModel calls and on no other model's
#                       (opus-5-6 reaches this harness through a project).
#                       The id itself is deployment state: it lives in the
#                       run's environment, never in this repository or in a
#                       record. Unset or empty means the call is not sent.
CANARY_ONLY_MODELS = {
    "opus-5-6": {
        "profiles": {"us": "us.anthropic.claude-opus-5-6"},
        "family": "claude-5",
        "thinking_arms": ("adaptive",),
        "effort": "medium",
        "max_tokens": 16000,
        "supports_sampling": False,
        "dated_id": False,
        "bedrock_project_env": "CANARY_BEDROCK_PROJECT_OPUS_5_6",
    },
}

CANARY_ONLY_MESSAGES_MODEL_IDS = {
    "opus-5-6": "claude-opus-5-6",
}


def canary_model_cfg(model_key):
    """Config for a canary model: a study model (MODELS) or a canary-only
    one. The single lookup the canary uses for both kinds of model."""
    if model_key in MODELS:
        return MODELS[model_key]
    if model_key in CANARY_ONLY_MODELS:
        return CANARY_ONLY_MODELS[model_key]
    raise KeyError(f"unknown canary model: {model_key}")


def canary_planes(model_key):
    """Planes the canary probes for a model, in PLANES order. A study model
    always gets all of PLANES; a canary-only model may narrow them with an
    optional `planes` entry."""
    if model_key in MODELS:
        return PLANES
    wanted = canary_model_cfg(model_key).get("planes")
    if wanted is None:
        return PLANES
    unknown = sorted(set(wanted) - set(PLANES))
    if unknown or not wanted:
        raise ValueError(
            f"canary planes for {model_key} must be a non-empty subset of "
            f"{PLANES} (got {tuple(wanted)})"
        )
    return tuple(plane for plane in PLANES if plane in wanted)


def canary_plane_model_id(plane, model_key):
    """Model ID the canary sends for a (plane, model) pair. Study models
    resolve through plane_model_id() unchanged; canary-only models through
    their own tables (Bedrock: `us.` profile; Messages planes: bare id)."""
    if model_key in MODELS:
        return plane_model_id(plane, model_key)
    cfg = canary_model_cfg(model_key)
    if plane == "bedrock":
        return cfg["profiles"]["us"]
    if plane in ("p_aws", "anthropic_api"):
        return CANARY_ONLY_MESSAGES_MODEL_IDS[model_key]
    raise ValueError(f"unknown plane: {plane}")


def canary_bedrock_project_env(model_key):
    """Name of the environment variable holding the Bedrock project id a
    canary model must be invoked with on Bedrock, or None. Study models
    never have one."""
    if model_key in MODELS:
        return None
    return canary_model_cfg(model_key).get("bedrock_project_env")


def canary_bedrock_project_envs():
    """{model key: environment variable name} for every canary model that
    is probed on Bedrock and needs a project header there. Names only."""
    needed = {}
    for key in CANARY["models"]:
        name = canary_bedrock_project_env(key)
        if name and "bedrock" in canary_planes(key):
            needed[key] = name
    return needed


def canary_thinking_arm(model_key):
    """The one thinking arm the canary probes per model: adaptive on the
    Claude 5 family, none (field omitted) elsewhere. An arm the model does
    not list is refused, so a model that cannot turn thinking off can never
    be scheduled with a disabled-thinking request."""
    cfg = canary_model_cfg(model_key)
    arm = "adaptive" if cfg["family"] == "claude-5" else "none"
    if arm not in cfg["thinking_arms"]:
        raise ValueError(
            f"canary arm {arm!r} is not a thinking arm of {model_key} "
            f'{cfg["thinking_arms"]}'
        )
    return arm


def canary_cells(model_key=None):
    """Yield (cell, daily_n) for the canary: per model, three tasks x the
    model's planes. `model_key` narrows to one canary model (baseline
    runs). Cell ids come from cell_key2, so study-model cells carry exact
    study-2 keys and baselines look up directly."""
    models = CANARY["models"] if model_key is None else (model_key,)
    for key in models:
        arm = canary_thinking_arm(key)
        for task_key, n_key in CANARY_TASK_COUNTS:
            for plane in canary_planes(key):
                cell = {
                    "model": key,
                    "task": task_key,
                    "plane": plane,
                    "thinking": arm,
                    "canary": True,
                }
                yield cell, CANARY[n_key]


def grid_cells():
    """Yield the factorial grid: model x task x profile x thinking arm."""
    from harness.tasks import TASKS

    for model_key, cfg in MODELS.items():
        for task_key in TASKS:
            for profile in PROFILES:
                for arm in cfg["thinking_arms"]:
                    yield {
                        "model": model_key,
                        "task": task_key,
                        "profile": profile,
                        "thinking": arm,
                    }


def cell_key(cell):
    return f'{cell["model"]}|{cell["task"]}|{cell["profile"]}|{cell["thinking"]}'


def grid_cells_study2():
    """Study-2 factorial: model x task x plane x thinking. Plane takes the
    slot profile held in study 1 (Bedrock pinned to `us.`, prereg v2 s2/s4)."""
    from harness.tasks import TASKS

    for model_key, cfg in MODELS.items():
        for task_key in TASKS:
            for plane in PLANES:
                for arm in cfg["thinking_arms"]:
                    yield {
                        "model": model_key,
                        "task": task_key,
                        "plane": plane,
                        "thinking": arm,
                    }


def cell_key2(cell):
    return f'{cell["model"]}|{cell["task"]}|{cell["plane"]}|{cell["thinking"]}'


# --- Study 3 (local open-model baseline, PREREGISTRATION-v3 DRAFT) --------
# Open weights on owned hardware — the control-ceiling rung. Model identity
# includes the quantization tag; the weights digest recorded per run is the
# drift control. Thinking arms are per-family (Qwen hybrid = bool think,
# gpt-oss = reasoning-effort level), listed LOW/OFF first: the core grid
# pins each model's first arm and Q3 adds the second on structured JSON, so
# the thinking factor lives in Q3 cells only (design doc section 4).
# Per-model think-field acceptance is pilot-verified on the pinned engine
# before freeze (qwen3-vl may prove non-hybrid and be struck from Q3).

LOCAL_BOXES = ("metal", "cuda")  # hardware arms; base URL supplied at run time

REPEATS_STUDY3_PILOT = 10

LOCAL_SEED = 42
LOCAL_KEEP_ALIVE = "10m"
LOCAL_NUM_PREDICT = 4096

LOCAL_SAMPLING = {
    "greedy": {
        "temperature": 0, "seed": LOCAL_SEED, "num_predict": LOCAL_NUM_PREDICT,
    },
    # UNSEEDED by design: a seeded local engine reproduces temp-0.7 sampling
    # byte-for-byte (cuda pilot #1, 2026-07-29), which defeats this arm's
    # purpose as the divergence-detection positive control. With no seed
    # field the engine draws one per call, so byte-identical requests must
    # produce varied output — the analog of study 1-2's temp-0.7 control.
    "temp07": {"temperature": 0.7, "num_predict": LOCAL_NUM_PREDICT},
}

LOCAL_MODELS = {
    "qwen3.5-122b": {
        "tag": "qwen3.5:122b-a10b",
        "arch": "moe",
        "thinking_arms": ("think_off", "think_on"),
        "boxes": ("metal",),
    },
    "qwen3.6-35b": {
        "tag": "qwen3.6:35b-a3b-q8_0",
        "arch": "moe",
        "thinking_arms": ("think_off", "think_on"),
        "boxes": ("metal",),
    },
    "qwen3-vl-32b": {
        "tag": "qwen3-vl:32b-instruct-q8_0",
        "arch": "dense",
        "thinking_arms": ("think_off", "think_on"),
        "boxes": ("metal",),
        # STRUCK from Q3 at freeze (prereg v3 s1/s6): the pinned engine
        # rejects think:true on this model (400, Metal pilot 10/10) while
        # accepting think:false — core-grid + Q2 roles unaffected.
        "q3_eligible": False,
    },
    "gpt-oss-20b": {
        "tag": "gpt-oss:20b",
        "arch": "moe",
        "thinking_arms": ("effort_low", "effort_high"),
        "boxes": ("metal", "cuda"),
    },
}

# Q2 (concurrency): the registered MoE-vs-dense contrast — the Qwen trio on
# the Metal box at concurrency 4; the single-flight comparators are the core
# grid's own cells.
Q2_LOCAL_CONCURRENCY = {
    "models": ("qwen3.5-122b", "qwen3.6-35b", "qwen3-vl-32b"),
    "level": 4,
    "box": "metal",
}


def local_pinned_arm(model_cfg):
    """Core-grid thinking arm: the model's LOW/OFF level (listed first)."""
    return model_cfg["thinking_arms"][0]


def local_on_arm(model_cfg):
    """Q3 thinking arm: the model's ON/HIGH level (listed second)."""
    return model_cfg["thinking_arms"][1]


def local_models_for_box(box):
    if box not in LOCAL_BOXES:
        raise ValueError(f"unknown box: {box}")
    return {key: cfg for key, cfg in LOCAL_MODELS.items() if box in cfg["boxes"]}


def grid_cells_study3(box):
    """Study-3 core factorial for one box: model x task x sampling, thinking
    pinned at the model's LOW/OFF arm. Single-flight (Q1's registered
    condition); hardware rides in the cell meta, not the cell key, so Q4
    compares identical cells across boxes."""
    from harness.tasks import TASKS

    for model_key, cfg in local_models_for_box(box).items():
        for task_key in TASKS:
            for sampling in sorted(LOCAL_SAMPLING):
                yield {
                    "model": model_key,
                    "task": task_key,
                    "sampling": sampling,
                    "thinking": local_pinned_arm(cfg),
                    "hardware": box,
                }


def cell_key3(cell):
    return f'{cell["model"]}|{cell["task"]}|{cell["sampling"]}|{cell["thinking"]}'


# gpt-oss:120b — REGISTERED as a single-dedicated-window arm (owner decision
# 2026-07-29; criterion met: active community use of the open-weights
# release). Deliberately NOT in LOCAL_MODELS: loading its 65 GB evicts the
# production residents, so its cells exist only in the study3-120b-window
# mode and never join the core-grid modes.
GPT_OSS_120B = {
    "key": "gpt-oss-120b",
    "tag": "gpt-oss:120b",
    "arch": "moe",
    "thinking_arms": ("effort_low", "effort_high"),
    "box": "metal",
}


def local_model_cfg(model_key):
    """Model config lookup covering the dedicated-window 120b arm, which
    deliberately lives outside LOCAL_MODELS (65 GB load evicts production
    residents; only explicitly-labeled modes may schedule it)."""
    if model_key in LOCAL_MODELS:
        return LOCAL_MODELS[model_key]
    if model_key == GPT_OSS_120B["key"]:
        return GPT_OSS_120B
    raise KeyError(f"unknown local model: {model_key}")


# --- Follow-up companions (FOLLOWUP-COMPANIONS.md, exploratory) ------------
# Both companions are post-freeze exploratory work with their plan committed
# before any data; neither touches the frozen prereg-v3 grid nor joins the
# confirmatory dataset. Cell ids are suffixed (|arm=..., |logprobs) so no
# companion cell can collide with a frozen cell key.

# The probe-verified working spelling on Ollama 0.30.5 (both boxes):
# top-level fields; the options spelling is accepted but inert.
MARGINS_LOGPROB_FIELDS = {"logprobs": True, "top_logprobs": 5}

# Companion E: timing-manipulated cache-state A/B. No flushers — the only
# manipulated variable is the gap before each call (companion-D evidence:
# back-to-back identical prompts reuse the full prompt KV ~16-18ms; calls
# separated by the anti-burst jitter fall to the checkpoint state ~34-41ms).
CACHE_TIMING = {
    "model": "gpt-oss-20b",
    "task": "open_generation",
    "sampling": "greedy",
    "boxes": ("metal", "cuda"),
    "n_per_arm": 50,
    "mini_block": 10,
    "gap_ms": 600,
}

# Companion A: reload-churn A/B on the section-6 tension cell. The measured
# bodies are byte-identical across arms; the churn manipulation is an
# out-of-band unload side-call confirmed via /api/ps before every churn call.
CHURN_AB = {
    "model": "gpt-oss-20b",
    "task": "open_generation",
    "sampling": "greedy",
    "boxes": ("metal", "cuda"),
    "n_per_arm": 100,
    "mini_block": 10,
}

# Companion C: cache-state A/B (plan section added 2026-07-30 evening).
# Residency constant, no unloads; the manipulation is prefill-cache state:
# cold measured calls each follow a flusher carrying a DIFFERENT frozen
# prompt (single-slot context cache ⇒ eviction), warm calls follow an
# identical measured call.
CACHE_AB = {
    "model": "gpt-oss-20b",
    "task": "open_generation",
    "flusher_task": "classification",
    "sampling": "greedy",
    "boxes": ("metal", "cuda"),
    "n_per_arm": 50,
    "mini_block": 10,
}

# Companion F: fresh-instance manipulated confirmation (plan added
# 2026-07-31, pre-data). E falsified timing; the manipulated variable is
# instance history. Unit = instance cycle: unload-reset -> burn-in (the
# measured body's fresh-load call, excluded) -> arm P ("pure") -> ONE
# different-prompt flusher -> arm C ("contaminated"). No warmups anywhere
# (a warmup's different prompt is the checkpoint trigger under test).
# Registered CUDA-only: cycles unload/reload freely on the non-production
# box.
CACHE_INSTANCE = {
    "model": "gpt-oss-20b",
    "task": "open_generation",
    "flusher_task": "classification",
    "sampling": "greedy",
    "boxes": ("cuda",),
    "n_cycles": 5,
    "n_per_arm_per_cycle": 10,
}

# Companion B: logprob-margin battery. Listed in run order — per-model
# blocks are emitted in this order, so the 120b eviction block is LAST on
# Metal. `thinking` defaults to the model's pinned LOW/OFF arm.
MARGINS_BATTERY = {
    "metal": (
        {"model": "gpt-oss-20b", "task": "structured_json", "n": 50},
        {"model": "qwen3-vl-32b", "task": "open_generation", "n": 20},
        {"model": "gpt-oss-120b", "task": "structured_json", "n": 50},
        {"model": "gpt-oss-120b", "task": "structured_json", "n": 50,
         "thinking": "effort_high"},
    ),
    "cuda": (
        {"model": "gpt-oss-20b", "task": "structured_json", "n": 50},
        {"model": "gpt-oss-20b", "task": "open_generation", "n": 20},
    ),
}


# --- Study 4 (PREREGISTRATION-v4): one OpenAI model, five doors ------------
# All quantities here are pre-registered once v4 freezes; the 2026-08-17
# discovery session that informed them is exploratory (v4 section 6).

# Per-door model identifiers for gpt-5.6-sol. The runtime doors accept only
# cross-region inference profiles (no in-region on-demand — verified in
# discovery); the Responses doors take the door-native alias. Whether mantle
# also accepts the bare 1P alias is a smoke question (byte-parity of the
# 1P/mantle bodies hinges on it) — smoke_study4 records the answer.
STUDY4_DOORS = {
    "openai_1p": {
        "kind": "responses",
        "base_url": "https://api.openai.com/v1",
        "model_id": "gpt-5.6-sol",
        "api_key_env": "OPENAI_API_KEY",
    },
    "mantle": {
        "kind": "responses",
        "base_url": "https://bedrock-mantle.us-east-1.api.aws/openai/v1",
        "model_id": "openai.gpt-5.6-sol",
        "api_key_env": "BEDROCK_API_KEY",
    },
    "runtime_us": {
        "kind": "converse",
        "model_id": "us.openai.gpt-5.6-sol",
    },
    "runtime_global": {  # Q4 routing sub-axis only
        "kind": "converse",
        "model_id": "global.openai.gpt-5.6-sol",
    },
    "codex_sub": {  # harness door: excluded from Q2 by registration
        "kind": "codex",
        "model_id": "gpt-5.6-sol",
    },
}

# Confirmatory grid doors (v4 section 2); runtime_global rides only in Q4.
STUDY4_GRID_DOORS = ("openai_1p", "mantle", "runtime_us", "codex_sub")

# Effort is PINNED on every confirmatory call (v4 sections 1-2): the
# adaptive default burns run-variable reasoning (discovery: 55-475 tokens
# across byte-identical requests) and appears only in exploratory Q5.
STUDY4_EFFORT_ARMS = ("none", "high")

STUDY4_MAX_OUTPUT_TOKENS = 16000
STUDY4_REPEATS_FULL = 100      # per cell per window (HTTP doors x2 windows)
STUDY4_REPEATS_EXPLORATORY = 25  # Q4 routing + Q5 default-burn arms
STUDY4_RETRY_MAX_ATTEMPTS = 3  # bounded backoff; exhausted = counted exclusion

# codex-sub runs ONE window's worth, batched under the subscription's
# rate windows (registered asymmetry, v4 section 2). Batch ceiling is
# verified by the dry batch (freeze checklist).
STUDY4_CODEX_BATCH_SIZE = 40
