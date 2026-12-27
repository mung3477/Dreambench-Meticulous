#!/usr/bin/env python3
"""
2afc_human_study_app.py

Seeded, blind 2AFC (two-alternative forced choice) human-study Streamlit app for
comparing image-editing models on Amazon product references.

Features:
  1. Seeded stratified sampling of (sample, model-pair) trials:
     ``rng=random.Random(seed)`` shuffles the common sample keys, then model
     pairs are dealt round-robin (``itertools.combinations(sorted(models), 2)``)
     so per-model-pair coverage differs by at most 1.
  2. Idempotent pair list written once to
     ``<data-dir>/pairs_seed<seed>_n<num_pairs>.json`` and loaded by every
     reviewer afterwards, so everybody judges the identical pair list (and
     summaries aggregate with identical semantics).
  3. Per-pair display side fixed by ``random.Random(f"side:{seed}:{pair_id}")``,
     independent of ``num_pairs``, so a longer study keeps earlier sides.
  4. Reviewer gate (sanitized ``[A-Za-z0-9_-]+`` id) and per-reviewer storage:
     ``<data-dir>/<reviewer_id>/votes.json`` written atomically (tmp file +
     ``os.replace`` + fsync) immediately after every vote, and
     ``<data-dir>/<reviewer_id>/progress.json`` with prev/next navigation.
  5. Blind by default (model names hidden); ``2AFC_SHOW_MODEL_NAMES`` shows each
     candidate's model name as a small caption under its image.
  6. Vote buttons ``◀ A is better`` / ``Tie`` / ``Undecidable`` /
     ``B is better ▶`` with ArrowLeft / ArrowRight / T / U keyboard shortcuts;
     auto-advance to the next unvoted pair. ``Tie`` means "equally good" and
     counts as 0.5 in the ratings; ``Undecidable`` means "cannot judge" and is
     recorded but excluded from the ratings.
  7. Product reference image as the leftmost column (context, never a
     candidate), generation prompt in a collapsed expander, and an Amazon-style
     hover magnifier on every image (shared HTML from the filtering review
     app). The candidates row uses ``st.iframe(height="content")`` so Streamlit
     sizes it to the rendered content — no clipped image bottoms and no
     overlap with the vote buttons below.
  8. Candidate samples come from the VLM-rated intersection:
     ``rating/amzn/<rating_dir>/<results_filename>`` intersects across the
     selected models and is filtered to keys whose variation image exists on
     disk in EVERY selected model dir (``RATING_DIR_ALIASES`` maps samples dir
     names to their rating dir when the exact name is absent).

Usage:
    .venv-build-dataset/bin/python scripts/evaluation/human_study/run_2afc_study.py

    # or run the app directly (config then comes from 2AFC_* env vars)
    .venv-build-dataset/bin/streamlit run \
        scripts/evaluation/human_study/2afc_human_study_app.py
"""

import base64
import itertools
import json
import os
import random
import re
import time
import uuid
import streamlit as st

# The conda base env pins streamlit==0.83.0, which has neither st.session_state
# (added 0.84) nor st.rerun() (added 1.27). Fail fast with an actionable message
# instead of a confusing AttributeError deep in the app (same as the filtering
# app).
_MIN_STREAMLIT = (1, 27)


def _streamlit_version_tuple():
    """Parse st.__version__ into a comparable int tuple, ignoring any suffix."""
    parts = []
    for chunk in str(st.__version__).split("."):
        digits = ""
        for ch in chunk:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) or (0,)


if _streamlit_version_tuple() < _MIN_STREAMLIT:
    raise SystemExit(
        f"This app requires streamlit>={'.'.join(map(str, _MIN_STREAMLIT))} "
        f"(found {st.__version__}). The conda base env is pinned to an old "
        "Streamlit, so run this app with the project venv instead:\n\n"
        "  .venv-build-dataset/bin/streamlit run "
        "scripts/evaluation/human_study/2afc_human_study_app.py\n"
    )


def _silence_staticfiles_websocket_500():
    """Silence an upstream Streamlit bug that logs a scary ASGI traceback.

    Thin wrapper around ``filtering/_streamlit_ws_shim.install`` (fallback for a
    direct ``streamlit run``; the launcher installs it earlier and more
    reliably). Never let a cosmetic log-noise workaround break the app.
    """
    try:
        import sys

        sys.path.insert(
            0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "filtering")
        )
        from _streamlit_ws_shim import install

        install()
    except Exception:
        pass


_silence_staticfiles_websocket_500()

HERE = os.path.dirname(os.path.abspath(__file__))
# <repo>/scripts/evaluation/human_study -> <repo>/scripts/evaluation -> <repo>/scripts -> <repo>
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

SAMPLES_BASE = os.path.abspath(os.environ.get("2AFC_SAMPLES_BASE", os.path.join(REPO_ROOT, "samples", "amzn")))
RATING_BASE = os.path.abspath(os.environ.get("2AFC_RATING_BASE", os.path.join(REPO_ROOT, "rating", "amzn")))
DATA_DIR = os.path.abspath(os.environ.get("2AFC_DATA_DIR", os.path.join(HERE, "review_data")))
RESULTS_FILENAME = os.environ.get("2AFC_RESULTS_FILENAME", "ours-Qwen3-VL-8B-Instruct_bbox-crop_results.json")

_MODELS_ENV = [
    m.strip()
    for m in (os.environ.get("2AFC_MODELS") or "GPT-image-2,flux-kontext,qwen-image-edit").split(",")
    if m.strip()
]
MODELS = _MODELS_ENV

NUM_PAIRS_ENV = (os.environ.get("2AFC_NUM_PAIRS") or "").strip()
try:
    NUM_PAIRS = int(NUM_PAIRS_ENV) if NUM_PAIRS_ENV else 50
except ValueError:
    NUM_PAIRS = 50

_SEED_ENV = (os.environ.get("2AFC_SEED") or "").strip()
try:
    SEED = int(_SEED_ENV) if _SEED_ENV else 42
except ValueError:
    SEED = 42

SHOW_MODEL_NAMES = (os.environ.get("2AFC_SHOW_MODEL_NAMES") or "").strip() not in (
    "",
    "0",
    "false",
    "False",
    "no",
)

# Naming mismatch between samples dirs and rating dirs: the samples dir
# "GPT-image-2" stores its VLM ratings under "gpt-image-2-high". The value is
# only used when the exact model name has no rating dir of its own.
RATING_DIR_ALIASES = {"GPT-image-2": "gpt-image-2-high"}

REFERENCE_FILE = "reference.jpg"
PAIRS_FILENAME_PREFIX = "pairs_seed"
VOTES_FILENAME = "votes.json"
PROGRESS_FILENAME = "progress.json"

# Reviewer ids must be filesystem-safe single path segments.
REVIEWER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")

st.set_page_config(
    page_title="2AFC Human Study: Image Editing Models", layout="wide"
)
st.title("🅰️ 2AFC Human Study: Image Editing Models")


# ---------------------------------------------------------------------------
# Per-reviewer storage paths
# ---------------------------------------------------------------------------
def reviewer_dir(reviewer_id):
    """Directory holding one reviewer's state: <DATA_DIR>/<reviewer_id>."""
    return os.path.join(DATA_DIR, reviewer_id)


def reviewer_votes_json(reviewer_id):
    """Per-reviewer votes file: {pair_id: {sample_key, ..., choice, timestamp}}."""
    return os.path.join(reviewer_dir(reviewer_id), VOTES_FILENAME)


def reviewer_progress_json(reviewer_id):
    """Per-reviewer progress file (current index + visited pair ids)."""
    return os.path.join(reviewer_dir(reviewer_id), PROGRESS_FILENAME)


def _read_json_lenient(path):
    """Parsed JSON at ``path``, or ``None`` when absent/unreadable/invalid."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _atomic_write_json(path, payload):
    """Write ``payload`` as indented JSON via a uniquely named temp file + replace.

    ``os.replace`` is atomic only when each writer uses its own temp file: a fixed
    ``<path>.tmp`` would let two writers to the same target (the same reviewer in
    two browser tabs) publish each other's half-written buffer. The temp name is
    made unique per process *and* per call, so concurrent writers never share it.
    """
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        # A failed write must not leave a stray temp file behind.
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return directory


def load_votes(reviewer_id):
    """Loads ``{pair_id: {sample_key, model_a, model_b, model_left, model_right,
    choice, timestamp}}`` for the reviewer.

    A missing or unreadable file, or entries with an unknown choice, are dropped:
    a reviewer always sees a consistent, re-votable pair list.
    """
    data = _read_json_lenient(reviewer_votes_json(reviewer_id)) or {}
    if not isinstance(data, dict):
        return {}
    votes = {}
    for pair_id, entry in data.items():
        if not isinstance(pair_id, str) or not isinstance(entry, dict):
            continue
        choice = entry.get("choice")
        if choice not in ("left", "right", "tie", "undecidable"):
            continue
        votes[pair_id] = entry
    return votes


def save_votes(reviewer_id, votes):
    """Atomically saves the reviewer's votes, sorted by pair id."""
    payload = {
        pair_id: votes[pair_id]
        for pair_id in sorted(votes)
        if pair_id in votes
    }
    _atomic_write_json(reviewer_votes_json(reviewer_id), payload)
    return len(payload)


def load_progress(reviewer_id):
    """Loads ``{"current_index": int, "visited": [pair_id, ...]}``.

    A missing or malformed file means a fresh reviewer: index 0, nothing visited.
    """
    data = _read_json_lenient(reviewer_progress_json(reviewer_id)) or {}
    visited = data.get("visited")
    if not isinstance(visited, list):
        visited = []
    try:
        current_index = int(data.get("current_index", 0))
    except (TypeError, ValueError):
        current_index = 0
    return {"current_index": max(current_index, 0), "visited": [v for v in visited if isinstance(v, str)]}


def save_progress(reviewer_id, current_index, visited):
    """Atomically writes the reviewer's progress (unique, sorted visited keys)."""
    payload = {
        "current_index": int(current_index),
        "visited": sorted(set(visited)),
    }
    _atomic_write_json(reviewer_progress_json(reviewer_id), payload)
    return payload


@st.cache_data(show_spinner=False)
def cached_image_data_uri(path, mtime):
    """Read an image file and return a base64 data URI, cached per (path, mtime).

    The two candidate JPEGs are 1024x1024 and the app re-runs on every rerun
    (each vote, navigation, or sidebar interaction), so re-reading and
    base64-encoding them every time is wasted work. Keying on the file's mtime
    makes the cache correct when an image is replaced on disk.
    """
    ext = os.path.splitext(path)[1].lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def image_to_data_uri(path):
    """Cached base64 data URI for ``path`` (missing file -> ``None``)."""
    if not path or not os.path.exists(path):
        return None
    return cached_image_data_uri(path, os.path.getmtime(path))


# ---------------------------------------------------------------------------
# Pair construction (shared with run_2afc_study.py contract)
# ---------------------------------------------------------------------------
def parse_sample_key(key):
    """``raw_meta_<Category>_<ASIN>_variation_N`` -> (category, asin, variation).

    Category names and the ``raw_meta_`` prefix both contain underscores, so the
    split uses the literal ``variation_`` marker plus the last ``_``-separated
    ASIN token; returns ``None`` for an unparsable key.
    """
    if not isinstance(key, str) or not key.startswith("raw_meta_"):
        return None
    if "_variation_" not in key:
        return None
    head, variation_tail = key.rsplit("_variation_", 1)
    variation = f"variation_{variation_tail}"
    if variation_tail == "" or "_" not in head:
        return None
    # head is ``raw_meta_<Category>_<ASIN>``; the ASIN is the final token.
    category_tail, asin = head.rsplit("_", 1)
    category = category_tail[len("raw_meta_"):]
    if not category or not asin:
        return None
    return category, asin, variation


def rating_dir_for(model):
    """Rating dir for a samples-dir model name, with alias fallback."""
    direct = os.path.join(RATING_BASE, model)
    if os.path.isdir(direct) and os.path.exists(
        os.path.join(direct, RESULTS_FILENAME)
    ):
        return direct
    if model in RATING_DIR_ALIASES:
        aliased = os.path.join(RATING_BASE, RATING_DIR_ALIASES[model])
        if os.path.exists(os.path.join(aliased, RESULTS_FILENAME)):
            return aliased
    return None


def load_model_scores(models):
    """``{model: {sample_key: score}}`` from each model's rating JSON."""
    scores = {}
    for model in models:
        rating_dir = rating_dir_for(model)
        path = None if rating_dir is None else os.path.join(rating_dir, RESULTS_FILENAME)
        if path is None or not os.path.exists(path):
            raise SystemExit(
                f"No rating file for model `{model}` under `{RATING_BASE}` "
                f"(expected `{RESULTS_FILENAME}`; tried `{model}` and "
                f"`{RATING_DIR_ALIASES.get(model, model)}`)."
            )
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Failed to read `{path}`: {exc}")
        scores[model] = {
            key: float(value)
            for key, value in raw.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    return scores


def sample_paths(sample_key, model):
    """``(variation_path, reference_path, prompt_txt_path)`` for one (key, model)."""
    parsed = parse_sample_key(sample_key)
    if parsed is None:
        return None, None, None
    category, asin, variation = parsed
    folder = os.path.join(SAMPLES_BASE, model, f"raw_meta_{category}", asin)
    variation_path = os.path.join(folder, f"{variation}.jpg")
    reference_path = os.path.join(folder, REFERENCE_FILE)
    prompt_path = os.path.join(folder, f"{variation}.txt")
    return variation_path, reference_path, prompt_path


def common_sample_keys(models, scores=None):
    """Rated sample keys common to all models AND present on disk for all of them.

    Disk presence is required in every model's samples dir: a pair is only
    reviewable when both candidate images (and the reference) actually exist.
    """
    if scores is None:
        scores = load_model_scores(models)
    key_sets = [set(scores[model].keys()) for model in models]
    common = set.intersection(*key_sets) if key_sets else set()
    usable = []
    for key in sorted(common):
        if parse_sample_key(key) is None:
            continue
        if all(
            os.path.exists(sample_paths(key, model)[0]) for model in models
        ):
            usable.append(key)
    return usable, scores


def _pairs_filename(num_pairs, seed):
    return os.path.join(
        DATA_DIR, f"{PAIRS_FILENAME_PREFIX}{seed}_n{num_pairs}.json"
    )


def pair_id(sample_key, model_a, model_b):
    """``<sample_key>__<model_a>--<model_b>`` with model_a < model_b sorted."""
    return f"{sample_key}__{model_a}--{model_b}"


def build_pairs(models, num_pairs, seed, scores=None, common_keys=None):
    """Deterministically build the pair list for this study configuration.

    ``random.Random(seed)`` shuffles the sorted common sample keys, then the
    keys are dealt round-robin over
    ``sorted(itertools.combinations(sorted(models), 2))`` until ``num_pairs``
    (capped at the pool size = keys x C(n,2)), cycling back through the key list
    as needed. One model pair is assigned per slot, so per-model-pair coverage
    never differs by more than 1 (guaranteed near-equal stratification), and one
    sample key may appear once per model pair. Each pair keeps a display side
    decided by a per-pair RNG (``side:{seed}:{pair_id}``) so sides stay fixed
    when ``num_pairs`` grows.
    """
    if scores is None or common_keys is None:
        common_keys, scores = common_sample_keys(models, scores)
    # Spec algorithm: shuffle the sorted common sample keys with
    # ``random.Random(seed)``, then deal them round-robin over the sorted model
    # pairs, cycling back through the key list until ``num_pairs`` is reached
    # (capped at the pool size = keys x C(n,2)). Assignments advance one model
    # pair per selected pair, so per-model-pair coverage never differs by more
    # than 1; a sample key may appear once per model pair.
    rng = random.Random(seed)
    keys = sorted(common_keys)
    rng.shuffle(keys)

    model_pairs = sorted(itertools.combinations(sorted(models), 2))
    pairs = []
    limit = min(int(num_pairs), len(keys) * len(model_pairs))
    key_position = 0
    for slot in range(limit):
        if key_position >= len(keys):
            key_position = 0
        key = keys[key_position]
        model_a, model_b = model_pairs[slot % len(model_pairs)]
        key_position += 1
        this_id = pair_id(key, model_a, model_b)
        # Per-pair RNG: sides are fixed by the id string alone, so extending the
        # study (larger num_pairs) never re-sides an already judged pair.
        side_rng = random.Random(f"side:{seed}:{this_id}")
        model_left = model_a if side_rng.random() < 0.5 else model_b
        pairs.append(
            {
                "pair_id": this_id,
                "sample_key": key,
                "model_a": model_a,
                "model_b": model_b,
                "model_left": model_left,
                "model_right": model_b if model_left == model_a else model_a,
            }
        )
    return pairs


@st.cache_data(show_spinner=False)
def cached_build_pairs(models_key, num_pairs, seed, results_file, samples_base, rating_base):
    """Cached wrapper around :func:`build_pairs` keyed by the study config.

    ``build_pairs`` reloads three rating JSONs and stats every candidate variation
    image, so it is cached. ``resolve_pairs`` deliberately stays uncached: it must
    run on every load to decide whether the pair list file needs writing or
    repairing, and caching that decision would leave a deleted or stale file
    unrepaired (with the app silently running on the recomputed list).
    """
    return build_pairs(list(models_key), num_pairs, seed)


def resolve_pairs(models, num_pairs, seed):
    """Return ``(pairs, pairs_path)``, loading the pair list when it exists.

    The pair list is the authority ``summarize_votes.py`` reads, so the app must
    never run on a list that differs from what is on disk. A matching file is
    loaded as-is (idempotent: no rewrite). A missing, truncated, or
    header-mismatched file is rebuilt deterministically and then **rewritten**,
    so the reviewer-facing study and the summarized study cannot diverge.
    """
    path = _pairs_filename(num_pairs, seed)
    existing = _read_json_lenient(path)
    if isinstance(existing, dict) and isinstance(existing.get("pairs"), list):
        header = existing.get("header") or {}
        same_config = (
            header.get("seed") == seed
            and header.get("num_pairs") == num_pairs
            and list(header.get("models") or []) == list(models)
            and header.get("results_filename") == RESULTS_FILENAME
        )
        if same_config:
            pairs = [p for p in existing["pairs"] if isinstance(p, dict)]
            if len(pairs) == num_pairs:
                return pairs, path
            # A truncated pair list (study settings changed on disk) is rebuilt
            # and repaired below — never silently run on the recomputed list.
    pairs = cached_build_pairs(
        tuple(models), num_pairs, seed, RESULTS_FILENAME, SAMPLES_BASE, RATING_BASE
    )

    header = existing.get("header") if isinstance(existing, dict) else None
    fresh_header = {
        "seed": seed,
        "num_pairs": num_pairs,
        "models": list(models),
        "results_filename": RESULTS_FILENAME,
        # Keep the original start time of a repaired study when it is available,
        # so a rewrite does not look like a brand-new study.
        "created_at": (header or {}).get("created_at")
        or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    payload = {"header": fresh_header, "pairs": pairs}

    if pairs and not os.path.exists(path):
        # First run for this configuration: write once.
        try:
            _atomic_write_json(path, payload)
        except OSError:
            # Writes must never block a reviewer; every viewer recomputes the
            # same deterministic list anyway.
            pass
    elif pairs and existing != payload:
        # N1: the file on disk disagrees with the list the study runs on (a
        # truncated/stale/header-mismatched file). Repair it so the app and
        # summarize_votes.py read the same artifact.
        try:
            print(
                f"[2afc] repairing `{os.path.basename(path)}` (the file on disk "
                "did not match the resolved pair list)"
            )
            _atomic_write_json(path, payload)
        except OSError:
            print(
                f"[2afc] could not repair `{os.path.basename(path)}`; the study "
                "runs on the recomputed list and summarize_votes.py should be "
                "re-checked before reporting results."
            )
    return pairs, path


# ---------------------------------------------------------------------------
# Pair list (resolved before the reviewer gate so every viewer — even the start
# screen — defines and persists the identical study configuration)
# ---------------------------------------------------------------------------
pairs, pairs_path = resolve_pairs(MODELS, NUM_PAIRS, SEED)

if not pairs:
    # A bad config must fail loudly here, before the gate: the study cannot run
    # and no reviewer should be able to enter an ID against an empty study.
    st.error(
        "No reviewable 2AFC pairs could be built. Expected VLM rating files at "
        f"`{RATING_BASE}/<rating_dir>/{RESULTS_FILENAME}` and variation images at "
        f"`{SAMPLES_BASE}/<model>/raw_meta_<Category>/<ASIN>/variation_N.jpg` with "
        "rated samples common to every selected model. Set 2AFC_MODELS / "
        "2AFC_SAMPLES_BASE / 2AFC_RATING_BASE (via the launcher) and relaunch."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Reviewer gate
# ---------------------------------------------------------------------------
def _sanitize_reviewer_id(raw):
    """Stripped reviewer id, or ``None`` when it is empty or unsafe.

    Only ``[A-Za-z0-9_-]`` is accepted: the id becomes a single directory name,
    so a slash or dot would let a user escape the study data directory.
    """
    rid = (raw or "").strip()
    if not rid or not REVIEWER_ID_PATTERN.match(rid):
        return None
    return rid


def _render_start_screen():
    """Start screen shown until a reviewer id is entered."""
    st.markdown(
        """
        Please enter your name or reviewer ID to begin. Your votes are saved
        separately under that ID; nothing is shared with other reviewers.
        """,
    )
    st.markdown("#### Instructions")
    st.markdown(
        """
        1. You compare TWO candidate images (A and B) of the same product edit
           request. The product reference image is the leftmost column, and the
           generation prompt is in the "Generation prompt" expander above them.
        2. Use the circular **magnifier**: hover a candidate image to zoom in
           and take your time. Model names are hidden.
        3. Vote **`◀ A is better`**, **`Tie`**, **`Undecidable`**, or
           **`B is better ▶`** — which candidate better fulfils the edit
           request? **`Tie`** means both are equally good; **`Undecidable`**
           means you cannot make a judgement at all. Your choice is saved
           immediately and the study auto-advances to the next pair.
        4. Keyboard shortcuts: **←** votes A, **→** votes B, **T** votes Tie,
           **U** votes Undecidable.
           They are ignored while you type in an input.
        5. Use `◀ Prev` / `Next ▶` to revisit a pair. The sidebar shows how many
           of the pairs you have judged, and `⏭ Jump to first unjudged` skips
           straight to your next open pair.
        """,
    )


def _gate_passed():
    """True once the reviewer gate has been passed this session."""
    return "reviewer_id" in st.session_state


def _render_gate_form():
    """Render the start screen and the reviewer-id form; stop the run.

    Returns ``None`` when the page has been stopped. The caller re-checks
    ``_gate_passed()`` after a rerun.
    """
    _render_start_screen()
    with st.form("reviewer_gate", clear_on_submit=False):
        reviewer_input = st.text_input(
            "Name / reviewer ID:",
            help="Letters, digits, dash and underscore only (e.g. `woosung`).",
        )
        submitted = st.form_submit_button("Start reviewing")
    if submitted:
        cleaned = _sanitize_reviewer_id(reviewer_input)
        if cleaned is None:
            st.error(
                "Enter a non-empty ID using only letters, digits, `-` and `_`."
            )
            st.stop()
        st.session_state.reviewer_id = cleaned
        st.rerun()
    st.stop()


if not _gate_passed():
    _render_gate_form()

reviewer_id = st.session_state.reviewer_id

# A reviewer switch must reload state, not reuse another reviewer's.
if st.session_state.get("reviewer_id_loaded") != reviewer_id:
    st.session_state.reviewer_id_loaded = reviewer_id
    st.session_state.votes = load_votes(reviewer_id)
    st.session_state.progress = load_progress(reviewer_id)
    st.session_state.current_pair_index = st.session_state.progress["current_index"]
    # A fresh reviewer has no progress.json yet; write one immediately so resume
    # works even after the first glance.
    if not os.path.exists(reviewer_progress_json(reviewer_id)):
        save_progress(reviewer_id, st.session_state.current_pair_index, [])


# ---------------------------------------------------------------------------
# Candidate image rendering with the Amazon-style magnifier
# ---------------------------------------------------------------------------
_MAGNIFIER_SCRIPT = """
    <script>
    (function() {
        var zoom = 1.5;
        var magSize = 400;

        function syncBackground(mag, img) {
            if (mag.dataset.src !== img.src) {
                mag.dataset.src = img.src;
                mag.style.backgroundImage = 'url(' + img.src + ')';
                mag.style.backgroundRepeat = 'no-repeat';
            }
        }

        document.querySelectorAll('.mag-container').forEach(function(container) {
            var img = container.querySelector('.mag-img');
            var mag = container.querySelector('.mag-lens');
            if (!img || !mag) return;

            function init() { syncBackground(mag, img); }
            img.addEventListener('load', init);
            if (img.complete) init();

            container.addEventListener('mousemove', function(e) {
                syncBackground(mag, img);
                var rect = img.getBoundingClientRect();
                var x = e.clientX - rect.left;
                var y = e.clientY - rect.top;

                if (x < 0 || x > rect.width || y < 0 || y > rect.height) {
                    mag.style.display = 'none';
                    return;
                }

                mag.style.display = 'block';

                var crect = container.getBoundingClientRect();
                mag.style.left = (e.clientX - crect.left - magSize / 2) + 'px';
                mag.style.top = (e.clientY - crect.top - magSize / 2) + 'px';

                var natW = img.naturalWidth || img.width || 430;
                var natH = img.naturalHeight || img.height || 430;
                // Map displayed-size cursor coords onto the zoomed background.
                var bgW = natW * zoom;
                var bgH = natH * zoom;
                var scaleX = bgW / rect.width;
                var scaleY = bgH / rect.height;
                mag.style.backgroundPosition =
                    (-(x * scaleX - magSize / 2)) + 'px ' + (-(y * scaleY - magSize / 2)) + 'px';
                mag.style.backgroundSize = bgW + 'px ' + bgH + 'px';
            });

            container.addEventListener('mouseleave', function() {
                mag.style.display = 'none';
            });
        });
    })();
    </script>
    """


def candidate_caption(label, model, show_names):
    """Caption block for one candidate image.

    Blind mode shows only the A/B letter; with ``show_names`` the model name is
    added as a small muted line (the ``--show-model-names`` study flag). The
    reference column has no model, so it never shows one.
    """
    caption = label
    if show_names and model:
        caption += (
            f'<div style="font-size:0.75rem; color:#888; margin-top:2px;">'
            f"{model}</div>"
        )
    return caption


def _candidate_cell(entry, show_names):
    """One magnifier-enabled grid cell: image (or placeholder) + caption."""
    data_uri = image_to_data_uri(entry["path"])
    if data_uri:
        inner = (
            f'<img class="mag-img" src="{data_uri}" '
            'style="width:100%; height:auto; display:block; border-radius:4px; '
            'cursor:crosshair; background:#f5f5f5;" />'
        )
    else:
        inner = (
            '<div style="width:100%; height:260px; display:flex; align-items:center; '
            'justify-content:center; color:#aaa; background:#fafafa; '
            'border:1px dashed #ddd; border-radius:4px; font-size:0.8rem;">'
            "Missing</div>"
        )
    caption = candidate_caption(entry["caption"], entry.get("model"), show_names)
    return f"""
      <div class="mag-cell">
        <div class="mag-container" style="position:relative; width:100%;">
          {inner}
          <div class="mag-lens" style="
            position:absolute;
            width:400px;
            height:400px;
            border:2px solid #999;
            border-radius:50%;
            box-shadow:0 0 14px rgba(0,0,0,0.55);
            display:none;
            pointer-events:none;
            z-index:9999;
            overflow:hidden;"></div>
        </div>
        <div style="text-align:center; font-size:0.95rem; font-weight:600; color:#333; margin-top:4px;">{caption}</div>
      </div>"""


def _candidates_html(reference_entry, left_entry, right_entry, show_names):
    """Full candidates-row HTML: reference | A | B with the magnifier.

    The leftmost reference column mirrors the filtering review app: the product
    reference is shown beside the candidates for visual context — it is never a
    candidate and never shows a model name, even when blinding is off.
    """
    cells = [
        _candidate_cell(entry, show_names)
        for entry in (reference_entry, left_entry, right_entry)
    ]
    grid_html = (
        '<div style="display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); '
        'gap:12px; width:100%; max-width:1450px; margin:0 auto;">'
        + "".join(cells)
        + "</div>"
    )
    return grid_html + _MAGNIFIER_SCRIPT


def render_candidates(reference_entry, left_entry, right_entry, show_names):
    """Render reference + the two candidates side by side with the magnifier.

    One single iframe avoids Streamlit's multi-iframe reuse problem, and the
    lens background is re-synced from the live ``img.src`` on every mousemove
    (never a hardcoded data URI), so moving to a new pair can't leave a stale or
    white lens.

    ``st.iframe(..., height="content")`` gives the row Streamlit-native content
    sizing: the framework measures the rendered height (images decode
    asynchronously) and resizes the whole element through its own layout — no
    fixed-height clipping and no overlap with the vote buttons below. The
    deprecated ``st.components.v1.html`` with a hardcoded height did neither,
    which first clipped the image bottoms and then (with a hand-rolled resize)
    let the grown iframe overflow its 420px layout container onto the buttons.
    """
    st.iframe(
        _candidates_html(reference_entry, left_entry, right_entry, show_names),
        height="content",
    )


# ---------------------------------------------------------------------------
# Study state
# ---------------------------------------------------------------------------
# ``pairs`` / ``pairs_path`` are resolved above (before the reviewer gate) so the
# study is fully defined even before anybody enters an ID.

total = len(pairs)
votes = st.session_state.votes
pair_ids = [p["pair_id"] for p in pairs]


def is_voted(pair_id):
    """True once the pair has a recorded vote (any choice)."""
    return pair_id in votes


def first_unvoted_index():
    """Index of the first pair without a vote, or ``None`` when all are voted."""
    for idx, pid in enumerate(pair_ids):
        if not is_voted(pid):
            return idx
    return None


# Persist progress on every navigation: mark the pair being left as visited and
# record the index we are about to land on.
def _navigate(new_index, mark_visited=True):
    if mark_visited and 0 <= st.session_state.current_pair_index < total:
        st.session_state.progress["visited"].append(
            pair_ids[st.session_state.current_pair_index]
        )
    clamped = max(0, min(int(new_index), total - 1))
    st.session_state.progress["current_index"] = clamped
    st.session_state.current_pair_index = clamped
    save_progress(reviewer_id, clamped, st.session_state.progress["visited"])
    st.rerun()


# Clamp current index into range.
if st.session_state.current_pair_index >= total:
    st.session_state.current_pair_index = total - 1
if st.session_state.current_pair_index < 0:
    st.session_state.current_pair_index = 0
if st.session_state.current_pair_index not in range(total):
    st.session_state.current_pair_index = 0

current_idx = st.session_state.current_pair_index
current_pair = pairs[current_idx]

voted_count = sum(1 for pid in pair_ids if is_voted(pid))
jump_index = first_unvoted_index()
all_voted = jump_index is None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("Reviewer")
st.sidebar.write(f"• **Reviewing as:** `{reviewer_id}`")
st.sidebar.caption(f"Data: `{reviewer_dir(reviewer_id)}`")
if st.sidebar.button("⇄ Switch reviewer", key="switch_reviewer"):
    for key in (
        "reviewer_id",
        "reviewer_id_loaded",
        "votes",
        "progress",
        "current_pair_index",
    ):
        st.session_state.pop(key, None)
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("Study Progress")
st.sidebar.progress(voted_count / float(total) if total else 0.0)
st.sidebar.write(f"• **Judged:** `{voted_count}` / `{total}` "
                 f"(`{voted_count / float(total) * 100:.1f}%`)")
st.sidebar.write(f"• **Current:** `#{current_idx + 1}` / `{total}`")
st.sidebar.write(f"• **Blinding:** `{'off' if SHOW_MODEL_NAMES else 'on'}`")
st.sidebar.write(f"• **Pair list:** `{os.path.basename(pairs_path)}`")
if all_voted:
    st.sidebar.button("⏭ Jump to first unjudged", disabled=True, key="jump_unjudged")
else:
    if st.sidebar.button("⏭ Jump to first unjudged", key="jump_unjudged"):
        _navigate(jump_index)

st.sidebar.markdown("---")
st.sidebar.subheader("Study Summary")
# Per-model-pair coverage. While blinding is on the roster itself is not shown
# (a blind study must not reveal which models are in it), so label the groups by
# anonymous index; with --show-model-names the model names are the label.
_st_per_pair = {}
for p in pairs:
    _st_per_pair[f"{p['model_a']} vs {p['model_b']}"] = (
        _st_per_pair.get(f"{p['model_a']} vs {p['model_b']}", 0) + 1
    )
for i, label in enumerate(sorted(_st_per_pair), start=1):
    shown = label if SHOW_MODEL_NAMES else f"Pair group {i}"
    st.sidebar.write(f"• **{shown}:** `{_st_per_pair[label]}` pairs")
st.sidebar.success("🟢 Real-time Auto-Save active (per-reviewer votes.json)")

# ---------------------------------------------------------------------------
# Vote handling (buttons + keyboard shortcuts)
# ---------------------------------------------------------------------------
def _cast_vote(choice):
    """Record ``choice`` for the current pair and auto-advance.

    Saved immediately (atomic write) so a closed tab never loses a judgement;
    navigation then lands on the next unvoted pair.
    """
    pair = pairs[st.session_state.current_pair_index]
    entry = {
        "pair_id": pair["pair_id"],
        "sample_key": pair["sample_key"],
        "model_a": pair["model_a"],
        "model_b": pair["model_b"],
        "model_left": pair["model_left"],
        "model_right": pair["model_right"],
        "choice": choice,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    votes[pair["pair_id"]] = entry
    save_votes(reviewer_id, votes)
    next_index = first_unvoted_index()
    if next_index is None:
        # Nothing unvoted: stay put (completion screen is rendered below).
        st.session_state.progress["visited"].append(pair["pair_id"])
        st.session_state.progress["visited"] = sorted(
            set(st.session_state.progress["visited"])
        )
        save_progress(reviewer_id, st.session_state.current_pair_index, st.session_state.progress["visited"])
    else:
        _navigate(next_index, mark_visited=True)
    st.rerun()


VOTE_BUTTONS = {
    "left": "◀ A is better",
    "right": "B is better ▶",
    "tie": "Tie",
    "undecidable": "🤷 Undecidable",
}
# Keyboard mapping the JS listener implements (← / → / t / u): the labels above
# must stay in sync with the strings in the st.components.v1.html() block below.

# Keyboard shortcuts: ArrowLeft → A, ArrowRight → B, T → Tie. Runs in a
# component iframe but attaches the keydown listener to window.parent (the main
# Streamlit page) so keys work from anywhere in the app. Ignored when the user is
# typing inside an input (e.g. the reviewer gate on a reloaded session).
st.components.v1.html(
    """
    <script>
    (function() {
        var doc = window.parent.document;

        function clickButtonByText(texts) {
            var buttons = doc.querySelectorAll('button');
            for (var i = 0; i < buttons.length; i++) {
                var label = buttons[i].textContent.trim();
                for (var t = 0; t < texts.length; t++) {
                    if (label === texts[t]) { buttons[i].click(); return true; }
                }
            }
            return false;
        }

        function onKeydown(e) {
            var active = doc.activeElement;
            if (active && (active.tagName === 'INPUT' ||
                active.tagName === 'TEXTAREA' ||
                active.tagName === 'SELECT' ||
                active.isContentEditable)) {
                return;
            }

            if (e.key === 'ArrowLeft') {
                e.preventDefault();
                clickButtonByText(['◀ A is better']);
            } else if (e.key === 'ArrowRight') {
                e.preventDefault();
                clickButtonByText(['B is better ▶']);
            } else if (e.key === 't' || e.key === 'T') {
                e.preventDefault();
                clickButtonByText(['Tie']);
            } else if (e.key === 'u' || e.key === 'U') {
                e.preventDefault();
                clickButtonByText(['🤷 Undecidable']);
            }
        }

        if (!window.parent.__afcVoteListener) {
            window.parent.__afcVoteListener = onKeydown;
            window.parent.addEventListener('keydown', onKeydown);
        }
    })();
    </script>
    """,
    height=1,
)

if all_voted:
    # Completion screen: every pair has a vote.
    st.markdown("### 🎉 Study complete")
    st.success(
        f"You judged all `{total}` pairs. Thank you! Use `⇄ Switch reviewer` "
        "in the sidebar to start another reviewer, or run "
        "`summarize_votes.py` to aggregate."
    )
    st.write(f"• **Reviewer:** `{reviewer_id}`")
    st.write(f"• **Pairs judged:** `{total}` / `{total}`")
    prev_pair = pairs[total - 1]
    st.write(f"• **Last pair:** `{prev_pair['pair_id']}`")

# ---- Trial header -------------------------------------------------------
st.markdown(f"### Pair #{current_idx + 1} of {total}")

# ---- Prompt (collapsed by default; the reference is the leftmost image) ---
current_variation_path, current_reference_path, current_prompt_path = sample_paths(
    current_pair["sample_key"], current_pair["model_left"]
)
if current_reference_path == "" or not os.path.exists(current_reference_path):
    current_reference_path = ""
if current_prompt_path and os.path.exists(current_prompt_path):
    try:
        with open(current_prompt_path, "r", encoding="utf-8") as f:
            prompt_text = f.read().strip()
    except OSError:
        prompt_text = ""
else:
    prompt_text = ""

with st.expander("Generation prompt"):
    if prompt_text:
        st.write(prompt_text)
    else:
        st.caption("No prompt file for this sample.")
    st.caption(f"Sample key: `{current_pair['sample_key']}`")

# ---- Candidates (reference is the leftmost context column) ---------------
reference_entry = {
    "label": "Reference",
    "model": None,
    "caption": "Reference",
    "path": current_reference_path,
}
left_entry = {
    "label": "A",
    "model": current_pair["model_left"],
    "caption": "A",
    "path": sample_paths(current_pair["sample_key"], current_pair["model_left"])[0],
}
right_entry = {
    "label": "B",
    "model": current_pair["model_right"],
    "caption": "B",
    "path": sample_paths(current_pair["sample_key"], current_pair["model_right"])[0],
}
render_candidates(reference_entry, left_entry, right_entry, SHOW_MODEL_NAMES)

# ---- Vote buttons -------------------------------------------------------
existing_vote = votes.get(current_pair["pair_id"])
if existing_vote:
    st.caption(
        f"Your recorded vote: **{VOTE_BUTTONS[existing_vote['choice']]}** "
        f"(saved {existing_vote.get('timestamp', '')}). Voting again replaces it."
    )

vote_cols = st.columns([1.15, 0.85, 1.15, 1.15])
with vote_cols[0]:
    if st.button("◀ A is better", use_container_width=True, key="vote_left"):
        _cast_vote("left")
with vote_cols[1]:
    if st.button(
        "Tie", use_container_width=True, key="vote_tie", help="Neither is clearly better"
    ):
        _cast_vote("tie")
with vote_cols[2]:
    if st.button(
        "🤷 Undecidable",
        use_container_width=True,
        key="vote_undec",
        help="Cannot judge this pair at all (recorded, but excluded from the ratings)",
    ):
        _cast_vote("undecidable")
with vote_cols[3]:
    if st.button("B is better ▶", use_container_width=True, key="vote_right"):
        _cast_vote("right")

# ---- Prev / Next --------------------------------------------------------
nav_cols = st.columns([1, 2, 1])
with nav_cols[0]:
    if st.button(
        "◀ Prev",
        use_container_width=True,
        on_click=lambda: _navigate(current_idx - 1),
    ):
        pass
with nav_cols[1]:
    _already = "voted" if existing_vote else "not voted yet"
    st.markdown(
        f"<div style='text-align:center; color:#666;'>Pair "
        f"`{current_idx + 1}` / `{total}` — {_already} · keys ← / → / t / u</div>",
        unsafe_allow_html=True,
    )
with nav_cols[2]:
    if st.button(
        "Next ▶",
        use_container_width=True,
        on_click=lambda: _navigate(current_idx + 1),
    ):
        pass
