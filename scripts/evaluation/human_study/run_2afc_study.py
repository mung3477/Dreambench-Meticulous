#!/usr/bin/env python3
"""run_2afc_study.py

Launcher for the seeded blind 2AFC (two-alternative forced choice) human-study
Streamlit app (``2afc_human_study_app.py``).

Usage:
    # One local command (defaults: 3 models, 50 pairs, seed 42, port 8502).
    .venv-build-dataset/bin/python scripts/evaluation/human_study/run_2afc_study.py

    # Share it over a cloudflared quick tunnel (prints PUBLIC REVIEW URL).
    .venv-build-dataset/bin/python scripts/evaluation/human_study/run_2afc_study.py \
        --num-pairs 100 --tunnel

    # Unblinded pilot / debugging (model names shown under each image).
    .venv-build-dataset/bin/python scripts/evaluation/human_study/run_2afc_study.py --show-model-names

Design notes (mirrors scripts/evaluation/filtering/run_review_app.py):

- ws shim · installed from the filtering dir via sys.path *before* streamlit
  starts, so stray WebSocket probes to static paths return 404 instead of logging
  an ASGI traceback (see ``filtering/_streamlit_ws_shim.py``).
- configuration · the launcher owns the CLI; the app reads the resolved config
  from 2AFC_* environment variables, so ``streamlit run`` directly also works.
- tunnel · ``--tunnel`` starts a cloudflared quick tunnel whose
  ``https://<random>.trycloudflare.com`` URL appears on stdout and is killed
  together with the launcher.

All state lands in ``--data-dir`` (default:
scripts/evaluation/human_study/review_data): per-reviewer ``<id>/votes.json``
and ``<id>/progress.json`` plus the idempotent pair list
``pairs_seed<seed>_n<num-pairs>.json`` shared read-only by every reviewer.
"""

import argparse
import atexit
import os
import re
import subprocess
import sys
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
# scripts/evaluation/human_study -> scripts/evaluation/filtering holds the shared
# ws shim (read-only reference; imported, never modified).
_FILTERING_DIR = os.path.abspath(os.path.join(_HERE, "..", "filtering"))

sys.path.insert(0, _FILTERING_DIR)

from _streamlit_ws_shim import install  # noqa: E402

install()

from streamlit.web import cli as _stcli  # noqa: E402

APP = os.path.join(_HERE, "2afc_human_study_app.py")

DEFAULT_MODELS = ["GPT-image-2", "flux-kontext", "qwen-image-edit"]
DEFAULT_PORT = 8502
DEFAULT_NUM_PAIRS = 50
DEFAULT_SEED = 42
DEFAULT_RESULTS_FILENAME = "ours-Qwen3-VL-8B-Instruct_bbox-crop_results.json"
DEFAULT_DATA_DIR = os.path.join(_HERE, "review_data")
DEFAULT_SAMPLES_BASE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(_HERE))), "samples", "amzn"
)
DEFAULT_RATING_BASE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(_HERE))), "rating", "amzn"
)


def _parse_launcher_args(argv):
    """Parse the launcher CLI into a namespace plus forwarded streamlit args.

    Returns ``(args, forwarded)``. Unknown flags are forwarded to
    ``streamlit run`` verbatim (e.g. ``--server.port 8503``).
    """
    parser = argparse.ArgumentParser(
        prog="run_2afc_study.py",
        description=(
            "Launch the seeded blind 2AFC human-study app for image-editing model "
            "comparison. Exports the resolved config as 2AFC_* env vars for the "
            "app, then runs `streamlit run 2afc_human_study_app.py` headless on "
            "127.0.0.1:<port>."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help=(
            "Samples-directory model names (default: "
            f"{' '.join(DEFAULT_MODELS)}). Pairs are built over every "
            "combination of these models."
        ),
    )
    parser.add_argument(
        "--num-pairs",
        type=int,
        default=DEFAULT_NUM_PAIRS,
        help=f"Number of 2AFC pairs to review (default: {DEFAULT_NUM_PAIRS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            f"Seed for pair sampling and left/right display sides "
            f"(default: {DEFAULT_SEED}). Capped at the candidate-pool size."
        ),
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port for the headless streamlit server (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--tunnel",
        action="store_true",
        help="Start a cloudflared quick tunnel and print the public URL.",
    )
    parser.add_argument(
        "--show-model-names",
        action="store_true",
        help="Disable blinding: show each candidate's model name (default: off).",
    )
    parser.add_argument(
        "--samples-base",
        default=DEFAULT_SAMPLES_BASE,
        help=f"Samples root (default: {DEFAULT_SAMPLES_BASE}).",
    )
    parser.add_argument(
        "--rating-base",
        default=DEFAULT_RATING_BASE,
        help=f"VLM rating root (default: {DEFAULT_RATING_BASE}).",
    )
    parser.add_argument(
        "--results-filename",
        default=DEFAULT_RESULTS_FILENAME,
        help=f"Rating JSON filename under each rating dir (default: {DEFAULT_RESULTS_FILENAME}).",
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help=(
            f"Per-reviewer votes, progress and the shared pair list "
            f"(default: {DEFAULT_DATA_DIR})."
        ),
    )

    # argparse stops at the first unknown flag; everything after it is forwarded
    # to `streamlit run` unchanged (same contract as run_review_app.py).
    args, forwarded = parser.parse_known_args(argv)

    if args.num_pairs < 1:
        parser.error("--num-pairs must be >= 1")
    if len(args.models) < 2:
        parser.error("--models needs at least two model names")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not repeat a model name")
    return args, list(forwarded)


def _study_banner(args, tunnel):
    """Print where the app serves and where the data lands."""
    print("=" * 72)
    print("2AFC HUMAN STUDY (seeded, blind by default)")
    print(f"  models         : {', '.join(args.models)}")
    print(f"  num pairs      : {args.num_pairs} (seed {args.seed})")
    print(f"  blinding       : {'OFF (--show-model-names)' if args.show_model_names else 'on (model names hidden)'}")
    print(f"  URL            : http://127.0.0.1:{args.port}")
    print(f"  data dir       : {args.data_dir}")
    print("  pair list      : <data-dir>/pairs_seed"
          f"{args.seed}_n{args.num_pairs}.json (written once, read-only afterwards)")
    print("  reviewer state : <data-dir>/<reviewer_id>/{votes.json,progress.json}")
    print("")
    if tunnel:
        print("  A cloudflared quick tunnel is being started by this launcher; the")
        print("  public https://<random>.trycloudflare.com URL appears below once")
        print("  cloudflared registers it. The tunnel dies with this process.")
    else:
        print("  Share it with reviewers by starting a quick tunnel yourself:")
        print(f"    cloudflared tunnel --url http://127.0.0.1:{args.port}")
    print("")
    print("  The quick-tunnel URL rotates on every restart; use a named tunnel")
    print("  with your own hostname for a stable domain.")
    print("=" * 72)


_TUNNEL_URL_RE = re.compile(r"https://[A-Za-z0-9-]+\.trycloudflare\.com")


def _start_tunnel(port):
    """Start a cloudflared quick tunnel and print its public URL.

    Returns the ``Popen`` handle (caller must keep it alive and terminate it on
    exit), or ``None`` when cloudflared is unavailable. The URL is extracted from
    cloudflared's output in a daemon thread that keeps streaming logs so tunnel
    problems stay visible.
    """
    local_url = f"http://127.0.0.1:{port}"
    try:
        proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--url", local_url],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except (FileNotFoundError, OSError) as exc:
        print(f"[tunnel] cloudflared is not available ({exc}).")
        print("[tunnel] Install it or run the tunnel yourself:")
        print(f"[tunnel]   cloudflared tunnel --url {local_url}")
        return None

    def _pump():
        announced = False
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            print(f"[cloudflared] {line}", flush=True)
            if not announced:
                match = _TUNNEL_URL_RE.search(line)
                if match:
                    announced = True
                    print("")
                    print("=" * 72)
                    print(f"PUBLIC REVIEW URL: {match.group(0)}")
                    print("  Share this URL with your reviewers.")
                    print("  It rotates every time the tunnel (or this launcher) restarts.")
                    print("=" * 72)
        if not announced and proc.poll() is not None:
            print(
                f"[tunnel] cloudflared exited with code {proc.returncode} "
                "before announcing a URL."
            )

    threading.Thread(target=_pump, daemon=True).start()

    def _cleanup():
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    atexit.register(_cleanup)
    return proc


if __name__ == "__main__":
    args, forwarded = _parse_launcher_args(sys.argv[1:])

    # The app reads everything from env vars so it also works when run directly
    # with `streamlit run 2afc_human_study_app.py`.
    os.environ["2AFC_MODELS"] = ",".join(args.models)
    os.environ["2AFC_NUM_PAIRS"] = str(args.num_pairs)
    os.environ["2AFC_SEED"] = str(args.seed)
    os.environ["2AFC_SHOW_MODEL_NAMES"] = "1" if args.show_model_names else ""
    os.environ["2AFC_SAMPLES_BASE"] = os.path.abspath(args.samples_base)
    os.environ["2AFC_RATING_BASE"] = os.path.abspath(args.rating_base)
    os.environ["2AFC_RESULTS_FILENAME"] = args.results_filename
    os.environ["2AFC_DATA_DIR"] = os.path.abspath(args.data_dir)
    os.environ.setdefault("STREAMLIT_SERVER_HEADLESS", "true")
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    tunnel_child = None
    _study_banner(args, args.tunnel)
    if args.tunnel:
        tunnel_child = _start_tunnel(args.port)

    sys.argv = [
        "streamlit",
        "run",
        APP,
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(args.port),
        "--server.headless",
        "true",
        *forwarded,
    ]
    try:
        sys.exit(_stcli.main())
    finally:
        # Streamlit keeps the foreground until Ctrl+C / exit; make sure the
        # tunnel child never outlives the launcher.
        if tunnel_child is not None and tunnel_child.poll() is None:
            tunnel_child.terminate()
