#!/usr/bin/env python3
"""
Potato-chips (B01N4OXQ3R, variation_1, metadata.json prompt) report: BoN-8 and ZO-9 under several verifiers.

  bon   : re-uses the existing shared BoN pools (8 outputs x 8 candidates, seeds 12+8k..19+8k) in
          samples/daewon/B01N4OXQ3R_v1_oldprompt/bon8x3_{ours,dino}_search, adds whole-image DINO and
          ImageReward for every candidate, then picks plain (candidate 0) / best by each metric.
  zo    : collects the zero_order runs in <out>/runs/zo9_<metric> (3 random + 3 + 3 neighbors), and
          cross-scores every selected image (and plain) with all metrics.
          Crop metrics (ours, dino) come from a .venv-vllm worker; global ones from .venv-imagereward.

Run with .venv-imagereward/bin/python (ImageReward + DINOv2). `ours`/`dino` cross-scores for zo are
obtained by spawning daewon/scorer_worker.py in .venv-vllm (needs GPU memory for Qwen3-VL-32B).

Outputs (<out> = samples/daewon/chips_B01N4OXQ3R):
  <out>/<mode>/<selector>/o{k}_seed{s}.jpg, <out>/<mode>/scores.json, <out>/<mode>_comparison.jpg
"""
import os
import sys
import json
import glob
import shutil
import argparse
import subprocess

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT, ASIN, VAR = "raw_meta_Grocery_and_Gourmet_Food", "B01N4OXQ3R", "variation_1"
REF = os.path.join(REPO, "assets/data/amzn", CAT, ASIN, "reference.jpg")
GT = os.path.join(REPO, "assets/data/amzn", CAT, ASIN, "variation_1.jpg")
OLD = os.path.join(REPO, "samples/daewon/B01N4OXQ3R_v1_oldprompt")
METRICS = ["ours", "dino", "dino_global", "imagereward"]
SHORT = {"ours": "ours", "dino": "dino-crop", "dino_global": "dino-glob", "imagereward": "ImgRwd"}


def global_scores(paths, prompt):
    """dino_global + imagereward for `paths` (in this venv)."""
    from scorer_worker import GlobalDINO, ImageRewardScorer
    if not hasattr(global_scores, "m"):
        global_scores.m = (GlobalDINO(), ImageRewardScorer())
    dg, ir = global_scores.m
    out = {"dino_global": [], "imagereward": []}
    for s in range(0, len(paths), 16):
        chunk = paths[s:s + 16]
        out["dino_global"] += dg.score(REF, chunk)
        out["imagereward"] += ir.score(prompt, chunk)
    return out


def crop_scores(paths, metrics=("ours", "dino")):
    """ours + dino-crop via the scorer worker in .venv-vllm (same settings as the search)."""
    cmd = [os.path.join(REPO, ".venv-vllm/bin/python"), os.path.join(REPO, "daewon/scorer_worker.py"),
           "--metric", ",".join(metrics), "--rubrics_dir", os.path.join(REPO, "assets/rubrics/amzn")]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CROP_GPUS", "1"))
    for k in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    req = {"ref": REF, "category": CAT, "asin": ASIN, "candidates": [os.path.abspath(p) for p in paths]}
    p = subprocess.run(cmd, input=json.dumps(req) + "\n", capture_output=True, text=True, env=env, cwd=REPO)
    lines = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
    res = lines[-1]
    if "error" in res or "scores_by_metric" not in res:
        raise RuntimeError(p.stderr[-3000:])
    return res["scores_by_metric"]


def figure(rows, title, out, K):
    """rows: list of (label, [(path, seed, {metric: score}), ...K])"""
    T, LW, CAP, HDR = 300, 185, 74, 56
    f = ImageFont.load_default(size=15)
    fb = ImageFont.load_default(size=24)
    can = Image.new("RGB", (LW + (2 + K) * T, HDR + len(rows) * (T + CAP)), "white")
    d = ImageDraw.Draw(can)
    d.text((10, 14), title, font=fb, fill="black")

    def tile(path):
        im = Image.open(path).convert("RGB")
        im.thumbnail((T, T))
        bg = Image.new("RGB", (T, T), "white")
        bg.paste(im, ((T - im.width) // 2, (T - im.height) // 2))
        return bg

    for r, (label, items) in enumerate(rows):
        y = HDR + r * (T + CAP)
        d.multiline_text((8, y + 20), label, font=fb, fill="black")
        means = [f"{SHORT[m]} {sum(it[2][m] for it in items) / len(items):.3f}" for m in METRICS]
        d.multiline_text((8, y + 100), "mean\n" + "\n".join(means), font=f, fill=(180, 0, 0))
        cells = [(REF, "Ref"), (GT, "GT")] + [
            (p, f"o{k} s{s}\n" + " / ".join(f"{sc[m]:.3f}" for m in METRICS)) for k, (p, s, sc) in enumerate(items)]
        for ci, (path, cap) in enumerate(cells):
            x = LW + ci * T
            can.paste(tile(path), (x, y))
            d.multiline_text((x + 6, y + T + 6), cap, font=f, fill="black")
    d.text((10, can.height - 22), "caption: " + " / ".join(SHORT[m] for m in METRICS), font=f, fill=(90, 90, 90))
    can.save(out, quality=90)
    print(out)


def save_selection(out_dir, selections):
    for sel, items in selections.items():
        sd = os.path.join(out_dir, sel)
        shutil.rmtree(sd, ignore_errors=True)
        os.makedirs(sd)
        for k, (p, s, _) in enumerate(items):
            shutil.copy(p, os.path.join(sd, f"o{k}_seed{s}.jpg"))


def run_bon(out):
    """Pools come from the ours-search tree (o0..oN). dino-crop is read from the old dino-search logs when present,
    otherwise computed with the crop scorer (for outputs added later)."""
    pools, missing = [], []
    logs = glob.glob(os.path.join(OLD, "bon8x3_ours_search", CAT, ASIN, f"{VAR}_o*", "search_log.json"))
    K = len(logs)
    for k in range(K):
        L = json.load(open(os.path.join(OLD, "bon8x3_ours_search", CAT, ASIN, f"{VAR}_o{k}", "search_log.json")))
        dlog = os.path.join(OLD, "bon8x3_dino_search", CAT, ASIN, f"{VAR}_o{k}", "search_log.json")
        dino = {c["seed"]: c["score"] for c in json.load(open(dlog))["candidates"]} if os.path.exists(dlog) else {}
        d = os.path.join(OLD, "bon8x3_ours_search", CAT, ASIN, f"{VAR}_o{k}")
        pool = []
        for c in L["candidates"]:
            e = {"seed": c["seed"], "path": os.path.join(d, c["file"]), "scores": {"ours": c["score"]}}
            if c["seed"] in dino:
                e["scores"]["dino"] = dino[c["seed"]]
            else:
                missing.append(e)
            pool.append(e)
        pools.append(pool)
        prompt = L["prompt"]
    if missing:
        dc = crop_scores([e["path"] for e in missing], metrics=("dino",))["dino"]
        for e, v in zip(missing, dc):
            e["scores"]["dino"] = v
    flat = [c for pool in pools for c in pool]
    g = global_scores([c["path"] for c in flat], prompt)
    for i, c in enumerate(flat):
        c["scores"].update({m: g[m][i] for m in g})

    sels = {"plain": [pool[0] for pool in pools]}
    for m in METRICS:
        sels[m] = [max(pool, key=lambda c: c["scores"][m]) for pool in pools]
    sels = {s: [(c["path"], c["seed"], c["scores"]) for c in v] for s, v in sels.items()}
    od = os.path.join(out, "bon8")
    os.makedirs(od, exist_ok=True)
    save_selection(od, sels)
    json.dump({"prompt": prompt, "pools": [[{k: v for k, v in c.items() if k != "path"} for c in p] for p in pools],
               "selected_seeds": {s: [it[1] for it in v] for s, v in sels.items()}},
              open(os.path.join(od, "scores.json"), "w"), indent=1)
    rows = [("plain", sels["plain"])] + [(f"BoN-8\n{SHORT[m]}", sels[m]) for m in METRICS]
    figure(rows, f"{ASIN} chips | Best-of-8 (shared pool, {K} outputs)", os.path.join(out, "bon8_comparison.jpg"), K)
    return sels


def run_zo(out):
    runs = {}
    for m in ("ours", "dino_global", "imagereward"):
        logs = sorted(glob.glob(os.path.join(out, "runs", f"zo9_{m}_search", CAT, ASIN, f"{VAR}_o*", "search_log.json")), key=lambda f: int(f.split("_o")[-1].split("/")[0]))
        runs[m] = [json.load(open(f)) | {"_dir": os.path.dirname(f)} for f in logs]
    K = min(len(v) for v in runs.values())
    base = runs["ours"]
    prompt = base[0]["prompt"]
    items = {"plain": [(os.path.join(L["_dir"], L["first_file"]), L["init_seeds"][0]) for L in base[:K]]}
    for m, Ls in runs.items():
        items[m] = [(os.path.join(L["_dir"], L["best_file"]), None) for L in Ls[:K]]
    flat = [p for v in items.values() for p, _ in v]
    g = global_scores(flat, prompt)
    c = crop_scores(flat)
    sc = [{**{m: g[m][i] for m in g}, **{m: c[m][i] for m in c}} for i in range(len(flat))]
    sels, i = {}, 0
    for s, v in items.items():
        sels[s] = []
        for p, seed in v:
            sels[s].append((p, seed if seed is not None else os.path.splitext(os.path.basename(p))[0], sc[i]))
            i += 1
    od = os.path.join(out, "zo9")
    os.makedirs(od, exist_ok=True)
    save_selection(od, sels)
    json.dump({"prompt": prompt, "selected": {s: [{"file": os.path.relpath(p, out), "scores": x} for p, _, x in v]
                                              for s, v in sels.items()},
               "search_traces": {m: [{"pivot_score_per_round": L["pivot_score_per_round"],
                                      "best_file": L["best_file"], "first_score": L["first_score"],
                                      "best_score": L["best_score"]} for L in Ls[:K]] for m, Ls in runs.items()}},
              open(os.path.join(od, "scores.json"), "w"), indent=1)
    rows = [("plain", sels["plain"])] + [(f"ZO-9\n{SHORT[m]}", sels[m]) for m in runs]
    figure(rows, f"{ASIN} chips | Zero-order (3 random -> 3 nbrs -> 3 nbrs, 9 gens/output, {K} outputs)",
           os.path.join(out, "zo9_comparison.jpg"), K)
    return sels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bon", "zo"])
    ap.add_argument("--out", default=os.path.join(REPO, "samples/daewon/chips_B01N4OXQ3R"))
    a = ap.parse_args()
    sels = run_bon(a.out) if a.mode == "bon" else run_zo(a.out)
    print("\nselector  " + "  ".join(f"{SHORT[m]:>10}" for m in METRICS))
    for s, v in sels.items():
        print(f"{s:<12}" + "  ".join(f"{sum(x[2][m] for x in v) / len(v):>10.3f}" for m in METRICS))


if __name__ == "__main__":
    main()
