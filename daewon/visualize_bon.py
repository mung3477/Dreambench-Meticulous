#!/usr/bin/env python3
"""
Side-by-side figure of plain vs BoN(dino-crop) vs BoN(dino-global) vs BoN(ours) for one target.

Rows: plain / BoN dino-crop / BoN dino-global / BoN ours. Columns: Ref, GT, o0..o{K-1}.
  - plain, dino-crop, ours: read from the existing runs (<root>/plain3, bon8x3_dino, bon8x3_ours).
  - dino-global: whole-image DINOv2-base CLS cosine vs. reference (same as scripts/evaluation/eval_dino.py,
    raw cosine, no bbox/crop). Computed here over the candidate pools already saved in
    <root>/bon8x3_ours_search (identical to the dino pools), best candidate copied to <root>/bon8x3_dinoglobal.
Caption per image: seed, ours / dino-crop / dino-global ('-' if that seed was never scored by a metric).

Run in .venv-vllm (needs transformers + torch).
Example:
  .venv-vllm/bin/python daewon/visualize_bon.py --root samples/daewon/other3_oldprompt \
      -c raw_meta_All_Beauty -a B0058WE96Q --num_outputs 3 --out fig.jpg
"""
import os
import json
import shutil
import argparse

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROWS = [("plain", "plain3", "plain"), ("dino", "bon8x3_dino", "BoN\ndino-crop"),
        ("dinoG", "bon8x3_dinoglobal", "BoN\ndino-global"), ("ours", "bon8x3_ours", "BoN\nours")]
# optional row, shown when <root>/bon8x3_imagereward/<rel>/<v>_imagereward_log.json exists (written by .venv-imagereward)
IR_ROW = ("ir", "bon8x3_imagereward", "BoN\nImageReward")

_DINO = {}


@torch.no_grad()
def dino_embed(paths, device="cuda"):
    if not _DINO:
        from transformers import AutoImageProcessor, AutoModel
        _DINO["m"] = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
        _DINO["p"] = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    ims = [Image.open(p).convert("RGB") for p in paths]
    x = _DINO["p"](images=ims, return_tensors="pt").to(device)
    return F.normalize(_DINO["m"](**x).last_hidden_state[:, 0, :], dim=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("-c", "--category", required=True)
    p.add_argument("-a", "--asin", required=True)
    p.add_argument("--variation", default="variation_1")
    p.add_argument("--num_outputs", type=int, default=3)
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--data_dir", default="assets/data/amzn")
    p.add_argument("--title", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    rel = os.path.join(a.category, a.asin)
    K, v = a.num_outputs, a.variation
    scores = {"ours": {}, "dino": {}, "dinoG": {}, "ir": {}}
    chosen = {"plain": [a.seed + k for k in range(K)], "dino": [None] * K, "dinoG": [None] * K, "ours": [None] * K}
    rows = list(ROWS)
    irf = os.path.join(a.root, IR_ROW[1], rel, f"{v}_imagereward_log.json")
    if os.path.exists(irf):
        IL = json.load(open(irf))
        scores["ir"] = {int(s): x for s, x in IL["scores"].items()}
        chosen["ir"] = (IL["chosen"] + [None] * K)[:K]
        rows.append(IR_ROW)
    MS = [("ours", "ours"), ("dino", "dino-crop"), ("dinoG", "dino-glob")] + ([("ir", "ImgRwd")] if scores["ir"] else [])
    ref = os.path.join(a.data_dir, rel, "reference.jpg")
    ref_emb = dino_embed([ref])
    seed_file = {}
    for m in ("dino", "ours"):
        for k in range(K):
            d = os.path.join(a.root, f"bon8x3_{m}_search", rel, f"{v}_o{k}")
            f = os.path.join(d, "search_log.json")
            if not os.path.exists(f):
                continue
            L = json.load(open(f))
            for c in L["candidates"]:
                scores[m][c["seed"]] = c["score"]
                seed_file[c["seed"]] = os.path.join(d, c["file"])
            chosen[m][k] = L["best_seed"]
    # whole-image DINO over every saved candidate (+ plain images, in case their seed is not in a pool)
    seeds = sorted(seed_file)
    if seeds:
        sims = (dino_embed([seed_file[s] for s in seeds]) @ ref_emb.T).squeeze(1).tolist()
        scores["dinoG"].update(dict(zip(seeds, sims)))
    for k, s in enumerate(chosen["plain"]):
        pp = os.path.join(a.root, "plain3", rel, f"{v}_o{k}.jpg")
        if s not in scores["dinoG"] and os.path.exists(pp):
            scores["dinoG"][s] = float((dino_embed([pp]) @ ref_emb.T).item())
    # dino-global selection over the same pools as the other BoN runs
    n = None
    for k in range(K):
        f = os.path.join(a.root, "bon8x3_ours_search", rel, f"{v}_o{k}", "search_log.json")
        if not os.path.exists(f):
            continue
        pool = [c["seed"] for c in json.load(open(f))["candidates"]]
        n = len(pool)
        best = max(pool, key=lambda s: scores["dinoG"][s])
        chosen["dinoG"][k] = best
        dst = os.path.join(a.root, "bon8x3_dinoglobal", rel, f"{v}_o{k}.jpg")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(seed_file[best], dst)
    if n is not None:
        json.dump({"metric": "dino_global (dinov2-base CLS cosine, whole image)", "n": n,
                   "chosen": chosen["dinoG"], "scores": {str(s): scores["dinoG"][s] for s in seeds}},
                  open(os.path.join(a.root, "bon8x3_dinoglobal", rel, f"{v}_dinoglobal_log.json"), "w"), indent=1)

    def fmt(m, s):
        return f"{scores[m][s]:.3f}" if s in scores[m] else "-"

    aux = os.path.join(a.root, "plain3", rel)
    gt = os.path.join(aux, f"gt_{v}.jpg")

    T, LW, CAP, HDR = 340, 170, 60, 56
    f = ImageFont.load_default(size=17)
    fb = ImageFont.load_default(size=24)
    W, H = LW + (2 + K) * T, HDR + len(rows) * (T + CAP)
    can = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(can)
    d.text((10, 14), a.title or f"{a.asin} {v} | BoN n={n or '?'} x {K} outputs  "
                                f"(caption: seed, " + " / ".join(nm for _, nm in MS) + ")", font=fb, fill="black")

    def tile(path):
        im = Image.open(path).convert("RGB")
        im.thumbnail((T, T))
        bg = Image.new("RGB", (T, T), "white")
        bg.paste(im, ((T - im.width) // 2, (T - im.height) // 2))
        return bg

    for r, (key, sub, label) in enumerate(rows):
        y = HDR + r * (T + CAP)
        d.multiline_text((8, y + T // 2 - 90), label, font=fb, fill="black")
        seeds_r = chosen[key]
        done = [s for k, s in enumerate(seeds_r)
                if s is not None and os.path.exists(os.path.join(a.root, sub, rel, f"{v}_o{k}.jpg"))]
        if done:
            lines = []
            for m, nm in MS:
                vals = [scores[m][s] for s in done if s in scores[m]]
                lines.append(f"{nm} {sum(vals) / len(vals):.3f}" if vals else f"{nm} -")
            d.multiline_text((8, y + T // 2 - 15), f"mean ({len(done)}/{K})\n" + "\n".join(lines),
                             font=f, fill=(180, 0, 0))
        cells = [(ref, "Ref"), (gt, "GT")]
        for k, s in enumerate(seeds_r):
            path = os.path.join(a.root, sub, rel, f"{v}_o{k}.jpg")
            cap = (f"o{k} seed {s}\n" + " / ".join(fmt(m, s) for m, _ in MS)
                   if s is not None else f"o{k}")
            cells.append((path if os.path.exists(path) and s is not None else None, cap))
        for c, (path, cap) in enumerate(cells):
            x = LW + c * T
            if path:
                can.paste(tile(path), (x, y))
            else:
                d.rectangle((x + 4, y + 4, x + T - 4, y + T - 4), outline=(190, 190, 190), width=2)
                d.text((x + T // 2 - 40, y + T // 2 - 10), "pending", font=fb, fill=(160, 160, 160))
            d.multiline_text((x + 6, y + T + 6), cap, font=f, fill="black")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    can.save(a.out, quality=90)
    print(a.out, {k: v_ for k, v_ in chosen.items()})


if __name__ == "__main__":
    main()
