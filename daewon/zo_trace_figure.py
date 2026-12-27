#!/usr/bin/env python3
"""
Per-round trace figure for zero-order runs: one figure per search metric,
rows = outputs, columns = Ref | GT | round0 (3 random) | round1 (3 nbrs) | round2 (3 nbrs).
Green border = became the pivot in that round, thick red border = final pick.

  python daewon/zo_trace_figure.py [--out samples/daewon/chips_B01N4OXQ3R]
"""
import os
import glob
import json
import argparse

from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT, ASIN = "raw_meta_Grocery_and_Gourmet_Food", "B01N4OXQ3R"
REF = os.path.join(REPO, "assets/data/amzn", CAT, ASIN, "reference.jpg")
GT = os.path.join(REPO, "assets/data/amzn", CAT, ASIN, "variation_1.jpg")
NAME = {"ours": "ours", "dino_global": "dino-global", "imagereward": "ImageReward"}


def tile(path, T):
    im = Image.open(path).convert("RGB")
    im.thumbnail((T, T))
    bg = Image.new("RGB", (T, T), "white")
    bg.paste(im, ((T - im.width) // 2, (T - im.height) // 2))
    return bg


def trace_figure(metric, run_dir, out_path):
    logs = sorted(glob.glob(os.path.join(run_dir, CAT, ASIN, "variation_1_o*", "search_log.json")), key=lambda f: int(f.split("_o")[-1].split("/")[0]))
    Ls = [(json.load(open(f)), os.path.dirname(f)) for f in logs]
    rounds = max(c["round"] for c in Ls[0][0]["candidates"]) + 1
    per = max(sum(c["round"] == r for c in Ls[0][0]["candidates"]) for r in range(rounds))
    T, CAP, LW, GAP, HDR = 220, 40, 150, 30, 80
    W = LW + 2 * T + GAP + rounds * (per * T + GAP)
    can = Image.new("RGB", (W, HDR + len(Ls) * (T + CAP)), "white")
    d = ImageDraw.Draw(can)
    f, fb = ImageFont.load_default(size=15), ImageFont.load_default(size=22)
    d.text((10, 10), f"{ASIN} chips | zero-order trace, search metric = {NAME[metric]}   "
                     f"(green = pivot after that round, red = final pick)", font=fb, fill="black")
    x0 = LW + 2 * T + GAP
    for r in range(rounds):
        lab = f"round {r}: {per} random noises" if r == 0 else f"round {r}: {per} neighbors of pivot (cos 0.95)"
        d.text((x0 + r * (per * T + GAP), 50), lab, font=fb, fill=(0, 0, 160))
    for i, (L, dr) in enumerate(Ls):
        y = HDR + i * (T + CAP)
        tr = " → ".join(f"{s:.3f}" for s in L["pivot_score_per_round"])
        d.multiline_text((8, y + 20), f"o{i}\nseeds\n{L['init_seeds'][0]}-{L['init_seeds'][-1]}\n\npivot\n{tr.replace(' → ', chr(10))}",
                         font=f, fill="black")
        can.paste(tile(REF, T), (LW, y))
        can.paste(tile(GT, T), (LW + T, y))
        if i == 0:
            d.text((LW + 6, y + T + 4), "Ref", font=f, fill="black")
            d.text((LW + T + 6, y + T + 4), "GT", font=f, fill="black")
        for c in L["candidates"]:
            x = x0 + c["round"] * (per * T + GAP) + c["cand"] * T
            can.paste(tile(os.path.join(dr, c["file"]), T), (x, y))
            if c["file"] == L["best_file"]:
                d.rectangle([x, y, x + T - 1, y + T - 1], outline=(220, 0, 0), width=8)
            elif c.get("pivot"):
                d.rectangle([x, y, x + T - 1, y + T - 1], outline=(0, 170, 0), width=6)
            lab = f"{c['score']:.3f}" + (f"  s{c['seed']}" if "seed" in c else "") + ("  (plain)" if c["round"] == 0 and c["cand"] == 0 else "")
            d.text((x + 6, y + T + 4), lab, font=f, fill="black")
    can.save(out_path, quality=88)
    print(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "samples/daewon/chips_B01N4OXQ3R"))
    a = ap.parse_args()
    for m in NAME:
        rd = os.path.join(a.out, "runs", f"zo9_{m}_search")
        if os.path.isdir(rd):
            trace_figure(m, rd, os.path.join(a.out, f"zo9_trace_{m}.jpg"))


if __name__ == "__main__":
    main()
