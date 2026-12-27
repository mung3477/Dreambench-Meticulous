#!/usr/bin/env python3
"""
Comparison figure for a multi-metric best_of_n run (one shared candidate pool per output).

Rows: plain (candidate 0) + one row per metric's pick. Columns: Ref, GT, o0..o{K-1}.
Caption: seed, then every metric's score for that image (from the run's search_log.json).

Example:
  python daewon/visualize_multi.py --samples_dir samples/daewon/multi3 \
      -c raw_meta_Baby_Products -a B07YJKWTYW --out fig.jpg
"""
import os
import json
import argparse

from PIL import Image, ImageDraw, ImageFont

SHORT = {"ours": "ours", "dino": "dino-crop", "dino_global": "dino-glob"}
ORDER = ["plain", "dino", "dino_global", "ours"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples_dir", required=True)
    p.add_argument("--search_dir", default=None)
    p.add_argument("-c", "--category", required=True)
    p.add_argument("-a", "--asin", required=True)
    p.add_argument("--variation", default="variation_1")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    rel = os.path.join(a.category, a.asin)
    sdir = os.path.join(a.search_dir or a.samples_dir.rstrip("/") + "_search", rel)
    outs = sorted(d for d in os.listdir(sdir) if d.startswith(a.variation)
                  and os.path.exists(os.path.join(sdir, d, "search_log.json")))
    logs = [json.load(open(os.path.join(sdir, d, "search_log.json"))) for d in outs]
    metrics = list(logs[0]["candidates"][0]["scores"])
    sels = [s for s in ORDER if s in logs[0]["selection"]] + \
           [s for s in logs[0]["selection"] if s not in ORDER]
    K, n = len(logs), logs[0]["n"]

    T, LW, CAP, HDR = 330, 175, 54, 56
    f = ImageFont.load_default(size=16)
    fb = ImageFont.load_default(size=24)
    W, H = LW + (2 + K) * T, HDR + len(sels) * (T + CAP)
    can = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(can)
    d.text((10, 14), f"{a.asin} {a.variation} | shared pool BoN n={n} x {K} outputs  "
                     f"(caption: seed, {' / '.join(SHORT.get(m, m) for m in metrics)})", font=fb, fill="black")

    def tile(path):
        im = Image.open(path).convert("RGB")
        im.thumbnail((T, T))
        bg = Image.new("RGB", (T, T), "white")
        bg.paste(im, ((T - im.width) // 2, (T - im.height) // 2))
        return bg

    aux = os.path.join(a.samples_dir, "plain", rel)
    ref, gt = os.path.join(aux, "reference.jpg"), os.path.join(aux, f"gt_{a.variation}.jpg")
    for r, sel in enumerate(sels):
        y = HDR + r * (T + CAP)
        label = "plain" if sel == "plain" else "BoN\n" + SHORT.get(sel, sel)
        d.multiline_text((8, y + T // 2 - 90), label, font=fb, fill="black")
        picks = [L["candidates"][L["selection"][sel]["index"]] for L in logs]
        means = [f"{SHORT.get(m, m)} {sum(c['scores'][m] for c in picks) / K:.3f}" for m in metrics]
        d.multiline_text((8, y + T // 2 - 15), "mean\n" + "\n".join(means), font=f, fill=(180, 0, 0))
        cells = [(ref, "Ref"), (gt, "GT")]
        for k, (o, c) in enumerate(zip(outs, picks)):
            cells.append((os.path.join(sdir, o, c["file"]),
                          f"o{k} s{c['seed']}  " + " / ".join(f"{c['scores'][m]:.3f}" for m in metrics)))
        for ci, (path, cap) in enumerate(cells):
            x = LW + ci * T
            can.paste(tile(path), (x, y))
            d.text((x + 6, y + T + 8), cap, font=f, fill="black")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    can.save(a.out, quality=90)
    print(a.out)


if __name__ == "__main__":
    main()
