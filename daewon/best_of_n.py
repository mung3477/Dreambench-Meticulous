#!/usr/bin/env python3
"""
Best-of-N sampling (Random Search, Ma et al. CVPR'25 Sec.3) for Qwen-Image-Edit-2511 on the AMZN benchmark.

For each output: draw N i.i.d. initial noises (seeds base..base+N-1), generate N images, score each
against the reference with the bbox-crop verifier (--metric), keep the best.
Candidate 0 uses the same seed as plain sampling, so best-of-N always contains the baseline sample.

Without --metric this is plain sampling (one image per output, no search).

Run in .venv-FLUX-Kontext; the scorer is spawned automatically in .venv-niihau-11112 on --scorer_gpus.

Example (10 targets x n=16 -> 160 generations):
  .venv-FLUX-Kontext/bin/python daewon/best_of_n.py \
      -c raw_meta_Grocery_and_Gourmet_Food --max_targets 10 \
      --metric ours --n 16 --samples_dir samples/daewon/qwen-edit_bon16_ours
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def best_of_n(args, gen, scorer, t, paths, base_seed):
    seeds = [base_seed + j for j in range(args.n)]
    images = gen.generate(t["ref_image_path"], t["prompt"], [gen.noise_from_seed(s) for s in seeds])
    cand_paths = []
    for j, (s, img) in enumerate(zip(seeds, images)):
        p = os.path.join(paths["cand_dir"], f"cand{j:03d}_seed{s}.jpg")
        img.save(p)
        cand_paths.append(p)

    res = scorer.score(t["ref_image_path"], t["category"], t["asin"], cand_paths, prompt=t["prompt"])
    by_s = res.get("scores_by_metric") or {args.metric[0]: res["scores"]}
    by_d = res.get("details_by_metric") or {args.metric[0]: res["details"]}
    primary = args.metric[0]
    scores = by_s[primary]
    best = max(range(len(scores)), key=lambda i: scores[i])
    log = {
        "method": "best_of_n", "metric": primary if len(args.metric) == 1 else args.metric, "n": args.n,
        "best_index": best, "best_seed": seeds[best], "best_score": scores[best], "first_score": scores[0],
        "candidates": [{"index": j, "seed": s, "file": os.path.basename(p), "score": scores[j],
                        "rubrics": by_d[primary][j],
                        **({"scores": {m: by_s[m][j] for m in by_s},
                            "rubrics_by_metric": {m: by_d[m][j] for m in by_d if m != primary}}
                           if len(args.metric) > 1 else {})}
                       for j, (s, p) in enumerate(zip(seeds, cand_paths))],
    }
    if len(args.metric) > 1:  # same pool, one pick per metric; candidate 0 (seed base) = plain sample
        log["selection"] = {"plain": {"index": 0, "seed": seeds[0]}}
        log["selected_files"] = {"plain": cand_paths[0]}
        for m, sc in by_s.items():
            b = max(range(len(sc)), key=lambda i: sc[i])
            log["selection"][m] = {"index": b, "seed": seeds[b], "score": sc[b]}
            log["selected_files"][m] = cand_paths[b]
    return cand_paths[best], log


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(parser)
    args = parser.parse_args()
    common.run(args, "best_of_n", best_of_n)


if __name__ == "__main__":
    main()
