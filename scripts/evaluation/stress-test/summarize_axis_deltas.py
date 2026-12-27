#!/usr/bin/env python3
"""Roll the fullpool stress-test results up into one table per perturbation axis.

Inputs (both produced upstream, same analysis dir):
  summary.csv                          analyze_stress_results.py  -> per (rung, cond):
       mean_cond, mean_delta (vs 'original' baseline, same rung), mae, kendall_tau_b
  stress_condition_rank_alignment.csv  run_condition_rank_alignment.py -> per cond:
       pairwise_accuracy_pct, tie_rate_pct, auc_z (+ 3-step decomposition columns)
  summary.json                         analyze_stress_results.py -> cross_rung ladder ordering

Outputs (in the same dir): axis_summary.md + axis_summary.csv.
The primary table is the ORIGINAL rung (each axis measured alone, no noise
combination); a compact ladder table adds mean-score-per-rung + ordering flags.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

AXES = [
    ("truncated (IoU)", ["iou-80", "iou-60", "iou-40"]),
    ("too-wide (+%)",   ["wide-10", "wide-30", "wide-50"]),
    ("missing (drop)",  ["drop-1", "drop-3", "drop-5"]),
    ("occlusion (side, SDG)", ["occl-side-10", "occl-side-20", "occl-side-30", "occl-side-50"]),
    ("contrast (SDG)",  ["contrast-80", "contrast-60", "contrast-40"]),
]
# Informed-occlusion experiment: occl-side-* rerun with --judge_occlusion_note
# (the judge is told the black strip is intended viewpoint/self-occlusion).
# Recovery % = (Δ_uninformed − Δ_informed) / Δ_uninformed; the drop axis is the
# control that should NOT recover (real generation-induced omission).
INFORMED = {"occl-side-10": "occl-side-10-informed",
            "occl-side-20": "occl-side-20-informed",
            "occl-side-30": "occl-side-30-informed",
            "occl-side-50": "occl-side-50-informed"}
RUNGS = [("original", "original"), ("noised-0.625x", "noised-0.625x"), ("noised-0.25x", "noised-0.25x")]

def fnum(v, nd=4):
    return "-" if v in (None, "", "-") else f"{float(v):.{nd}f}"

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis_dir", default="outputs/bbox_crop_eval/stress-test-fullpool/analysis")
    ap.add_argument("--out_md", default=None)
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()
    adir = Path(args.analysis_dir)
    out_md = Path(args.out_md or adir / "axis_summary.md")
    out_csv = Path(args.out_csv or adir / "axis_summary.csv")

    summary = {r["cond"] + "|" + r["rung"]: r
               for r in csv.DictReader(open(adir / "summary.csv"))}
    rank = {r["condition"]: r for r in csv.DictReader(open(adir / "stress_condition_rank_alignment.csv"))}
    ladder = json.load(open(adir / "summary.json"))["cross_rung"]["per_cond"]

    base_s = summary.get("original|original", {})
    base_mean = float(base_s["mean_cond"]) if base_s.get("mean_cond") else None
    base_r = rank.get("original", {})
    base_pairacc = float(base_r["pairwise_accuracy_pct"]) if base_r else None
    base_auc = float(base_r["auc_z"]) if base_r else None

    md = [f"# Stress-test per-axis score tables (full pool, 643/643/644 pairs per rung)", "",
          f"- Each table = one perturbation axis; each row = one level of that perturbation.",
          f"- `mean (rung)` = judge score on that SDG rung; `Δ (rung)` = vs the same-rung unperturbed baseline.",
          f"- Baseline `original`: mean {fnum(base_mean)} | PairAcc {fnum(base_pairacc, 2)}% | AUC_z {fnum(base_auc, 2)} (rung-independent ranking metrics).",
          f"- PairAcc/AUC_z come from the 3-step ladder ranking; `✓` = ladder ordering mean(orig) > mean(0.625x) > mean(0.25x) preserved.",
          ""]
    csv_rows = []

    # per-rung baseline means/deltas for the reference row
    base_by_rung = {}
    for key, short in RUNGS:
        s = summary.get(f"original|{key}")
        base_by_rung[short] = (float(s["mean_cond"]) if s and s["mean_cond"] else None,
                               None)  # baseline delta vs itself = -

    def fmt_delta_rung(short, delta):
        return fnum(delta)

    for axis, conds in AXES:
        md += [f"## Axis: {axis}", "",
               "| level | mean (orig) | Δ (orig) | mean (0.625x) | Δ (0.625x) | mean (0.25x) | Δ (0.25x) | PairAcc % | ΔPairAcc | AUC_z | ΔAUC_z | ladder |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        # reference row
        ref_cells = []
        for key, short in RUNGS:
            s = summary.get(f"original|{key}")
            m = float(s["mean_cond"]) if s and s["mean_cond"] else None
            ref_cells += [fnum(m), "–"]
        md.append(f"| **baseline (original)** | {ref_cells[0]} | – | {ref_cells[2]} | – | {ref_cells[4]} | – "
                  f"| {fnum(base_pairacc, 2)} | – | {fnum(base_auc, 2)} | – | – |")
        csv_rows.append({"axis": axis, "cond": "original (baseline)", "rung": "all",
                         "mean_orig": ref_cells[0], "mean_0625": ref_cells[2], "mean_025": ref_cells[4],
                         "pairwise_accuracy_pct": base_pairacc, "auc_z": base_auc})

        r = rank  # shorthand
        for c in conds:
            cells = []
            deltas = {}
            means = {}
            for key, short in RUNGS:
                s = summary.get(f"{c}|{key}")
                m = float(s["mean_cond"]) if s and s["mean_cond"] else None
                d = float(s["mean_delta"]) if s and s["mean_delta"] else None
                means[short] = m
                deltas[short] = d
                cells += [fnum(m), ("–" if d is None else f"{d:+.4f}")]
            pa = float(r[c]["pairwise_accuracy_pct"]) if c in r else None
            az = float(r[c]["auc_z"]) if c in r else None
            dpa = (pa - base_pairacc) if (pa is not None and base_pairacc is not None) else None
            daz = (az - base_auc) if (az is not None and base_auc is not None) else None
            ok = ladder.get(c, {}).get("ladder_order_preserved", False)
            md.append(f"| {c} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} | {cells[5]} "
                      f"| {fnum(pa, 2)} | {fnum(dpa, 2)} | {fnum(az, 2)} | {fnum(daz, 2)} | {'✓' if ok else '✗'} |")
            csv_rows.append({"axis": axis, "cond": c, "rung": "all",
                             "mean_orig": means["original"], "delta_orig": deltas["original"],
                             "mean_0625": means["noised-0.625x"], "delta_0625": deltas["noised-0.625x"],
                             "mean_025": means["noised-0.25x"], "delta_025": deltas["noised-0.25x"],
                             "pairwise_accuracy_pct": pa, "delta_pairwise_accuracy_pct": dpa,
                             "auc_z": az, "delta_auc_z": daz, "ladder_order_preserved": ok})
        md += [""]

    # --- informed-occlusion section -------------------------------------------
    # Present only when the informed ratings have been analyzed into summary.csv.
    # One row per (level x rung): the judge prompt now states the black strip is
    # an intended viewpoint/self-occlusion, so recovery % = how much of the
    # uninformed penalty vanishes. The drop axis (real omission) is NOT rerun —
    # it stays the control that should remain penalized.
    inf_rows = []
    for base_cond, inf_cond in INFORMED.items():
        for key, short in RUNGS:
            s_u = summary.get(f"{base_cond}|{key}")
            s_i = summary.get(f"{inf_cond}|{key}")
            if not s_u or not s_i or not s_u.get("mean_cond") or not s_i.get("mean_cond"):
                continue
            d_u = float(s_u["mean_delta"]) if s_u.get("mean_delta") else None
            d_i = float(s_i["mean_delta"]) if s_i.get("mean_delta") else None
            recovery = ((d_u - d_i) / d_u * 100.0) if (d_u and d_i is not None) else None
            r_i, r_u = rank.get(inf_cond, {}), rank.get(base_cond, {})
            row = {"axis": "occlusion (side, SDG)", "cond": inf_cond, "rung": short,
                   "delta_uninformed": d_u, "delta_informed": d_i, "recovery_pct": recovery,
                   "pairacc_uninformed": (float(r_u["pairwise_accuracy_pct"]) if r_u.get("pairwise_accuracy_pct") else None),
                   "pairacc_informed": (float(r_i["pairwise_accuracy_pct"]) if r_i.get("pairwise_accuracy_pct") else None),
                   "auc_z_uninformed": (float(r_u["auc_z"]) if r_u.get("auc_z") else None),
                   "auc_z_informed": (float(r_i["auc_z"]) if r_i.get("auc_z") else None)}
            inf_rows.append(row)
    if inf_rows:
        md += ["## Axis: occlusion — informed judge (occlusion-exception note)", "",
               "Same occl-side-* crops as above, but the judge prompt now states the black strip is an",
               "INTENDED viewpoint/self-occlusion (`--judge_occlusion_note`), so \"hidden\" is not scored",
               "as \"missing\". Recovery % = (Δ_uninformed − Δ_informed) / Δ_uninformed. The drop axis",
               "(real generation-induced omission) was NOT rerun and stays the penalized control.",
               f"Baseline (shared, unperturbed): mean {fnum(base_mean)} | PairAcc {fnum(base_pairacc, 2)}% | AUC_z {fnum(base_auc, 2)}.", "",
               "| level | rung | Δ uninformed | Δ informed | recovery % | PairAcc uninformed | PairAcc informed | AUC_z uninformed | AUC_z informed |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in inf_rows:
            md.append(
                f"| {r['cond'].replace('-informed','')} | {r['rung']} | {fnum(r['delta_uninformed'])} | {fnum(r['delta_informed'])} "
                f"| {fnum(r['recovery_pct'], 1)} | {fnum(r['pairacc_uninformed'], 2)} | {fnum(r['pairacc_informed'], 2)} "
                f"| {fnum(r['auc_z_uninformed'], 2)} | {fnum(r['auc_z_informed'], 2)} |")
        md += [""]
        csv_rows.extend(inf_rows)

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    cols = ["axis", "cond", "rung", "mean_orig", "delta_orig", "mean_0625", "delta_0625",
            "mean_025", "delta_025", "pairwise_accuracy_pct", "delta_pairwise_accuracy_pct",
            "auc_z", "delta_auc_z", "ladder_order_preserved",
            "delta_uninformed", "delta_informed", "recovery_pct",
            "pairacc_uninformed", "pairacc_informed", "auc_z_uninformed", "auc_z_informed"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(csv_rows)
    print(f"[AxisRollup] {len(csv_rows)} rows -> {out_md} + {out_csv}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
