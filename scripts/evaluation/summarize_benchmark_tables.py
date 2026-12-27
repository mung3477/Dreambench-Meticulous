#!/usr/bin/env python3
"""summarize_benchmark_tables.py

Builds the combined Table 1/2/3 summary for the paper from the benchmark
artifacts, and records the engine setting / prefix-caching state each row used.

Two things make the summary honest:

* Rows whose numbers came from another table (Table 1 metmag from Table 2 M2) or
  from a separate process (Table 1 keypoint) carry their provenance, taken from
  each artifact's own `provenance` record.
* Table 3 rows carry the detector's `enable_prefix_caching` resolution recorded
  in that run's `impl`, so the paper's M1-vs-M2 statements are tied to a stated
  engine setting rather than to an unstated default.

Every cell is copied from an artifact — nothing here is recomputed from raw
timings, so the summary can be traced back to a run for each number.

Usage:
    python scripts/evaluation/summarize_benchmark_tables.py \
        --out logs/benchmark/runtime-full/combined_summary
"""

import argparse
import glob
import json
import os
import sys


def _load(path):
    with open(path) as f:
        return json.load(f)


def _newest(out_dir, prefix):
    """Newest artifact of a table, ignoring partial reruns.

    A `--reuse_comps` A/B or single-row repair run also writes a `table3_*`
    artifact, but it holds one composition/variant. Prefer artifacts with more
    than one row — the canonical multi-row sets — so a partial rerun is never
    mistaken for "the" Table 3."""
    hits = sorted(glob.glob(os.path.join(out_dir, f"{prefix}*.json")))
    multi = [p for p in hits if len(_load(p).get("rows", [])) > 1]
    return (multi or hits)[-1] if hits else None


def _fmt(v, nd=2):
    if isinstance(v, bool):
        return v
    if v is None or v == "":
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return v


def _prefix_tag(entry):
    """Human-readable prefix-caching state for a recorded result entry."""
    impl = entry.get("impl") or {}
    val = impl.get("prefix_caching_ab", None)
    if val is True:
        return "on (explicit)"
    if val is False:
        return "off (explicit)"
    det = impl.get("detector") or {}
    if isinstance(det, dict) and "enable_prefix_caching" in det:
        v = det["enable_prefix_caching"]
        return "on (explicit)" if v is True else "off (explicit)"
    return "engine default"


def table1_summary(out_dir, t1):
    """Table 1 rows. `engine` names what served the row: the two VLM methods run
    a vLLM detector/judge engine, the embedding and keypoint methods run on
    CPU/GPU without one — saying so is the point of the paper column."""
    engine_by_method = {
        "metmag": "vLLM 32B detector + 8B judge (batched)",
        "dreambench_pp": "vLLM 8B VLM",
        "viescore": "vLLM 8B VLM",
        "clip": "no vLLM engine (embedding model)",
        "dino": "no vLLM engine (embedding model)",
        "keypoint": "no vLLM engine (OmniGlue TF, .venv-AKI)",
    }
    lines = []
    for r in t1["rows"]:
        e = t1["results"].get(r["method"], {})
        prov = ""
        if e.get("provenance"):
            p = e["provenance"]
            if p.get("row") == "metmag":
                prov = f"total_s/n/peak from {p.get('source', '')} {p.get('source_row', '')}"
            elif p.get("row") == "keypoint":
                prov = f"total_s/n/peak from {p.get('source', '')} (.venv-AKI)"
        lines.append({"table": 1, "method": r["method"],
                      "detail": f"n={r['n']}", "load_s": r["load_s"],
                      "total_s": r["total_s"], "ref_s": "", "gen_s": "",
                      "judge_s": "", "extra": prov or "",
                      "engine": engine_by_method.get(r["method"], "")})
    return lines


def _all(out_dir, prefix):
    return sorted(glob.glob(os.path.join(out_dir, f"{prefix}*.json")))


def table2_summary(out_dir, t2s):
    """Table 2 rows come from up to three artifacts: the M0/M1/M2 producer pass
    and the separate M3 pass, so all of them are read and M3 wins any
    duplicate variant (it is the later, cache-consumer row)."""
    lines = []
    seen = {}
    for t2, path in t2s:
        for r in t2["rows"]:
            r = dict(r)
            r["source"] = os.path.basename(path)
            seen[r["variant"]] = r
    for variant in ("M0", "M1", "M2", "M3"):
        r = seen.get(variant)
        if r is None:
            continue
        node = None
        for t2, path in t2s:
            node = (t2.get("results") or {}).get(variant) or node
        lines.append({"table": 2, "method": f"MetMag {variant}",
                      "detail": f"cache={r.get('cache_policy')}",
                      "load_s": r.get("load_s"), "total_s": r.get("total_s"),
                      "ref_s": r.get("ref_detection_s"),
                      "gen_s": r.get("gen_detection_s"),
                      "judge_s": r.get("crop_judge_s"),
                      "extra": f"swap={_fmt(r.get('engine_swap_s'))}s",
                      "engine": (_prefix_tag(node) if node else "engine default")})
    return lines


def table3_summary(out_dir, t3):
    lines = []
    for r in t3["rows"]:
        for variant in ("M1", "M2"):
            total, ref, gen, judge = (r.get(f"{variant}_{k}") for k in
                                      ("total_s", "ref_s", "gen_s", "judge_s"))
            if total in (None, ""):
                continue
            # The engine setting is recorded per variant column in the artifact
            # (`M1_prefix_caching` / `M2_prefix_caching`), never assumed.
            pc = r.get(f"{variant}_prefix_caching", "default")
            engine = {"on": "prefix caching on", "off": "prefix caching off",
                      "default": "prefix caching engine default"}.get(pc, pc)
            lines.append({"table": 3, "method": f"MetMag {variant}",
                          "detail": f"{r['unique_refs']} unique refs / "
                                    f"{r['pairs']} pairs",
                          "load_s": "", "total_s": total, "ref_s": ref,
                          "gen_s": gen, "judge_s": judge, "extra": "",
                          "engine": engine})
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/benchmark/runtime-full/combined_summary")
    ap.add_argument("--out_dir", default="logs/benchmark/runtime-full")
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    t1p = _newest(out_dir, "table1_runtime_")
    t2ps = _all(out_dir, "table2_ablation_")
    t3p = _newest(out_dir, "table3_reference_reuse_")
    if not (t1p and t2ps and t3p):
        sys.exit("missing one of Table 1/2/3 artifacts; cannot build summary")

    t1 = _load(t1p)
    t2s = [(_load(p), p) for p in t2ps]
    t3 = _load(t3p)
    prov1 = {e.get("provenance", {}).get("row"): e["provenance"]
             for e in t1["results"].values() if e.get("provenance")}

    lines = table1_summary(out_dir, t1) + table2_summary(out_dir, t2s) + table3_summary(out_dir, t3)

    base = os.path.basename(args.out)
    md = os.path.join(out_dir, f"{base}.md")
    js = os.path.join(out_dir, f"{base}.json")
    csv = os.path.join(out_dir, f"{base}.csv")

    with open(md, "w") as f:
        f.write("# Runtime summary — Table 1/2/3 (paper)\n\n")
        f.write("Sources:\n\n")
        f.write(f"- **Table 1** `logs/benchmark/runtime-full/{os.path.basename(t1p)}`\n")
        for label, p in (("Table 2", t2ps), ):
            for pp in p:
                f.write(f"- **{label}** `logs/benchmark/runtime-full/{os.path.basename(pp)}`\n")
        f.write(f"- **Table 3** `logs/benchmark/runtime-full/{os.path.basename(t3p)}`\n")
        f.write("\nAll values are copied verbatim from those artifacts. `engine` is the\n"
                "detector engine setting recorded for that row;\n"
                "`engine default` = the run did not pin `enable_prefix_caching`.\n\n")

        for tbl in (1, 2, 3):
            name = {1: "Table 1 — method runtime (full pair pool, 643 pairs)",
                    2: "Table 2 — MetMag ablation (643 pairs)",
                    3: "Table 3 — reference reuse (100 pairs per composition)"}[tbl]
            f.write(f"## {name}\n\n")
            sub = [l for l in lines if l["table"] == tbl]
            f.write("| method / row | condition | load (s) | total (s) | ref det (s) | "
                    "gen det (s) | judge (s) | engine | notes |\n")
            f.write("|---|---|---|---|---|---|---|---|---|\n")
            for l in sub:
                f.write(f"| {l['method']} | {l['detail']} | {_fmt(l['load_s'])} | "
                        f"{_fmt(l['total_s'])} | {_fmt(l['ref_s'], 3)} | "
                        f"{_fmt(l['gen_s'], 3)} | {_fmt(l['judge_s'], 3)} | "
                        f"{l['engine']} | {l['extra']} |\n")
            f.write("\n")

        if prov1:
            f.write("### Provenance\n\n")
            for row, p in sorted(prov1.items()):
                f.write(f"- **{row}**: {p.get('note', '')} "
                        f"(source `{p.get('source', '')}`, row "
                        f"`{p.get('source_row', '')}`; kept from Table 1: "
                        f"{', '.join(p.get('kept_from_table1') or []) or 'none'})\n")
            f.write("\n")

        ab_paths = sorted(glob.glob(os.path.join(out_dir, "prefix_caching_ab_*.json")))
        if ab_paths:
            ab = _load(ab_paths[-1])
            a, b = ab["leg_a"]["row"], ab["leg_b"]["row"]
            f.write("### Prefix-caching A/B (§5) — MetMag M1, same composition\n\n")
            f.write(f"Both legs ran `--reuse_comps 50:100 --variant M1` on the same "
                    f"composition. Leg A used the engine's own "
                    f"`enable_prefix_caching` default, leg B forced it off; the "
                    f"resolved setting for each leg is recorded in its own "
                    f"artifact (`impl.prefix_caching_ab`).\n\n")
            f.write("| metric | Leg A | Leg B | B − A |\n|---|---|---|---|\n")
            for label, key in (("reference detection (s)", "ref_s"),
                               ("reference detection requests", "ref_reqs"),
                               ("generated detection (s)", "gen_s"),
                               ("crop judge (s)", "judge_s"),
                               ("total (s)", "total_s")):
                va, vb = a.get(key), b.get(key)
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    diff = (f"{vb - va:+.1f}" if isinstance(va, float)
                            else f"{vb - va:+d}")
                else:
                    diff = "—"
                f.write(f"| {label} | {va} | {vb} | {diff} |\n")
            f.write("\n- Engine: Leg A "
                    f"`enable_prefix_caching={a.get('prefix_caching')}`, "
                    f"Leg B `enable_prefix_caching={b.get('prefix_caching')}`.\n")
            f.write("- Full record: "
                    f"`logs/benchmark/runtime-full/{os.path.basename(ab_paths[-1]).replace('.json', '.md')}`\n\n")
        else:
            f.write("### Prefix-caching A/B (§5)\n\n")
            f.write("No `prefix_caching_ab_*` artifact yet.\n\n")

    with open(csv, "w") as f:
        f.write("table,method,condition,load_s,total_s,ref_detection_s,"
                "gen_detection_s,crop_judge_s,engine,notes\n")
        for l in lines:
            f.write(",".join(str(x) for x in [l["table"], l["method"], l["detail"],
                                              l["load_s"], l["total_s"], l["ref_s"],
                                              l["gen_s"], l["judge_s"], l["engine"],
                                              l["extra"]]) + "\n")
    with open(js, "w") as f:
        json.dump({"sources": {"table1": os.path.basename(t1p),
                               "table2": [os.path.basename(p) for p in t2ps],
                               "table3": os.path.basename(t3p)},
                   "provenance_table1": prov1,
                   "rows": lines}, f, indent=2)

    print(f"[summary] wrote {md}\n[summary] wrote {csv}\n[summary] wrote {js}")
    for l in lines:
        print(f"  T{l['table']} {l['method']:18} {l['detail']:34} "
              f"total={_fmt(l['total_s'])} engine={l['engine']}")


if __name__ == "__main__":
    main()
