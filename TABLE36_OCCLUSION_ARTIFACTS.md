# Table 36 natural-occlusion artifacts

The archive `table36-occlusion-share_2026-12-30.tar.gz` contains three completed
natural-occlusion verifier runs, their logs, and the three first-stage MetMag
diagnostics. Extract it from the repository root:

```bash
tar -xzf table36-occlusion-share_2026-12-30.tar.gz
```

Read `table36-occlusion-share_2026-12-30/MANIFEST.md` for provenance and
re-aggregation instructions. Each run contains its include list, per-rubric
verdicts, raw and adjusted score maps, summary, and verifier prompt. The runs
use the same 43 sequences and first-stage scores but different verifier
models or prompts; select the appropriate run for the adjusted comparison.

The supplied first-stage diagnostics reproduce the 43-sequence raw MetMag row
(82.17% accuracy, 6.20% ties, 62.00 AUC-z). For a subset, recalculate the
standard deviation and metrics using only the selected sequences.
