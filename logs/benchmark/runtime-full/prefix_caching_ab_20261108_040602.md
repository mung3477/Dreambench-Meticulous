# Prefix-caching A/B — MetMag M1 (reference reuse)

- Leg A `table3_reference_reuse_20261108_031012.json`: `enable_prefix_caching` = **default**
- Leg B `table3_reference_reuse_20261108_040501.json`: `enable_prefix_caching` = **off**
- Composition: **identical** (50 unique refs / 100 pairs leg A vs 50 / 100 leg B)

| metric | Leg A | Leg B | B − A |
|---|---|---|---|---|
| reference detection (s) | 2574.652 | 2613.96 | +39.308 |
| generated detection (s) | 409.716 | 415.889 | +6.173 |
| crop judge (s) | 14.209 | 14.563 | +0.354 |
| total (s) | 3057.336 | 3104.024 | +46.688 |
| reference detection requests | 100 | 100 | +0 |
| generated detection requests | 100 | 100 | +0 |

### Reading

- Reference detection moved by **+39.3 s** (1.02×) between legs.
- The request count is unchanged at 100, so any change in `ref_s` is engine
  behaviour, not a different detection workload.
- Hypothesis: with prefix caching the duplicated reference
  detections are nearly free, so `ref_s` tracks distinct refs
  rather than request count. Disabling it should therefore
  raise the 50-refs leg from ~2.6 ks toward the 100-refs value
  ~5.4 ks - a rise of roughly 2747 s.
- Measured rise: +39.3 s, i.e. 1% of that
  prediction. The result **refutes** the hypothesis: prefix
  caching on this detector engine accounts for only a small
  fraction of the gap, so the M1-vs-M2 masking has another
  cause (see the M1-vs-M2 request counts, not engine
  caching).
- Engine settings are quoted from each leg's own recorded row;
values are copied, never estimated.
