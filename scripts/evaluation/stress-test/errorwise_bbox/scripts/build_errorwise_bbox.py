"""3명 전원 OK로 판정한 89장의 bbox에 유형별 노이즈를 넣어 캐시 파일을 만든다.

출력 형식은 원본 bbox_detections_cache.json과 같다:
    {cache_key: [{"bbox": [y0, x0, y1, x1], "label": ..., "description": ...}, ...]}
좌표는 원본 픽셀 단위이고 순서는 Gemini 스타일 yxyx다.

조건
  original           : 원본 그대로
  truncated/iou_XX   : 박스마다 한 변만 안쪽으로 잘라 IoU(원본, 변형) = XX
                       (잘린 박스는 원본 안에 있으므로 IoU = 면적비)
  too_wide/plus_XX   : 중심 기준으로 확대해 면적 = 원본 × (1 + XX%), 이미지 밖으로 나가면
                       크기는 유지하고 안쪽으로 밀어 넣음 (원본은 항상 포함됨) → IoU = 1/(1+XX%)
  missing/drop_K     : 이미지마다 "작고 세밀하고 중요한" 박스 K개 삭제 (K는 누적: drop_2 ⊃ drop_1)

usage: python3 scripts/build_errorwise_bbox.py   (errorwise_bbox/ 기준 상대경로 불필요)
"""
import csv, json, math, os, random, re
from collections import Counter

SEED = 42
TRUNC_IOU = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
WIDE_PCT = [10, 20, 30, 40, 50]
DROP_K = [1, 2, 3, 4, 5]

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # errorwise_bbox/
ROOT = os.path.dirname(HERE)                                              # Dreambench-Meticulous/
ITEMS = os.path.join(ROOT, "Meticulous-HumanFeedBack", "items.json")
REVIEW = os.path.join(ROOT, "bbox_level_review", "bbox_level_minc.json")

# ---------------------------------------------------------------- 대상 89장
items = {it["item_id"]: it for it in json.load(open(ITEMS))["items"]}
review = json.load(open(REVIEW))
target_ids = sorted(im["item_id"] for im in review["images"] if im["source"] == "auto_ok_unanimous")
assert len(target_ids) == 89, len(target_ids)
targets = [items[i] for i in target_ids]


def yxyx(x0, y0, x1, y1):
    return [round(y0, 1), round(x0, 1), round(y1, 1), round(x1, 1)]


def entry(b, xyxy):
    return {"bbox": yxyx(*xyxy), "label": b["label"], "description": b.get("description", "")}


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (area(a) + area(b) - inter)


def write(rel, data):
    path = os.path.join(HERE, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)


stats = {"seed": SEED, "n_images": len(targets), "n_boxes": sum(len(t["boxes"]) for t in targets),
         "target_item_ids": target_ids}

# ---------------------------------------------------------------- original
write("original.json", {t["cache_key"]: [entry(b, b["bbox_xyxy"]) for b in t["boxes"]] for t in targets})

# ---------------------------------------------------------------- truncated
# 박스마다 자를 변을 하나 고정(모든 IoU 수준에서 같은 변) → 수준 간 단조 변화
SIDES = ["left", "right", "top", "bottom"]
side_rng = random.Random(SEED)
trunc_side = {(t["item_id"], b["box_index"]): side_rng.choice(SIDES) for t in targets for b in t["boxes"]}


def truncate(xyxy, side, keep):
    x0, y0, x1, y1 = xyxy
    w, h = x1 - x0, y1 - y0
    if side == "left":
        x0 = x1 - w * keep
    elif side == "right":
        x1 = x0 + w * keep
    elif side == "top":
        y0 = y1 - h * keep
    else:
        y1 = y0 + h * keep
    return [x0, y0, x1, y1]


stats["truncated"] = {"side_counts": dict(Counter(trunc_side.values()))}
for t_iou in TRUNC_IOU:
    out, ious = {}, []
    for t in targets:
        lst = []
        for b in t["boxes"]:
            nb = truncate(b["bbox_xyxy"], trunc_side[(t["item_id"], b["box_index"])], t_iou)
            ious.append(iou(b["bbox_xyxy"], nb))
            lst.append(entry(b, nb))
        out[t["cache_key"]] = lst
    tag = f"iou_{int(round(t_iou * 100))}"
    write(f"truncated/{tag}.json", out)
    stats["truncated"][tag] = {"target_iou": t_iou, "mean_iou": sum(ious) / len(ious),
                               "min_iou": min(ious), "max_iou": max(ious)}

# ---------------------------------------------------------------- too wide


def widen(xyxy, W, H, ratio):
    """면적을 ratio배로. 종횡비 유지 → 한 축이 이미지 크기에 걸리면 다른 축으로 보충. 이미지 안으로 이동."""
    x0, y0, x1, y1 = xyxy
    w, h = x1 - x0, y1 - y0
    target = w * h * ratio
    s = math.sqrt(ratio)
    nw, nh = w * s, h * s
    if nw > W:
        nw, nh = W, min(H, target / W)
    if nh > H:
        nh, nw = H, min(W, target / H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    nx0 = min(max(cx - nw / 2, 0.0), W - nw)
    ny0 = min(max(cy - nh / 2, 0.0), H - nh)
    nb = [nx0, ny0, nx0 + nw, ny0 + nh]
    # 원본 포함 보장 (부동소수 보정)
    nb = [min(nb[0], x0), min(nb[1], y0), max(nb[2], x1), max(nb[3], y1)]
    return nb


stats["too_wide"] = {}
for pct in WIDE_PCT:
    ratio = 1 + pct / 100
    out, ious, short = {}, [], 0
    for t in targets:
        W, H = t["width"], t["height"]
        lst = []
        for b in t["boxes"]:
            nb = widen(b["bbox_xyxy"], W, H, ratio)
            assert nb[0] >= -1e-6 and nb[1] >= -1e-6 and nb[2] <= W + 1e-6 and nb[3] <= H + 1e-6
            got = area(nb) / area(b["bbox_xyxy"])
            if got < ratio - 1e-3:
                short += 1
            ious.append(iou(b["bbox_xyxy"], nb))
            lst.append(entry(b, nb))
        out[t["cache_key"]] = lst
    tag = f"plus_{pct}"
    write(f"too_wide/{tag}.json", out)
    stats["too_wide"][tag] = {"target_area_ratio": ratio, "target_iou": 1 / ratio,
                              "mean_iou": sum(ious) / len(ious), "min_iou": min(ious), "max_iou": max(ious),
                              "n_boxes_capped_by_image": short}

# ---------------------------------------------------------------- missing
# 우선순위: (1) 텍스트·로고 같은 판독 정보 > (2) 버튼·아이콘 같은 작은 기능 요소 > (3) 그 외
#           같은 등급 안에서는 면적이 작을수록 먼저 삭제.
#           몸체/배경/표면/섹션처럼 구조적인 박스와 이미지 면적 10% 이상인 박스는 후보에서 제외.
TEXT_STRONG = r"\b(logo|logos|brand|wordmark|lettering|letters|monogram|trademark|product name|model name|model number)\b"
TEXT_WEAK = (r"\b(text|texts|word|words|slogan|tagline|name|number|numbers|numeral|numerals|digit|digits|"
             r"inscription|writing|printed|caption|readout|net wt|net weight|oz|ml|fl|gm|mg|kg|lbs?|"
             r"barcode|qr|serial|warning|instructions?|ingredients?|title|headline|badge|emblem|"
             r"symbol|symbols|sign)\b")
FINE = (r"\b(button|buttons|knob|knobs|dial|dials|switch|switches|icon|icons|indicator|indicators|led|leds|"
        r"key|keys|keypad|port|ports|jack|socket|display|screen|gauge|lens|sensor|nozzle|trigger|"
        r"clasp|buckle|hook|zipper pull|pull tab|stud|rivet|gemstone|gem|stone|charm|pendant|"
        r"eye|eyes|star|stars)\b")
STRUCT = (r"\b(body|background|surface|finish|section|panel|base|frame|housing|shell|casing|border|edge|"
          r"outline|silhouette|overall|main|entire|whole|container|bottle|box|packaging|seam|texture|"
          r"textured)\b")
QUOTED = r"['\"‘’“”][^'\"‘’“”]{1,}['\"‘’“”]"
CAPS = r"\b[A-Z0-9][A-Z0-9&+\-.]{2,}\b"        # 'BIG HAIR', 'COCONUT', '100'
DIGIT = r"\d"
# 부품 이름에 쓰이는 약어는 전사된 문자열이 아님
ACRONYMS = {"PCB", "LED", "LEDS", "USB", "LCD", "HDMI", "RGB", "GPS", "DIY", "AAA", "CPU", "SIM"}


def classify(label):
    lo = label.lower()
    reasons = []
    if re.search(TEXT_STRONG, lo):
        reasons.append("brand/logo")
    if re.search(QUOTED, label):
        reasons.append("quoted text")
    caps = [m for m in re.findall(CAPS, label) if m not in ACRONYMS]
    if caps:
        reasons.append("transcribed caps/number")
    if re.search(DIGIT, label):
        reasons.append("digit")
    weak = re.search(TEXT_WEAK, lo)
    if weak:
        reasons.append(f"text word '{weak.group(0)}'")
    if reasons:
        # 텍스트 등급 안의 세부 중요도: 브랜드·실제 문자열 전사 > 일반 텍스트 언급
        strong = any(r in ("brand/logo", "quoted text", "transcribed caps/number", "digit") for r in reasons)
        return 1, (0 if strong else 1), reasons
    fine = re.search(FINE, lo)
    if fine:
        return 2, 0, [f"fine element '{fine.group(0)}'"]
    return 3, 0, []


AREA_CAP = 0.10
rank_rows, drop_order = [], {}
for t in targets:
    A = t["width"] * t["height"]
    cands = []
    for b in t["boxes"]:
        frac = area(b["bbox_xyxy"]) / A
        tier, sub, reasons = classify(b["label"])
        structural = bool(re.search(STRUCT, b["label"].lower()))
        # 텍스트 등급은 'label'/'body' 같은 단어가 섞여도 유지 (예: 'net weight label 3g')
        eligible = frac < AREA_CAP and (tier == 1 or not structural)
        cands.append({"b": b, "frac": frac, "tier": tier if eligible else 9, "sub": sub,
                      "reasons": reasons, "structural": structural, "eligible": eligible})
    cands.sort(key=lambda c: (c["tier"], c["sub"], c["frac"]))
    drop_order[t["item_id"]] = [c["b"]["box_index"] for c in cands]
    for r, c in enumerate(cands, 1):
        rank_rows.append({
            "item_id": t["item_id"], "asin": t["asin"], "cache_key": t["cache_key"],
            "drop_rank": r, "box_index": c["b"]["box_index"], "label": c["b"]["label"],
            "tier": {1: "1_text", 2: "2_fine_element", 3: "3_other_small", 9: "excluded"}[c["tier"]],
            "area_pct": round(100 * c["frac"], 3), "reasons": "; ".join(c["reasons"]),
            "excluded_why": ("" if c["eligible"] else
                             ("area>=10%" if c["frac"] >= AREA_CAP else "structural")),
            "dropped_in": ",".join(f"drop_{k}" for k in DROP_K if r <= k),
        })

stats["missing"] = {"rule": "tier1 text/logo > tier2 fine element > tier3 other small; within tier smaller first; "
                            "structural or >=10% area boxes excluded; cumulative across K"}
for k in DROP_K:
    out, tiers = {}, Counter()
    for t in targets:
        drop = set(drop_order[t["item_id"]][:k])
        out[t["cache_key"]] = [entry(b, b["bbox_xyxy"]) for b in t["boxes"] if b["box_index"] not in drop]
    for row in rank_rows:
        if row["drop_rank"] <= k:
            tiers[row["tier"]] += 1
    write(f"missing/drop_{k}.json", out)
    stats["missing"][f"drop_{k}"] = {"n_dropped": k * len(targets),
                                     "n_boxes_left": sum(len(v) for v in out.values()),
                                     "dropped_by_tier": dict(tiers)}

with open(os.path.join(HERE, "missing", "drop_ranking.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rank_rows[0]))
    w.writeheader()
    w.writerows(rank_rows)

# ---------------------------------------------------------------- 공통 인덱스
with open(os.path.join(HERE, "images_index.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["item_id", "asin", "category", "cache_key", "width", "height", "n_boxes", "image"])
    for t in targets:
        w.writerow([t["item_id"], t["asin"], t["category"], t["cache_key"], t["width"], t["height"],
                    len(t["boxes"]), "Meticulous-HumanFeedBack/" + t["image"]])

write("stats.json", stats)
print(json.dumps({k: v for k, v in stats.items() if k != "target_item_ids"}, indent=1, ensure_ascii=False))
