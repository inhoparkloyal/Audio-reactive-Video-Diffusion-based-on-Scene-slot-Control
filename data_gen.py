import json, os, re, math, io, sys, time, random, hashlib, traceback
from typing import List, Dict, Tuple, Any, Optional
from dataclasses import dataclass, asdict

import numpy as np
from PIL import Image, ImageOps

# ---- Optional deps guards ----
try:
    import librosa
except Exception as e:
    librosa = None

try:
    from ultralytics import YOLOWorld
except Exception as e:
    YOLOWorld = None

# ========= v10c 기반 YOLO/업서트 통합 파이프라인 =========
# 파일 경로: /mnt/data/data_gen_v10c_yolo.py 로 저장

CODE_PATH = "/mnt/data/data_gen_v10c_yolo.py"


def save_this_file():
    src = open(sys.argv[0], "r", encoding="utf-8").read()
    with open(CODE_PATH, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"Wrote {CODE_PATH}")


# ---------------- I/O helpers ----------------
def read_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                # skip bad line
                continue
    return out


def write_jsonl_unique(path: str, rows: List[dict], key_fn):
    """Rewrite a jsonl ensuring unique by key_fn (last wins)."""
    uniq = {}
    for r in rows:
        try:
            k = key_fn(r)
            uniq[k] = r
        except Exception:
            continue
    with open(path, "w", encoding="utf-8") as f:
        for r in uniq.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------- 키워드.txt 파서 + LLM 매핑 ----------------
def parse_keywords_txt(txt_path: str) -> Dict[str, Dict[str, List[str]]]:
    """
    파일 형태 예:
    <호텔명 로비>
    1. bright
    2. simple
    3. modern
    <호텔명 라운지>
    ...
    <호텔명 복도>
    ...
    <음악 생성 프롬프트>
    bright, small, simple, pop
    """
    if not os.path.exists(txt_path):
        return {}

    with open(txt_path, "r", encoding="utf-8") as f:
        raw = f.read()

    # 구간 split
    blocks = re.split(r"\n\s*(?=<)", raw)
    result = {}
    for blk in blocks:
        blk = blk.strip()
        if not blk.startswith("<"):
            continue
        m = re.match(r"<([^>]+)>", blk)
        if not m:
            continue
        header = m.group(1).strip()  # e.g., "더 캡슐 로비" or "음악 생성 프롬프트"
        body = blk[m.end():].strip()

        # 호텔명/공간
        if header.endswith(("로비", "라운지", "복도")):
            # 호텔명과 공간 분리
            if header.endswith("로비"):
                hotel = header[:-2].strip()
                space = "lobby"
            elif header.endswith("라운지"):
                hotel = header[:-3].strip()
                space = "lounge"
            else:
                hotel = header[:-2].strip()
                space = "corridor"
            # 리스트 항목 파싱: "1. 키워드" 라인들
            items = []
            for line in body.splitlines():
                line = line.strip()
                if not line:
                    continue
                m2 = re.match(r"^\d+\.\s*(.+)$", line)
                if m2:
                    items.append(m2.group(1).strip())
            result.setdefault(hotel, {}).setdefault(space, []).extend(items)

        elif "음악 생성 프롬프트" in header:
            # 프로젝트 전역 프롬프트 (선택)
            items = []
            for line in body.splitlines():
                line = line.strip().strip(",")
                if not line:
                    continue
                items.extend([t.strip() for t in re.split(r"[,\s]+", line) if t.strip()])
            result.setdefault("_GLOBAL_", {})["prompt"] = items

    return result


# ----- LLM 스키마 매핑 (사용자 제공 함수 내장) -----
def call_llm(keyword_text: str, schema: dict, auto_suggestion: dict):
    import os, json
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    except Exception:
        return None

    sys_prompt = (
        "You are tagging hotel interiors. "
        "Return STRICT JSON using ONLY values from the provided schema. "
        "For single-choice groups choose 1 value (2 at most if unclear). "
        "For multi-label groups choose up to 3 values. "
        "Do not invent new keys or values."
    )
    user_prompt = f"""SCHEMA (allowed values per key):
{json.dumps(schema, ensure_ascii=False)}

RAW KEYWORDS (Korean/English mixed, possibly noisy):
{keyword_text.strip()}

AUTO SUGGESTION (heuristic fallback if you're unsure):
{json.dumps(auto_suggestion, ensure_ascii=False)}

OUTPUT: Strict JSON with EXACT keys = {list(schema.keys())}.
"""

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            top_p=0,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        txt = resp.choices[0].message.content.strip()
    except Exception:
        return None

    # 안전 파싱 + 스키마 검증
    try:
        cand = json.loads(txt)
    except Exception:
        return None  # 파싱 실패 → 규칙기반으로 자동 대체

    # 스키마 준수 강제: 미허용 값/키 제거, 길이 제한
    cleaned = {}
    for k, allowed in schema.items():
        vals = cand.get(k, [])
        if isinstance(vals, str):
            vals = [vals]
        vals = [v for v in vals if v in allowed]
        if k in ["materials", "palette", "geometry", "fixtures"]:  # multi-label
            cleaned[k] = vals[:3]
        else:  # single-choice (최대 2)
            cleaned[k] = vals[:2]
    return cleaned or None


# -------------- 색/밝기 특성 추출 --------------
def load_image_arr(path: str) -> Optional[np.ndarray]:
    try:
        im = Image.open(path).convert("RGB")
        arr = np.asarray(im).astype(np.float32) / 255.0
        return arr
    except Exception:
        return None


def rgb_to_hsv(arr: np.ndarray) -> np.ndarray:
    # arr: HxWx3 (0-1)
    import colorsys
    h, w, _ = arr.shape
    hsv = np.zeros_like(arr)
    flat = arr.reshape(-1, 3)
    for i, (r, g, b) in enumerate(flat):
        hsv_i = colorsys.rgb_to_hsv(float(r), float(g), float(b))
        hsv[i // w, i % w, :] = hsv_i
    return hsv


def compute_phi(arr: np.ndarray) -> dict:
    Y = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)
    hsv = rgb_to_hsv(arr)
    H = hsv[..., 0] * 360.0
    S = hsv[..., 1]
    V = hsv[..., 2]

    NLL = float(np.clip(V.mean(), 0, 1))
    WI = float(np.clip(((arr[..., 0] - arr[..., 2]).mean() + 0.5), 0, 1))  # crude warmth proxy
    SOFT = float(1.0 - np.clip(np.std(V), 0, 1))
    SCI = float(np.clip(np.std(S), 0, 1))
    SR = float((S > 0.5).mean())
    H_dom = float(np.mean(H))
    C_dom = float(np.mean(S) * 100.0)
    # texture complexity (edge density)
    gy, gx = np.gradient(Y)
    TXC = float(np.clip((np.abs(gx) + np.abs(gy)).mean() * 3.0, 0, 1))
    # orientation coherence (line anisotropy)
    theta = np.mod(np.arctan2(gy, gx), np.pi)
    nb = 36
    counts, _ = np.histogram(theta, bins=nb, range=(0, np.pi))
    p = counts / max(1, counts.sum())
    Hent = -np.sum(np.clip(p, 1e-9, 1) * np.log(np.clip(p, 1e-9, 1)))
    ORI_COH = float(np.clip(1.0 - Hent / math.log(nb), 0, 1))

    return dict(NLL=round(NLL, 3), WI=round(WI, 3), SOFT=round(SOFT, 3), SCI=round(SCI, 3),
                SR=round(SR, 3), H_dom=round(H_dom, 1), C_dom=round(C_dom, 1),
                TXC=round(TXC, 3), ORI_COH=round(ORI_COH, 3))


# -------------- 조명 타입 탐지 (가드 강화) --------------
def spectral_peaks(binary: np.ndarray) -> Tuple[float, float, int, int, float, float]:
    # returns sx, sy, kx, ky, per_x, per_y
    px = binary.sum(axis=0).astype(np.float32)
    py = binary.sum(axis=1).astype(np.float32)

    def spec1d(p):
        p = p - p.mean()
        if np.allclose(p, 0):
            return 0.0, 0
        spec = np.abs(np.fft.rfft(p))
        if spec.size <= 3:
            return 0.0, 0
        spec[0] = 0.0
        k = int(np.argmax(spec[1:]) + 1)
        s = float(spec[k] / (np.mean(spec) + 1e-6))
        return s, k

    sx, kx = spec1d(px)
    sy, ky = spec1d(py)
    w = binary.shape[1]
    h = binary.shape[0]
    per_x = (w / max(1, kx)) if kx > 0 else 0.0
    per_y = (h / max(1, ky)) if ky > 0 else 0.0
    return sx, sy, kx, ky, per_x, per_y


def detect_illumination_type(arr: np.ndarray) -> List[str]:
    Y = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    h, w = Y.shape
    scale = min(1.0, 256.0 / max(h, w))
    if scale < 1.0:
        Y = np.asarray(Image.fromarray((Y * 255).astype(np.uint8)).resize(
            (int(w * scale), int(h * scale)), Image.BILINEAR)).astype(np.float32) / 255.0
        h, w = Y.shape

    thr = np.quantile(Y, 0.93)
    B = (Y >= thr).astype(np.float32)
    bright_ratio = float(B.mean())

    sx, sy, kx, ky, per_x, per_y = spectral_peaks(B)
    axis_balance = (min(sx, sy) / (max(sx, sy) + 1e-6)) if (sx > 0 and sy > 0) else 0.0
    gy, gx = np.gradient(Y)
    gmag = np.sqrt(gx * gx + gy * gy) + 1e-6
    theta = np.mod(np.arctan2(gy, gx), np.pi)
    nb = 36
    counts, _ = np.histogram(theta, bins=nb, range=(0, np.pi), weights=gmag)
    if counts.sum() > 0:
        p = counts / counts.sum()
        Hent = -np.sum(np.clip(p, 1e-12, 1) * np.log(np.clip(p, 1e-12, 1)))
        lin_coh = float(np.clip(1.0 - Hent / math.log(nb), 0.0, 1.0))
    else:
        lin_coh = 0.0

    # connected bright cells (~panel count)
    cell = 16
    sh = (h // cell) * cell
    sw = (w // cell) * cell
    Bc = B[:sh, :sw].reshape(sh // cell, cell, sw // cell, cell).sum(axis=(1, 3))
    Bc_norm = Bc / (cell * cell)
    cc_small = int(np.sum(Bc_norm > 0.25))

    # strict gate for downlight_grid
    is_grid = (
        (6 <= per_x <= 40) and (6 <= per_y <= 40) and
        (0.01 <= bright_ratio <= 0.15) and
        (18 <= cc_small <= 180) and
        (lin_coh < 0.28) and
        (axis_balance >= 0.7) and
        (min(sx, sy) >= 2.2)
    )

    scores = {"downlight_grid": 0.0, "spot_track": 0.0, "strip_linear": 0.0,
              "backlit": 0.0, "diffuse": 0.0, "cove_uplight": 0.0, "wallwash": 0.0}

    if is_grid:
        base = min(sx, sy) - 2.2
        scores["downlight_grid"] = base - 0.35 * bright_ratio - 0.20 * lin_coh + 0.01 * cc_small
    # spot/track: elongated bright cell cloud + moderate blob count
    elong = 1.0
    ys, xs = np.where(Bc_norm > 0.25)
    if ys.size > 1:
        pts = np.stack([xs, ys], axis=0).astype(np.float32)
        mu = pts.mean(axis=1, keepdims=True)
        cov = (pts - mu) @ (pts - mu).T / max(1, pts.shape[1] - 1)
        evals, _ = np.linalg.eig(cov)
        evals = np.sort(np.real(evals))
        elong = float((evals[-1] + 1e-6) / (evals[0] + 1e-6))
    scores["spot_track"] = max(0.0, math.log(max(1.0, elong))) * (0.6 + 0.4 * (10 <= cc_small <= 80))

    # strip linear: strong orientation + thin bright ratio
    scores["strip_linear"] = (1.0 * (lin_coh)) + (0.2 if bright_ratio < 0.10 else -0.2)

    # backlit / cove / wallwash via borders
    b = int(max(2, min(h, w) * 0.08))
    border_mask = np.zeros_like(B, dtype=bool)
    border_mask[:b, :] = True; border_mask[-b:, :] = True
    border_mask[:, :b] = True; border_mask[:, -b:] = True
    top_mask = np.zeros_like(B, dtype=bool); top_mask[:b, :] = True
    center_mask = ~border_mask
    border_bright = float((B * border_mask).mean())
    top_bright = float((B * top_mask).mean())
    center_bright = float((B * center_mask).mean())

    scores["backlit"] = max(0.0, (border_bright - center_bright) * 8.0)
    scores["cove_uplight"] = max(0.0, (top_bright - center_bright) * 10.0) - 0.2 * min(sx, sy)

    left_band = float(B[:, : w // 6].mean())
    right_band = float(B[:, -w // 6 :].mean())
    mid_band = float(B[:, w // 3 : 2 * w // 3].mean())
    scores["wallwash"] = max(0.0, (max(left_band, right_band) - mid_band) * 8.0)

    # diffuse: inverse
    scores["diffuse"] = (0.9 if bright_ratio > 0.27 else 0.0) + (0.4 if lin_coh < 0.22 else 0.0) + (0.3 if min(sx, sy) < 1.2 else 0.0)

    # competition guards
    if scores["strip_linear"] > scores["downlight_grid"]:
        scores["downlight_grid"] -= 0.2

    top = sorted(scores.items(), key=lambda x: -x[1])[:2]
    labels = [k for k, v in top if v > 0.5]
    if len(labels) >= 2 and abs(top[0][1] - top[1][1]) < 0.18:
        return ["mixed"] + labels[:2]
    return labels[:1] or ["diffuse"]


# -------------- Hue primary / accents --------------
HUE_NAMES = [
    ("red", 350, 10), ("orange", 10, 35), ("amber", 35, 50),
    ("yellow", 50, 70), ("olive", 70, 85), ("green", 85, 150),
    ("teal", 150, 180), ("cyan", 180, 200), ("blue", 200, 250),
    ("indigo", 250, 275), ("violet", 275, 300), ("magenta", 300, 330), ("pink", 330, 350)
]


def hue_bucketize(h_deg):
    for name, lo, hi in HUE_NAMES:
        if lo < hi and (lo <= h_deg < hi):
            return name
        if lo > hi and (h_deg >= lo or h_deg < hi):  # wrap-around case
            return name
    return "gray"


def extract_primary_and_accents(arr: np.ndarray, k: int = 4) -> Tuple[str, List[str]]:
    hsv = rgb_to_hsv(arr)
    H = (hsv[..., 0] * 360).reshape(-1)
    S = hsv[..., 1].reshape(-1)
    V = hsv[..., 2].reshape(-1)

    # ignore near-gray pixels for accents
    mask = (S > 0.15) & (V > 0.2)
    if mask.sum() < 50:
        return "gray", []

    Hm = H[mask]
    # primary = mode bin
    bins = np.linspace(0, 360, 73)  # 5deg bins
    hist, edges = np.histogram(Hm, bins=bins)
    idx = int(np.argmax(hist))
    center = (edges[idx] + edges[idx + 1]) / 2.0
    primary = hue_bucketize(center)

    # accents = top other bins
    hist[idx] = 0
    tops = hist.argsort()[::-1][:k]
    accents = []
    for t in tops:
        c = (edges[t] + edges[t + 1]) / 2.0
        name = hue_bucketize(c)
        if name != primary and name not in accents:
            accents.append(name)
        if len(accents) >= 3:
            break
    return primary, accents


# -------------- YOLO → 장면 의미 변환 --------------
YOLO_LABELS = [
    "sofa", "armchair", "lounge chair", "dining table", "bar stool",
    "reception desk", "chandelier", "pendant lamp", "floor lamp",
    "potted plant", "carpet", "curtain", "mirror", "art frame"
]


def run_yolo(arr: np.ndarray) -> Optional[dict]:
    if YOLOWorld is None:
        return None
    try:
        model = YOLOWorld("yolov8x-world.pt")  # 가중치가 환경에 없다면 자동 다운로드
        model.set_classes(YOLO_LABELS)
        im = Image.fromarray((arr * 255).astype(np.uint8))
        res = model.predict(source=im, verbose=False)[0]
        H, W = im.size[1], im.size[0]
        total = H * W
        stats = {}
        for b in res.boxes:
            cls_id = int(b.cls[0])
            lbl = YOLO_LABELS[cls_id]
            conf = float(b.conf[0])
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            area = max(0.0, (x2 - x1) * (y2 - y1)) / max(1.0, total)
            d = stats.setdefault(lbl, {"count": 0, "sum_conf": 0.0, "sum_area": 0.0})
            d["count"] += 1
            d["sum_conf"] += conf
            d["sum_area"] += area
        return stats
    except Exception:
        return None


def yolo_scene_semantics(yolo_raw: Optional[dict], img_w: int, img_h: int) -> Tuple[dict, dict]:
    """
    yolo_slots, yolo_trace 반환
    - fixtures/materials/acoustics 외에 order/spatial/ambience/style 힌트 반영
    """
    slots = {"fixtures": [], "materials": [], "acoustics": []}
    trace = {"rules": []}

    if not yolo_raw:
        return slots, trace

    get = lambda k: yolo_raw.get(k, {"count": 0, "sum_area": 0.0, "sum_conf": 0.0})
    area = {k: get(k)["sum_area"] for k in yolo_raw.keys()}
    cnt = {k: get(k)["count"] for k in yolo_raw.keys()}

    # acoustics
    soft_area = area.get("carpet", 0) + area.get("curtain", 0)
    if soft_area > 0.08:
        slots["acoustics"].append("soft_surfaces")
        trace["rules"].append(f"soft_area={soft_area:.3f}>0.08→soft_surfaces")
    elif soft_area < 0.02:
        slots["acoustics"].append("hard_surfaces")
        trace["rules"].append(f"soft_area={soft_area:.3f}<0.02→hard_surfaces")

    # fixtures/materials
    if cnt.get("chandelier", 0) > 0 or cnt.get("pendant lamp", 0) > 0:
        slots["fixtures"].append("chandelier" if cnt.get("chandelier", 0) > 0 else "pendant_globe")
        trace["rules"].append("pendant/chandelier detected")
    if cnt.get("mirror", 0) > 0:
        slots["materials"].append("glass_clear")
        trace["rules"].append("mirror→glass_clear")

    # order via table alignment proxy: 단순히 테이블 개수 많으면 질서 단서
    if cnt.get("dining table", 0) >= 3:
        slots.setdefault("order_hint", []).append("grid_orderly")
        trace["rules"].append("tables>=3→order:grid_orderly")
    # spatial openness via seating+table density
    seat_area = area.get("sofa", 0) + area.get("armchair", 0) + area.get("lounge chair", 0)
    table_area = area.get("dining table", 0)
    occ = seat_area + table_area
    if occ > 0.25:
        slots.setdefault("spatial_hint", []).append("enclosed_cozy")
        trace["rules"].append(f"occ={occ:.2f}>0.25→enclosed_cozy")
    elif occ < 0.08:
        slots.setdefault("spatial_hint", []).append("open_airy")
        trace["rules"].append(f"occ={occ:.2f}<0.08→open_airy")

    # ambience hint: 카펫+조명 적으면 calm, 많으면 lively
    if soft_area > 0.12 and cnt.get("dining table", 0) >= 4:
        slots.setdefault("ambience_hint", []).append("lively_bustling")
        trace["rules"].append("soft_area>0.12 & tables>=4→lively_bustling")
    elif soft_area > 0.05:
        slots.setdefault("ambience_hint", []).append("intimate_cozy")
        trace["rules"].append("soft_area>0.05→intimate_cozy")

    # style hint
    if cnt.get("chandelier", 0) > 0 and area.get("art frame", 0) > 0.01:
        slots.setdefault("style_hint", []).append("art_deco")
        trace["rules"].append("chandelier+art_frame→art_deco")
    if cnt.get("reception desk", 0) > 0 and cnt.get("pendant lamp", 0) == 0:
        slots.setdefault("style_hint", []).append("contemporary_corporate")
        trace["rules"].append("reception desk only→contemporary_corporate")

    return slots, trace


# -------------- 슬롯 병합/추론 --------------
SCHEMA_V10C = {
    "temperature_cct": ["cct_2200_2700", "cct_2700_3300", "cct_3300_4000", "cct_4000_5000", "cct_5000_6500"],
    "illumination_type": ["downlight_grid", "spot_track", "strip_linear", "backlit", "diffuse", "cove_uplight", "wallwash", "mixed"],
    "illumination_level": ["dim", "moderate", "bright"],
    "lighting_contrast": ["low", "medium", "high"],
    "hue_primary": ["red", "orange", "amber", "yellow", "olive", "green", "teal", "cyan", "blue", "indigo", "violet", "magenta", "pink", "white", "gray"],
    "hue_accent": ["red", "orange", "amber", "yellow", "olive", "green", "teal", "cyan", "blue", "indigo", "violet", "magenta", "pink"],
    "gloss_level": ["matte", "satin", "glossy"],
    "ambience": ["calm_relaxed", "intimate_cozy", "lively_bustling", "mysterious", "formal_elegant"],
    "spatial_openness": ["enclosed_cozy", "balanced", "open_airy"],
    "texture_density": ["sparse", "medium", "dense"],
    "style": ["modern_minimal", "modern_luxe", "classic_euro", "classic_kor", "industrial_raw", "midcentury", "art_deco", "zen", "scandinavian", "japandi", "contemporary_corporate", "resort_tropical"],
    "order_composition": ["symmetry", "grid_orderly", "casual", "ornate_decorated"],
    "materials": ["wood_light", "wood_dark", "stone_light", "stone_dark", "metal_chrome", "metal_brass", "glass_clear", "fabric_velvet", "marble_dark", "concrete", "rattan"],
    "palette": ["gray", "white", "beige", "cream", "amber", "navy", "olive", "teal", "blue", "red", "green", "yellow"],
    "geometry": ["vertical_lines", "horizontal_lines", "arch", "coffered_ceiling", "geometric_pattern"],
    "fixtures": ["downlight_recessed", "chandelier", "pendant_globe", "sconce", "floor_lamp"],
    "acoustics": ["soft_surfaces", "hard_surfaces"]
}


def allowed_order_by_star(hotel_id: str) -> List[str]:
    # 호텔명 괄호의 "n성" 파싱
    m = re.search(r"\((\d)성\)", hotel_id)
    star = int(m.group(1)) if m else 3
    base = ["symmetry", "grid_orderly", "casual", "ornate_decorated"]
    return base  # 요구: 각 성급에서 이 4개만 허용. (필터링은 최종 단계에서)


def merge_slots(base: dict, extra: dict, limit_multi=3) -> dict:
    out = {k: list(v) if isinstance(v, list) else ([v] if v else []) for k, v in base.items()}
    for k, v in extra.items():
        if k not in out:
            out[k] = []
        vv = v if isinstance(v, list) else [v]
        for item in vv:
            if item and item not in out[k]:
                out[k].append(item)
    # 길이 제한
    for k, v in out.items():
        if k in ["materials", "palette", "geometry", "fixtures", "hue_accent"]:
            out[k] = v[:limit_multi]
        else:
            out[k] = v[:2]
    return out


# -------------- 이미지 1장 처리 --------------
def process_image(hotel_id: str, space: str, img_path: str, kw_tokens: List[str], llm_on: bool = True) -> Optional[dict]:
    arr = load_image_arr(img_path)
    if arr is None:
        return None
    phi = compute_phi(arr)
    # 기본 슬롯 (휴리스틱)
    illum = detect_illumination_type(arr)
    primary, accents = extract_primary_and_accents(arr)

    slots = {
        "temperature_cct": ["cct_2200_2700" if phi["WI"] > 0.6 else ("cct_2700_3300" if phi["WI"] > 0.45 else "cct_3300_4000")],
        "illumination_type": illum,
        "illumination_level": ["dim" if phi["NLL"] < 0.35 else ("moderate" if phi["NLL"] < 0.65 else "bright")],
        "lighting_contrast": ["high" if phi["TXC"] > 0.25 else ("medium" if phi["TXC"] > 0.12 else "low")],
        "hue_primary": [primary if primary in SCHEMA_V10C["hue_primary"] else "gray"],
        "hue_accent": [a for a in accents if a in SCHEMA_V10C["hue_accent"]],
        "gloss_level": ["glossy" if phi["SR"] > 0.25 else ("satin" if phi["SR"] > 0.1 else "matte")],
        "ambience": ["intimate_cozy" if (phi["WI"] > 0.55 and phi["NLL"] < 0.45 and phi["SOFT"] > 0.6) else "calm_relaxed"],
        "spatial_openness": ["open_airy" if phi["ORI_COH"] < 0.03 and phi["NLL"] > 0.6 else ("balanced" if 0.03 <= phi["ORI_COH"] <= 0.15 else "enclosed_cozy")],
        "texture_density": ["dense" if phi["TXC"] > 0.35 else ("medium" if phi["TXC"] > 0.18 else "sparse")],
        "style": [],
        "order_composition": ["grid_orderly" if phi["ORI_COH"] < 0.05 else "symmetry"],
        "materials": [], "palette": [], "geometry": [], "fixtures": [], "acoustics": []
    }
    # geometry 보강
    if phi["ORI_COH"] > 0.12:
        slots["geometry"].append("vertical_lines")

    # YOLO
    yolo_raw = run_yolo(arr)
    yolo_slots, yolo_trace = yolo_scene_semantics(yolo_raw, arr.shape[1], arr.shape[0])

    # 스타일/팔레트 힌트 반영
    if "art_deco" in yolo_slots.get("style_hint", []):
        slots["style"] = ["art_deco"]
    # reception desk 기반 corporate 힌트
    if "contemporary_corporate" in yolo_slots.get("style_hint", []) and not slots["style"]:
        slots["style"] = ["contemporary_corporate"]

    # 팔레트 보강
    if ("potted plant" in (yolo_raw or {})) and ("olive" not in slots.get("palette", [])):
        slots["palette"].append("olive")

    # fixtures/materials/acoustics 병합
    slots = merge_slots(slots, {k: yolo_slots.get(k, []) for k in ["fixtures", "materials", "acoustics"]})

    # 키워드.txt → LLM 정규화(기존 값이 스키마에 없을 때만 교체)
    if kw_tokens:
        kw_text = ", ".join(kw_tokens)
        # 자동 제안: 현재 슬롯을 seed로
        auto_suggestion = {k: v for k, v in slots.items() if k in SCHEMA_V10C}
        llm_out = call_llm(kw_text, SCHEMA_V10C, auto_suggestion) if llm_on else None
        if llm_out:
            # "기존 값이 스키마에 없으면"만 교체
            for k, v in slots.items():
                allowed = SCHEMA_V10C.get(k, [])
                v_ok = all([(x in allowed) for x in (v if isinstance(v, list) else [v])])
                if not v_ok:
                    slots[k] = llm_out.get(k, v)

    # order_composition 성급 필터
    allowed = set(allowed_order_by_star(hotel_id))
    slots["order_composition"] = [x for x in slots["order_composition"] if x in allowed] or ["grid_orderly"]

    # fixtures 기본 채움
    if "downlight_grid" in slots["illumination_type"] and "downlight_recessed" not in slots["fixtures"]:
        slots["fixtures"].append("downlight_recessed")

    # hue_accents 보장
    if not slots["hue_accent"] and slots["hue_primary"] and slots["hue_primary"][0] != "gray":
        # 대비색 추가
        candidates = ["blue", "teal", "olive", "red", "amber"]
        for c in candidates:
            if c != slots["hue_primary"][0]:
                slots["hue_accent"].append(c)
            if len(slots["hue_accent"]) >= 2:
                break

    img_rec = {
        "hotel_id": hotel_id,
        "image_id": os.path.basename(img_path),
        "path": img_path,
        "spaces": [space],
        "phi": phi,
        "layout_cues": {
            # 간단 요약만 남김 (자세한 값은 illumination에서 계산)
        },
        "slots": slots,
        "yolo_raw": yolo_raw,
        "yolo_slots": {k: yolo_slots.get(k, []) for k in ["fixtures", "materials", "acoustics"]},
        "yolo_trace": yolo_trace,
        "meta": {"schema": "img_v10c_yolo", "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    }
    return img_rec


# -------------- 호텔 세트 집계 --------------
PHI_KEYS = ["NLL", "WI", "SOFT", "SCI", "SR", "H_dom", "C_dom", "TXC", "ORI_COH"]
SINGLE_KEYS = ["temperature_cct", "illumination_type", "illumination_level", "lighting_contrast",
               "hue_primary", "gloss_level", "ambience", "spatial_openness", "texture_density", "style", "order_composition"]
MULTI_KEYS = ["hue_accent", "materials", "palette", "geometry", "fixtures", "acoustics"]


def weighted_vote(values: List[List[str]], weights: List[float], topk=1) -> List[str]:
    from collections import defaultdict
    score = defaultdict(float)
    for vs, w in zip(values, weights):
        for v in vs:
            score[v] += w
    if not score:
        return []
    tops = sorted(score.items(), key=lambda x: -x[1])[:topk]
    return [k for k, _ in tops]


def aggregate_set(hotel_id: str, records: List[dict], weights_map: Dict[str, float], audio_path: Optional[str]) -> dict:
    # agg phi
    w_sum = 0.0
    agg = {k: 0.0 for k in PHI_KEYS}
    for r in records:
        w = weights_map.get(r["spaces"][0], 0.0)
        w_sum += w
        for k in PHI_KEYS:
            agg[k] += w * float(r["phi"].get(k, 0.0))
    if w_sum > 0:
        for k in PHI_KEYS:
            agg[k] = round(agg[k] / w_sum, 3)

    # slots
    set_slots = {}
    for k in SINGLE_KEYS:
        vals = [r["slots"].get(k, []) for r in records]
        set_slots[k] = weighted_vote(vals, [weights_map.get(r["spaces"][0], 0.0) for r in records], topk=1) or []
    for k in MULTI_KEYS:
        vals = [r["slots"].get(k, []) for r in records]
        set_slots[k] = weighted_vote(vals, [weights_map.get(r["spaces"][0], 0.0) for r in records], topk=3)

    # audio features(optional)
    audio = None
    if audio_path and os.path.exists(audio_path) and librosa is not None:
        try:
            y, sr = librosa.load(audio_path, sr=None, mono=True)
            tempo = float(librosa.beat.tempo(y=y, sr=sr, aggregate=None).mean()) if hasattr(librosa.beat, "tempo") else 0.0
            centroid = float(librosa.feature.spectral_centroid(y=y, sr=sr).mean())
            onset_rate = float(librosa.onset.onset_strength(y=y, sr=sr).mean())
            loudness = -20.0  # placeholder
            stereo_w = 0.6  # placeholder
            audio = {
                "path": audio_path,
                "features": {
                    "tempo_bpm": round(tempo, 1),
                    "centroid_hz": round(centroid, 1),
                    "stereo_w": stereo_w,
                    "loudness_lufs": loudness,
                    "onset_rate": round(onset_rate, 3),
                    "duration_s": 0.0
                },
                "blend": {"alpha_img": 0.7, "alpha_aud": 0.3},
                "tag_changes": {}
            }
        except Exception:
            audio = None

    set_rec = {
        "hotel_id": hotel_id,
        "weights": {"lobby": weights_map.get("lobby", 0.0), "lounge": weights_map.get("lounge", 0.0), "corridor": weights_map.get("corridor", 0.0)},
        "set_slots": set_slots,
        "agg_phi": agg,
        "global_plan": {
            "length_s": 90,
            "bpm": int(80 + 40 * (1 - agg.get("NLL", 0.5))),
            "dynamics_lufs": round(-16.0 - 6.0 * agg.get("TXC", 0.2), 1),
            "centroid_target_hz": int(1000 + 1500 * (agg.get("WI", 0.5))),
            "stereo_width": round(0.5 + 0.3 * (1 - agg.get("ORI_COH", 0.2)), 2),
            "rhythm_density": round(0.3 + 0.5 * agg.get("TXC", 0.2), 2)
        },
        "eq_presets": {"HS_db": -5.0, "HS_fc": 10000, "LS_db": 1.5, "HPF": 60},
        "prompt": "",
        "user_prompt": "hotel, contemporary jazz, medium tempo",
        "audio": audio,
        "meta": {"schema": "set_v10c_audio", "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    }
    # prompt compose
    style = set_rec["set_slots"].get("style", ["modern_minimal"])[0] if set_rec["set_slots"].get("style") else "modern_minimal"
    ambience = set_rec["set_slots"].get("ambience", ["calm_relaxed"])[0] if set_rec["set_slots"].get("ambience") else "calm_relaxed"
    cct = set_rec["set_slots"].get("temperature_cct", ["cct_2700_3300"])[0]
    accents = set_rec["set_slots"].get("hue_accent", [])
    mats = ", ".join(set_rec["set_slots"].get("materials", [])[:2])
    set_rec["prompt"] = f"{style} {ambience}, CCT {cct.split('_')[1]}_{cct.split('_')[2]}, accents:{' + '.join(accents)}; {mats}; ~{set_rec['global_plan']['bpm']} BPM, cohesive lounge track."

    return set_rec


# -------------- 메인: 디렉터리 순회 → images/sets 업서트 --------------
def main(root: str, images_jsonl: str, sets_jsonl: str, keywords_path: Optional[str] = None, rewrite: bool = True):
    # 기존 jsonl 로딩
    img_rows = read_jsonl(images_jsonl)
    set_rows = read_jsonl(sets_jsonl)
    img_map = {(r.get("hotel_id"), r.get("image_id")): r for r in img_rows}
    set_map = {r.get("hotel_id"): r for r in set_rows}

    # 키워드 파싱
    kw = parse_keywords_txt(keywords_path) if keywords_path else {}

    hotels = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    for hotel in hotels:
        hotel_dir = os.path.join(root, hotel)
        # 이미지 수집
        imgs = []
        space_map = {"로비": "lobby", "라운지": "lounge", "복도": "corridor"}
        for fn in os.listdir(hotel_dir):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                # 공간 추정: 파일명에 한글 키워드 포함 시
                space = None
                for ko, sp in space_map.items():
                    if ko in fn:
                        space = sp
                        break
                if not space:
                    # fallback: 라운지로
                    space = "lounge"
                imgs.append((space, os.path.join(hotel_dir, fn)))

        recs = []
        for space, path in imgs:
            tokens = kw.get(hotel, {}).get(space, [])
            rec = process_image(hotel, space, path, tokens, llm_on=True)
            if rec:
                img_map[(hotel, os.path.basename(path))] = rec
                recs.append(rec)

        # 집계
        weights = {"lobby": 0.4, "lounge": 0.2, "corridor": 0.4}
        # 실재 이미지 없는 공간 가중치는 0으로
        present_spaces = set([r["spaces"][0] for r in recs])
        for sp in list(weights.keys()):
            if sp not in present_spaces:
                weights[sp] = 0.0

        # 오디오 경로(있으면)
        audio_path = None
        for fn in os.listdir(hotel_dir):
            if fn.lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg")):
                audio_path = os.path.join(hotel_dir, fn)
                break

        set_map[hotel] = aggregate_set(hotel, recs, weights, audio_path)

    # 파일 재작성(업서트)
    write_jsonl_unique(images_jsonl, list(img_map.values()), key_fn=lambda r: (r.get("hotel_id"), r.get("image_id")))
    write_jsonl_unique(sets_jsonl, list(set_map.values()), key_fn=lambda r: r.get("hotel_id"))


if __name__ == "__main__":
    # 예시 실행 파라미터
    # python data_gen_v10c_yolo.py --root ./data --images_jsonl images.jsonl --sets_jsonl sets.jsonl --keywords 키워드.txt
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=False, default="./data")
    parser.add_argument("--images_jsonl", type=str, required=False, default="images.jsonl")
    parser.add_argument("--sets_jsonl", type=str, required=False, default="sets.jsonl")
    parser.add_argument("--keywords", type=str, required=False, default="키워드.txt")
    parser.add_argument("--rewrite", action="store_true")
    args = parser.parse_args()

    try:
        main(args.root, args.images_jsonl, args.sets_jsonl, args.keywords, rewrite=args.rewrite)
        save_this_file()
    except Exception as e:
        traceback.print_exc()
        save_this_file()