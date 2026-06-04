import argparse, json, os, re

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            yield json.loads(line)

def save_jsonl(path, recs):
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False)+"\n")

def load_io_map(io_path):
    # IO_places365.txt 줄 형식: "/a/airfield 2"
    m={}
    with open(io_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln=ln.strip()
            if not ln or ln.startswith("#"): continue
            try:
                lab, val = ln.rsplit(" ", 1)
                val = val.strip()
                if val in ("2","outdoor","o"): m[lab]=1  # outdoor=1
                else: m[lab]=0                           # indoor=0
            except Exception:
                continue
    return m

LIVELY_PAT = [
    r"amusement_park", r"bazaar/outdoor", r"market/outdoor", r"street",
    r"stadium", r"soccer_field", r"football_field", r"plaza", r"arena",
    r"concert", r"pub/indoor", r"discotheque", r"amphitheater", r"parade",
]
CALM_PAT = [
    r"library/indoor", r"bedroom", r"museum/indoor", r"church/indoor",
    r"forest", r"beach", r"pond", r"zen_garden", r"art_gallery",
]

def any_match(label, patterns):
    return any(re.search(p, label) for p in patterns)

def shares_from_topk(scene_topk, io_map, k=5):
    # 입력 예: [{"idx":235,"label":"/m/movie_theater/indoor","prob":0.41}, ...]
    top = scene_topk[:k]
    s = sum(float(r.get("prob", 0.0)) for r in top) or 1.0
    top = [(r["label"], float(r.get("prob",0.0))/s) for r in top]

    lively_share = sum(p for lab,p in top if any_match(lab, LIVELY_PAT))
    calm_share   = sum(p for lab,p in top if any_match(lab, CALM_PAT))
    # outdoor 비율: io_map 우선, 없으면 라벨에 '/outdoor' 포함 여부 사용
    out_share=0.0
    for lab,p in top:
        if io_map:
            v = io_map.get(lab, None)
            if v is not None: out_share += p if v==1 else 0.0
        else:
            out_share += p if "/outdoor" in lab else 0.0
    return lively_share, calm_share, out_share

def energy_bias(scene_topk, k=5):
    # 간단한 prior: lively→0.75, calm→0.35, 기타→0.5
    top = scene_topk[:k]
    s = sum(float(r.get("prob",0.0)) for r in top) or 1.0
    num=0.0
    for r in top:
        lab=r["label"]; p=float(r.get("prob",0.0))/s
        if any_match(lab, LIVELY_PAT): v=0.75
        elif any_match(lab, CALM_PAT): v=0.35
        else: v=0.50
        num += p*v
    # [-0.2,+0.2] 범위로 센터링
    return max(-0.2, min(0.2, (num-0.5)*0.4/0.5))

def rhythm_bias(scene_topk, k=5):
    # lively는 리듬↑, calm은 리듬↓
    top = scene_topk[:k]
    s = sum(float(r.get("prob",0.0)) for r in top) or 1.0
    score=0.0
    for r in top:
        lab=r["label"]; p=float(r.get("prob",0.0))/s
        if any_match(lab, LIVELY_PAT): score += p*+1.0
        elif any_match(lab, CALM_PAT): score += p*-1.0
    # [-1,+1] → [-1,+1] 그대로
    return max(-1.0, min(1.0, score))

def clip01(x): return 0.0 if x<0 else 1.0 if x>1 else x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default = r'./images_demo.jsonl')
    ap.add_argument("--control", default= r'D:\music\control_sheet2.jsonl')
    ap.add_argument("--io_map", default=r"D:\music\place_365\IO_places365.txt")
    ap.add_argument("--out", default=r"./control_sheet3.jsonl")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    io_map = load_io_map(args.io_map) if args.io_map and os.path.isfile(args.io_map) else None

    # images.jsonl -> path -> scene_topk
    img_topk = {}
    for rec in load_jsonl(args.images):
        path = rec.get("path")
        if not path: continue
        img_topk[path] = rec.get("scene_topk") or []

    out_recs=[]
    for rec in load_jsonl(args.control):
        path = rec.get("path")
        if not path or path not in img_topk:
            out_recs.append(rec); continue

        topk = img_topk[path]
        lively_share, calm_share, out_share = shares_from_topk(topk, io_map, k=args.k)
        e_bias = energy_bias(topk, k=args.k)        # [-0.2, +0.2]
        r_bias = rhythm_bias(topk, k=args.k)        # [-1, +1]

        music = rec.setdefault("music", {})
        slots = rec.setdefault("slots", {})

        # energy 조정
        base_e = float(music.get("energy", 0.5))
        music["energy"] = clip01(base_e + e_bias)

        # rhythm_density 조정 (1..5)
        base_r = int(music.get("rhythm_density", 3))
        delta  = int(round(r_bias * 1.0))  # -1,0,1
        music["rhythm_density"] = int(max(1, min(5, base_r + delta)))

        # ambience 보정: lively 비중이 충분히 높으면 lively_energetic로 승격
        amb = (slots.get("ambience") or ["calm_relaxed"])[0]
        if lively_share >= 0.55:
            slots["ambience"] = ["lively_energetic"]
        else:
            slots["ambience"] = [amb] if isinstance(amb, str) else amb

        # reverb_room 보정
        # outdoor 비율이 높으면 hall, 실내 쪽이면 기존 규칙 유지
        rev = music.get("reverb_room", "room")
        if out_share >= 0.60:
            music["reverb_room"] = "hall"
        elif out_share <= 0.40:
            # 실내 성격이 강하면 room/studio 중 하나로 수렴 (밝기 기준)
            bright = float(music.get("brightness", 0.5))
            music["reverb_room"] = "room" if bright >= 0.5 else "studio"
        else:
            music["reverb_room"] = rev  # 애매하면 유지

        out_recs.append(rec)

    save_jsonl(args.out, out_recs)
    print(f"[OK] wrote {args.out} (from {args.control})")

if __name__ == "__main__":
    main()