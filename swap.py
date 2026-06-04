# apply_io_map_to_control.py
import os, sys, json, argparse

def load_categories(name_file):
    name2idx = {}
    with open(name_file, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s: continue
            a, b = s.split()
            idx = int(b)
            label = os.path.basename(a.strip("/")).lower()
            name2idx[label] = idx
    return name2idx

def load_io_map(io_file, name2idx):
    """IO_places365.txt: '/a/xxx 1|2|indoor|outdoor' → idx→0(indoor)/1(outdoor)"""
    idx2io = {}
    with open(io_file, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip().lower()
            if not s: continue
            parts = s.split()
            if len(parts) < 2: continue
            label = os.path.basename(parts[0].strip("/")).lower()
            tok = parts[-1]
            if tok in ("indoor","i","1","0"):
                v = 0
                if tok == "0": v = 0
                elif tok == "1": v = 0
            elif tok in ("outdoor","o","2"):
                v = 1
            else:
                try:
                    vv = int(tok)
                    v = 1 if vv == 2 else 0
                except:
                    v = 0
            if label in name2idx:
                idx2io[name2idx[label]] = v
    return idx2io  # dict: idx -> 0/1

def decide_io_from_topk(scene_topk, idx2io, topk_use=None):
    """top-k 확률 합산으로 indoor/outdoor 확률 산출. 없으면 top-1로 결정."""
    if not scene_topk:
        return {"indoor_prob": None, "outdoor_prob": None, "label": None}

    if topk_use is None:
        topk_use = len(scene_topk)

    total = 0.0
    pin = 0.0
    pout = 0.0
    for r in scene_topk[:topk_use]:
        idx = r.get("idx")
        prob = float(r.get("prob", 0.0))
        if idx is None:
            # 라벨만 있는 경우
            lbl = (r.get("label") or "").lower()
            # idx가 없으면 확률 합산은 포기하고 top-1 결정만 수행
            idx = None
        if isinstance(idx, int) and idx in idx2io:
            if prob <= 0.0:
                prob = 0.0
            total += prob
            if idx2io[idx] == 1:
                pout += prob
            else:
                pin += prob

    if total > 0:
        p_in = float(pin / total)
        p_out = float(pout / total)
        lab = "outdoor" if p_out > p_in else "indoor"
        return {"indoor_prob": p_in, "outdoor_prob": p_out, "label": lab}

    # 확률이 없거나 0이면 top-1의 idx로만 결정
    top = scene_topk[0]
    idx = top.get("idx")
    if isinstance(idx, int) and idx in idx2io:
        lab = "outdoor" if idx2io[idx] == 1 else "indoor"
        return {"indoor_prob": None, "outdoor_prob": None, "label": lab}
    return {"indoor_prob": None, "outdoor_prob": None, "label": None}

def fix_reverb(rec):
    io_lab = ((rec.get("indoor_outdoor") or {}).get("label") or "").lower()
    slots = rec.get("slots") or {}
    openness = (slots.get("spatial_openness") or ["balanced"])[0]
    nll = float((rec.get("phi") or {}).get("NLL", 0.5))
    rev = "hall" if (io_lab == "outdoor" or openness == "open_airy") else ("room" if nll >= 0.5 else "studio")
    rec.setdefault("music", {})["reverb_room"] = rev

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", default=r'D:\music\places365\categories_places365.txt')      # categories_places365.txt
    ap.add_argument("--io", default=r'D:\music\places365\IO_places365.txt')              # IO_places365.txt
    ap.add_argument("--inp", default='./control_sheet.jsonl')             # control_sheet.jsonl
    ap.add_argument("--out", default='./control_sheet2.jsonl')             # output jsonl
    ap.add_argument("--topk", type=int, default=5)      # 확률 합산에 사용할 k
    ap.add_argument("--fix-reverb", action="store_true")
    args = ap.parse_args()

    name2idx = load_categories(args.categories)
    idx2io = load_io_map(args.io, name2idx)

    n_in = n_out = n_unk = 0
    with open(args.inp, "r", encoding="utf-8") as fr, open(args.out, "w", encoding="utf-8") as fw:
        for line in fr:
            if not line.strip():
                fw.write(line); continue
            rec = json.loads(line)
            topk = rec.get("scene_topk") or []
            io_obj = decide_io_from_topk(topk, idx2io, topk_use=args.topk)
            rec["indoor_outdoor"] = io_obj
            if args.fix_reverb:
                fix_reverb(rec)
            fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
            lab = (io_obj.get("label") or "")
            if lab == "indoor": n_in += 1
            elif lab == "outdoor": n_out += 1
            else: n_unk += 1

    print(f"[DONE] {args.out}  indoor={n_in} outdoor={n_out} unknown={n_unk}")

if __name__ == "__main__":
    main()
