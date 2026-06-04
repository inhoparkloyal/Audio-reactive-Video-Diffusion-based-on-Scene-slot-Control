import os, json, argparse, math, sys, random
from collections import defaultdict, Counter
import numpy as np
import cv2
import librosa

# ---------- IO ----------
def read_json_or_jsonl(path):
    if path.endswith(".jsonl"):
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    out.append(json.loads(ln))
        return out
    else:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        # allow {"clips":[...]} or [...]:
        return obj.get("clips", obj) if isinstance(obj, dict) else obj

def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# ---------- Simple helpers ----------
def moving_avg(x, win):
    if win <= 1: return x.astype(np.float32)
    k = np.ones(win, np.float32) / float(win)
    return np.convolve(x.astype(np.float32), k, mode="same")

def local_peaks(x, min_distance=2, threshold=None):
    # x: 1D np.array
    n = len(x)
    if n < 3: return np.array([], dtype=int)
    if threshold is None:
        threshold = np.quantile(x, 0.70)
    peaks = []
    last_idx = -min_distance
    for i in range(1, n-1):
        if x[i] >= threshold and x[i] > x[i-1] and x[i] >= x[i+1]:
            if i - last_idx >= min_distance:
                peaks.append(i)
                last_idx = i
    return np.array(peaks, dtype=int)

def spearmanr_np(a, b):
    # no scipy; average-rank tie handling
    def rank_avg(v):
        idx = np.argsort(v, kind="mergesort")
        ranks = np.empty_like(idx, dtype=np.float32)
        i = 0
        while i < len(v):
            j = i
            while j+1 < len(v) and v[idx[j+1]] == v[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            ranks[idx[i:j+1]] = avg
            i = j + 1
        return ranks
    ra = rank_avg(np.asarray(a))
    rb = rank_avg(np.asarray(b))
    ra = (ra - ra.mean()) / (ra.std()+1e-9)
    rb = (rb - rb.mean()) / (rb.std()+1e-9)
    return float(np.clip(np.mean(ra*rb), -1.0, 1.0))

# ---------- Audio features (AEV) ----------
def _norm01(z):
    a, b = np.percentile(z, [5,95])
    return np.clip((z - a) / (b - a + 1e-9), 0, 1).astype(np.float32)

def compute_aev_curve(y, sr, fps_v, n_frames_v):
    # light-weight AEV proxy using HPSS + onset boost (aligned with renderer logic)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_t = librosa.times_like(onset_env, sr=sr)
    y_h, y_p = librosa.effects.hpss(y)
    mel_h = librosa.feature.melspectrogram(y=y_h, sr=sr, n_mels=64)
    mel_p = librosa.feature.melspectrogram(y=y_p, sr=sr, n_mels=64)
    e_h = librosa.power_to_db(mel_h+1e-9).mean(0)
    e_p = librosa.power_to_db(mel_p+1e-9).mean(0)
    eh = _norm01(e_h); ep = _norm01(e_p); onset_n = _norm01(onset_env)
    t_mel = librosa.frames_to_time(np.arange(len(eh)), sr=sr)
    e = 0.55*eh + 0.45*ep
    onset_boost_curve = np.interp(t_mel, onset_t, onset_n, left=0, right=0)
    e = np.clip(e + 0.15*onset_boost_curve, 0, 1)
    times = np.arange(n_frames_v)/float(fps_v)
    aev = np.interp(times, t_mel, e, left=e[0], right=e[-1])
    return aev.astype(np.float32)

def beats_from_audio(audio_path):
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    try:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, onset_envelope=onset_env, units="time")
    except TypeError:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, onset_envelope=onset_env, units="time")
    bpm = float(tempo)
    return y, sr, np.asarray(beats, dtype=np.float32), bpm

# ---------- Motion from video ----------
def flow_motion_energy(video_path, flow_resize=512, use_absdiff=False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = 1.0
    if flow_resize and max(w,h) > flow_resize:
        scale = flow_resize / float(max(w,h))
    prev = None
    E = []
    ok, frame = cap.read()
    while ok:
        if scale != 1.0:
            frame_s = cv2.resize(frame, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
        else:
            frame_s = frame
        gray = cv2.cvtColor(frame_s, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            if use_absdiff:
                diff = cv2.absdiff(gray, prev)
                e = float(np.mean(diff))
            else:
                flow = cv2.calcOpticalFlowFarneback(prev, gray, None,
                                                    pyr_scale=0.5, levels=3, winsize=15,
                                                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
                mag = np.sqrt(flow[...,0]**2 + flow[...,1]**2)
                e = float(np.mean(mag))
            E.append(e)
        prev = gray
        ok, frame = cap.read()
    cap.release()
    E = np.asarray(E, dtype=np.float32)
    # align to frame count (E is N-1)
    t = np.arange(len(E)) / fps
    return E, t, fps

# ---------- Metrics ----------
def metric_mbs_f1(beat_times, motion_peaks_t, bpm, delta_factor=0.10):
    # greedily match beats to nearest motion peaks within Δ
    delta = delta_factor * (60.0 / max(1e-6, bpm))
    i = j = 0
    TP = 0
    beat_times = np.asarray(beat_times, dtype=np.float32)
    motion_peaks_t = np.asarray(motion_peaks_t, dtype=np.float32)
    while i < len(beat_times) and j < len(motion_peaks_t):
        dt = motion_peaks_t[j] - beat_times[i]
        if abs(dt) <= delta:
            TP += 1; i += 1; j += 1
        elif motion_peaks_t[j] < beat_times[i] - delta:
            j += 1
        else:
            i += 1
    FP = len(motion_peaks_t) - TP
    FN = len(beat_times) - TP
    prec = TP / max(1, TP+FP)
    rec  = TP / max(1, TP+FN)
    f1   = 2*prec*rec / max(1e-9, (prec+rec))
    return float(prec), float(rec), float(f1)

def metric_amc_spearman(aev, E):
    # resample E to len(aev) if lengths differ
    if len(E) < 2 or len(aev) < 2: return float("nan")
    if len(E) != len(aev):
        idx = np.linspace(0, len(E)-1, num=len(aev)).astype(np.float32)
        E_rs = np.interp(idx, np.arange(len(E)).astype(np.float32), E)
    else:
        E_rs = E
    return spearmanr_np(aev, E_rs)

def metric_flk(E, fps, hp_win_sec=0.5):
    if len(E) < 3: return float("nan")
    win = max(1, int(fps*hp_win_sec))
    lp = moving_avg(E, win)
    hp = E - lp
    num = float(np.var(hp))
    den = float(np.var(E) + 1e-9)
    return num/den

# ---------- GPT Bradley–Terry ----------
def load_pairs(path):
    raw = read_json_or_jsonl(path)
    pairs = []
    for r in raw:
        if "winner" in r and "loser" in r:
            w, l = r["winner"], r["loser"]
        elif "winner" in r and "pair" in r and isinstance(r["pair"], (list,tuple)) and len(r["pair"])==2:
            w = r["winner"]; l = r["pair"][0] if r["pair"][1]==w else r["pair"][1]
        else:
            continue
        pairs.append((str(w), str(l)))
    return pairs

def bradley_terry(pairs, iters=200, eps=1e-8):
    # players
    players = sorted(list(set([p for ab in pairs for p in ab])))
    idx = {p:i for i,p in enumerate(players)}
    n = len(players)
    # counts
    W = np.zeros((n,n), dtype=np.float64)  # wins i over j
    for w,l in pairs:
        W[idx[w], idx[l]] += 1.0
    # MM updates (Zermelo)
    s = np.ones(n, dtype=np.float64)  # strengths
    for _ in range(iters):
        s_old = s.copy()
        for i in range(n):
            denom = 0.0
            for j in range(n):
                if i==j: continue
                nij = W[i,j] + W[j,i]
                if nij > 0:
                    denom += nij / (s[i] + s[j])
            s[i] = (W[i,:].sum()) / max(denom, eps)
        s /= s.mean()  # scale
        if np.max(np.abs(s - s_old)) < 1e-6:
            break
    return {players[i]: float(s[i]) for i in range(n)}

# ---------- Aggregation / Plot ----------
def aggregate_by_category(rows, metrics):
    agg = {m: defaultdict(list) for m in metrics}
    for r in rows:
        cat = r.get("category")
        if not cat: continue
        for m in metrics:
            v = r.get(m)
            if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
                continue
            agg[m][cat].append(float(v))
    return {m: {k: float(np.mean(v)) for k,v in d.items()} for m,d in agg.items()}

METRIC_DIR = {"MBS_F1":"up", "AMC_rho":"up", "FLK":"down", "GPT_BT_score":"up"}

def topk_plus_others(serie: dict, topk: int, direction: str):
    items = list(serie.items())
    items.sort(key=lambda x: x[1], reverse=(direction=="up"))
    top = items[:topk]
    rest = items[topk:]
    if rest:
        others_mean = float(np.mean([v for _,v in rest]))
        top.append(("Others", others_mean))
    return top

def plot_topk(agg_mean, out_dir, topk=20):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    os.makedirs(out_dir, exist_ok=True)
    for m, serie in agg_mean.items():
        if not serie: continue
        items = topk_plus_others(serie, topk, METRIC_DIR.get(m,"up"))
        names = [k for k,_ in items]
        vals  = [v for _,v in items]
        colors = [None]*(len(items)-1) + ["#888888"]
        figsize = (max(8, 0.5*len(items)), 5)
        plt.figure(figsize=figsize)
        bars = plt.bar(names, vals, color=colors)
        plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=45)
        arrow = "↑" if METRIC_DIR.get(m)=="up" else "↓"
        plt.ylabel(f"{m} ({arrow})")
        plt.title(f"{m} — Top {min(topk, len(serie))} + Others (K={len(serie)})")
        legend_handles = [
            Patch(facecolor=bars[0].get_facecolor(), label="Top-K categories"),
            Patch(facecolor="#888888", label="Others (mean)")
        ]
        plt.legend(handles=legend_handles, loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{m}_top{topk}_others.png"), dpi=160)
        plt.close()

# ---------- Main evaluation ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="dataset json/jsonl with items {video,audio,category}")
    ap.add_argument("--gpt_pairs", default=None, help="JSON/JSONL pairwise comparisons for GPT BT score")
    ap.add_argument("--out", required=True, help="output eval_results.json")
    ap.add_argument("--max_per_category", type=int, default=10, help="max clips per category")
    ap.add_argument("--flow_resize", type=int, default=512, help="max side for flow calc")
    ap.add_argument("--use_absdiff", action="store_true", help="use absdiff instead of Farneback (faster, rough)")
    ap.add_argument("--peak_q", type=float, default=0.70, help="motion peak quantile threshold base")
    ap.add_argument("--peak_min_dist", type=int, default=2, help="min distance in frames between peaks")
    ap.add_argument("--delta_factor", type=float, default=0.10, help="beat tolerance as 0.1*60/BPM")
    ap.add_argument("--flk_hp_win", type=float, default=0.5, help="FLK high-pass window (sec)")
    ap.add_argument("--plot_topk", action="store_true")
    ap.add_argument("--topk", type=int, default=20)
    args = ap.parse_args()

    items = read_json_or_jsonl(args.list)

    # sample per category
    by_cat = defaultdict(list)
    for it in items:
        cat = it.get("category","unknown")
        by_cat[cat].append(it)
    sampled = []
    for cat, arr in by_cat.items():
        if args.max_per_category > 0 and len(arr) > args.max_per_category:
            random.shuffle(arr)
            arr = arr[:args.max_per_category]
        sampled.extend(arr)

    rows = []
    for it in sampled:
        vpath = it.get("video"); apath = it.get("audio"); cat = it.get("category","unknown")
        if not vpath or not apath or (not os.path.isfile(vpath)) or (not os.path.isfile(apath)):
            print(f"[SKIP] missing file(s): {vpath} | {apath}")
            continue
        try:
            # motion
            E, t_v, fps_v = flow_motion_energy(vpath, flow_resize=args.flow_resize, use_absdiff=args.use_absdiff)
            if len(E) < 3:
                print(f"[WARN] too few frames: {vpath}")
                continue
            # beats + bpm
            y, sr, beats_t, bpm = beats_from_audio(apath)
            # MBS-F1
            # motion peaks
            thr = np.quantile(E, args.peak_q)
            peaks_idx = local_peaks(E, min_distance=args.peak_min_dist, threshold=thr)
            peaks_t = t_v[peaks_idx] if len(peaks_idx)>0 else np.array([], np.float32)
            prec, rec, f1 = metric_mbs_f1(beats_t, peaks_t, bpm, delta_factor=args.delta_factor)
            # AMC-ρ
            aev = compute_aev_curve(y, sr, fps_v, len(E))
            rho = metric_amc_spearman(aev, E)
            # FLK
            flk = metric_flk(E, fps_v, hp_win_sec=args.flk_hp_win)
            rows.append({
                "video": vpath, "audio": apath, "category": cat,
                "MBS_prec": prec, "MBS_rec": rec, "MBS_F1": f1,
                "AMC_rho": rho, "FLK": flk,
                "bpm": bpm, "n_frames": int(len(E)+1)
            })
        except Exception as e:
            print(f"[ERR] {vpath}: {e}")

    result = {
        "clips": rows,
        "aggregate": {
            "MBS_F1_mean": float(np.nanmean([r["MBS_F1"] for r in rows])) if rows else None,
            "AMC_rho_mean": float(np.nanmean([r["AMC_rho"] for r in rows])) if rows else None,
            "FLK_mean": float(np.nanmean([r["FLK"] for r in rows])) if rows else None,
            "N": len(rows)
        },
        "params": {
            "max_per_category": args.max_per_category,
            "flow_resize": args.flow_resize,
            "use_absdiff": bool(args.use_absdiff),
            "peak_q": args.peak_q,
            "peak_min_dist": args.peak_min_dist,
            "delta_factor": args.delta_factor,
            "flk_hp_win": args.flk_hp_win
        }
    }

    # GPT Bradley–Terry score (optional)
    if args.gpt_pairs and os.path.isfile(args.gpt_pairs):
        pairs = load_pairs(args.gpt_pairs)
        if pairs:
            bt = bradley_terry(pairs)
            result["gpt_bt_scores"] = bt
            # if two methods (ours vs baseline), also write difference
            if len(bt) == 2:
                names = list(bt.keys())
                result["gpt_bt_diff"] = {f"{names[0]}-{names[1]}": float(bt[names[0]]-bt[names[1]])}
        else:
            result["gpt_bt_scores"] = {}

    # category aggregates (for plotting)
    metrics = ["MBS_F1","AMC_rho","FLK"]
    agg_by_cat = aggregate_by_category(rows, metrics)
    result["by_category_mean"] = agg_by_cat

    write_json(result, args.out)
    print(f"[OK] saved {args.out}")

    if args.plot_topk:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "category_topk")
        # include GPT if provided as per-category? (not available per-cat from pairs) -> skip
        plot_topk(agg_by_cat, out_dir, topk=args.topk)
        print(f"[OK] plots -> {out_dir}")

if __name__ == "__main__":
    main()