# eval_plan_metrics.py (redo + beat-times reuse + outlier guard)
import os, sys, json, argparse, math, random, csv
from collections import defaultdict
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import librosa
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

# ------------------ IO helpers ------------------
def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                yield json.loads(ln)

def ensure_dir(p): 
    if p: os.makedirs(p, exist_ok=True)

def _probe_audio_path_fast(img_path: Optional[str], override_audio: Optional[str],
                           mirror_from: Optional[str], mirror_to: Optional[str]) -> Optional[str]:
    if override_audio:
        return override_audio if os.path.isfile(override_audio) else None
    if not img_path or not os.path.isfile(img_path):
        return None
    stem = os.path.splitext(os.path.basename(img_path))[0]
    if mirror_from and mirror_to and img_path.startswith(mirror_from):
        rel = os.path.relpath(os.path.dirname(img_path), mirror_from)
        cand = os.path.join(mirror_to, rel, stem + ".wav")
    else:
        cand = os.path.join(os.path.dirname(img_path), stem + ".wav")
    return cand if os.path.isfile(cand) else None

def frames_dir_for(img_path: str, args) -> Optional[str]:
    if not img_path: return None
    img_dir = os.path.dirname(img_path)
    stem = os.path.splitext(os.path.basename(img_path))[0]
    if args.mirror_out_from and args.mirror_out_to and img_dir.startswith(args.mirror_out_from):
        rel = os.path.relpath(img_dir, args.mirror_out_from)
        dest_dir = os.path.join(args.mirror_out_to, rel)
    else:
        if not args.out_dir: return None
        dest_dir = args.out_dir
    return os.path.join(dest_dir, f"_{stem}_frames")

def load_sched_traj(frames_dir: str) -> Tuple[Optional[Dict[str,Any]], Optional[Dict[str,Any]]]:
    if not frames_dir: return None, None
    sp = os.path.join(frames_dir, "_schedule.json")
    tp = os.path.join(frames_dir, "_traj.json")
    if not (os.path.isfile(sp) and os.path.isfile(tp)):
        return None, None
    with open(sp, "r", encoding="utf-8") as f: sched = json.load(f)
    with open(tp, "r", encoding="utf-8") as f: traj  = json.load(f)
    return sched, traj

def get_category_from_path(img_path: str) -> str:
    d1 = os.path.dirname(img_path)
    base = os.path.basename(d1)              # e.g., "outdoor" or "church_indoor" or "airfield"
    if base in ("indoor", "outdoor"):
        parent = os.path.basename(os.path.dirname(d1))
        return f"{parent}_{base}"
    if len(base) <= 2 and base.isalpha():
        return os.path.basename(os.path.dirname(d1))
    return base

# ------------------ Metrics core ------------------
def _motion_energy_from_traj(tx, ty, th, sc, alpha=0.25, beta=140.0):
    d = lambda x: np.abs(np.diff(x, prepend=x[0]))
    e = d(tx) + d(ty) + alpha*d(th) + beta*np.abs(d(sc))
    return e.astype(np.float32)

def _pick_peaks(e, fps, bpm, thr_q=0.75, min_sep_s=None, win_s=0.08):
    if min_sep_s is None:
        min_sep_s = 60.0 / max(2.0, bpm if bpm and bpm>0 else 120.0)
    w = max(3, int(round(win_s*fps)))
    k = np.ones(w, np.float32)/max(1.0, w)
    es = np.convolve(e, k, mode="same")
    thr = float(np.quantile(es, thr_q))
    cand = np.where((es > thr) & (es > np.roll(es,1)) & (es >= np.roll(es,-1)))[0]
    min_sep = int(round(min_sep_s*fps))
    picks, last = [], -10**9
    for i in cand:
        if i - last >= min_sep:
            picks.append(i); last = i
    return np.asarray(picks, dtype=int), es, thr

def _beats_from_audio(aud_path):
    y, sr = librosa.load(aud_path, sr=None, mono=True)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo_est, beats = librosa.beat.beat_track(y=y, sr=sr, onset_envelope=onset_env, units="time")
    return float(tempo_est), beats.astype(np.float32)

def compute_mbs_f1(beats_sec, tx, ty, th, sc, fps, bpm, tol_policy="relative", tol_sec=0.05, rel_frac=0.1,
                   thr_q=0.75) -> Tuple[float,float,float,int,int,float]:
    ehat = _motion_energy_from_traj(tx, ty, th, sc)
    pred_idx, _, _ = _pick_peaks(ehat, fps=fps, bpm=bpm, thr_q=thr_q)
    pred_sec = pred_idx.astype(np.float32)/float(fps)

    if tol_policy == "absolute":
        tol = float(tol_sec)
    else:
        tol = float(rel_frac) * 60.0 / max(1e-6, bpm if bpm and bpm>0 else 120.0)

    used = np.zeros(len(beats_sec), dtype=bool)
    tp = 0
    for p in pred_sec:
        if len(beats_sec)==0: break
        j = int(np.argmin(np.abs(beats_sec - p)))
        if (not used[j]) and abs(beats_sec[j] - p) <= tol:
            used[j] = True; tp += 1
    P = tp / max(1, len(pred_sec))
    R = tp / max(1, len(beats_sec))
    F1 = 0.0 if (P+R)==0 else (2*P*R)/(P+R)
    return float(P), float(R), float(F1), int(len(beats_sec)), int(len(pred_sec)), float(tol)

def compute_amc_rho(aev: np.ndarray, tx, ty, th, sc) -> float:
    ehat = _motion_energy_from_traj(tx, ty, th, sc)
    if len(aev) != len(ehat):
        L = min(len(aev), len(ehat))
        aev = aev[:L]; ehat = ehat[:L]
    r, _ = spearmanr(aev, ehat)
    if not np.isfinite(r): r = 0.0
    return float(r)

# ------------------ Debug plot ------------------
def save_debug_plot(out_png, t, ehat, beats_sec, pred_sec, tol):
    ensure_dir(os.path.dirname(out_png))
    plt.figure(figsize=(10,3.2))
    plt.plot(t, ehat/ (np.max(ehat)+1e-9), label="Ê(t) norm")
    if len(beats_sec): plt.vlines(beats_sec, 0, 1, alpha=0.25, label="beats")
    if len(pred_sec):  plt.vlines(pred_sec,  0, 1, alpha=0.25, colors='r', label="peaks")
    plt.title(f"Ê(t), beats vs peaks  (tol={tol:.3f}s)")
    plt.legend(); plt.tight_layout(); plt.savefig(out_png, dpi=140); plt.close()

# ------------------ Eval one (with redo) ------------------
def eval_one_record(rec, args) -> Optional[Dict[str, Any]]:
    img_path = rec.get("path")
    if not img_path or not os.path.isfile(img_path):
        return None
    aud_path = _probe_audio_path_fast(img_path, args.audio, args.mirror_from, args.mirror_to)
    if not aud_path or not os.path.isfile(aud_path):
        return None

    fdir = frames_dir_for(img_path, args)
    sched, traj = load_sched_traj(fdir)
    if sched is None or traj is None:
        return None

    meta = sched.get("meta", {})
    saved_beats = meta.get("beat_times", [])
    fps = int(meta.get("fps", args.fps))
    bpm_meta = float(meta.get("tempo_est", 0.0))

    # curves
    aev = np.array([it["aev"] for it in sched["items"]], dtype=np.float32)
    tx  = np.array(traj["tx"], dtype=np.float32)
    ty  = np.array(traj["ty"], dtype=np.float32)
    th  = np.array(traj["theta"], dtype=np.float32)
    sc  = np.array(traj["scale"], dtype=np.float32)
    t   = np.arange(len(tx), dtype=np.float32)/max(1.0, float(fps))

    # ---------- primary pass (use saved beats if available)
    if saved_beats:
        beats_sec = np.array(saved_beats, dtype=np.float32)
        bpm_used  = bpm_meta if bpm_meta>0 else (60.0/np.median(np.diff(beats_sec)) if len(beats_sec)>1 else 120.0)
        src = "saved"
    else:
        bpm_used, beats_sec = _beats_from_audio(aud_path)
        src = "librosa"

    P, R, F1, nb, npk, tol = compute_mbs_f1(
        beats_sec, tx, ty, th, sc, fps=fps, bpm=bpm_used,
        tol_policy=args.tol_policy, tol_sec=args.tol_sec, rel_frac=args.rel_tol_frac,
        thr_q=args.mbs_thr_q
    )
    rho = compute_amc_rho(aev, tx, ty, th, sc)

    row = {
        "path": img_path,
        "category": get_category_from_path(img_path),
        "P": P, "R": R, "F1": F1, "AMC_rho": rho,
        "fps": fps, "bpm": float(bpm_used), "beats_n": nb, "peaks_n": npk,
        "beat_src": src, "tol_s": tol
    }

    # ---------- outlier/suspect?
    def is_suspect(r):
        if r["beats_n"] < args.min_beats or r["peaks_n"] < args.min_peaks:
            return True
        if r["F1"] >= args.suspect_f1_hi or r["F1"] <= args.suspect_f1_lo:
            return True
        return False

    if not args.redo_on_suspect or not is_suspect(row):
        return row

    # ---------- redo #1: relax peaks / switch tol policy
    P1, R1, F11, nb1, npk1, tol1 = compute_mbs_f1(
        beats_sec, tx, ty, th, sc, fps=fps, bpm=bpm_used,
        tol_policy=("absolute" if args.tol_policy=="relative" else "relative"),
        tol_sec=args.redo_tol_sec, rel_frac=args.redo_rel_frac,
        thr_q=args.mbs_thr_q_alt
    )
    row1 = dict(row, P=P1, R=R1, F1=F11, beats_n=nb1, peaks_n=npk1, tol_s=tol1,
                beat_src=src, redo_stage="tuned")

    if not is_suspect(row1):
        return row1

    # ---------- redo #2: recompute beats from audio if primary was "saved"
    if src == "saved":
        bpm2, beats2 = _beats_from_audio(aud_path)
        P2, R2, F12, nb2, npk2, tol2 = compute_mbs_f1(
            beats2, tx, ty, th, sc, fps=fps, bpm=bpm2,
            tol_policy="absolute", tol_sec=args.redo_tol_sec, rel_frac=args.redo_rel_frac,
            thr_q=args.mbs_thr_q_alt
        )
        row2 = dict(row1, P=P2, R=R2, F1=F12, beats_n=nb2, peaks_n=npk2,
                    bpm=float(bpm2), beat_src="librosa", tol_s=tol2, redo_stage="rebeat")
        # debug plot
        try:
            ehat = _motion_energy_from_traj(tx, ty, th, sc)
            pred_idx, _, _ = _pick_peaks(ehat, fps=fps, bpm=bpm2, thr_q=args.mbs_thr_q_alt)
            pred_sec = pred_idx.astype(np.float32)/float(fps)
            dbg = os.path.join(args.plot_dir, "debug", os.path.splitext(os.path.basename(img_path))[0] + "_dbg.png")
            save_debug_plot(dbg, t, ehat, beats2, pred_sec, tol2)
        except Exception:
            pass
        if not is_suspect(row2):
            return row2
        row2["flag"] = "suspect"
        return row2

    # src was librosa already → mark & dump debug
    try:
        ehat = _motion_energy_from_traj(tx, ty, th, sc)
        pred_idx, _, _ = _pick_peaks(ehat, fps=fps, bpm=bpm_used, thr_q=args.mbs_thr_q_alt)
        pred_sec = pred_idx.astype(np.float32)/float(fps)
        dbg = os.path.join(args.plot_dir, "debug", os.path.splitext(os.path.basename(img_path))[0] + "_dbg.png")
        save_debug_plot(dbg, t, ehat, beats_sec, pred_sec, row1["tol_s"])
    except Exception:
        pass
    row1["flag"] = "suspect"
    return row1

# ------------------ Aggregation & Plot ------------------
def group_by_category(rows: List[Dict[str,Any]], key: str, drop_flags=True) -> Dict[str, List[float]]:
    g = defaultdict(list)
    for r in rows:
        if drop_flags and r.get("flag") == "suspect": 
            continue
        if key in r and np.isfinite(r[key]):
            g[r["category"]].append(float(r[key]))
    return g

def topk_plus_others_bar(metric_name: str, cat2vals: Dict[str, List[float]], topk: int, out_png: str):
    stats = []
    for c, v in cat2vals.items():
        if len(v)==0: continue
        stats.append((c, float(np.mean(v))))
    if not stats:
        print(f"[WARN] no data for {metric_name}")
        return
    stats.sort(key=lambda x: x[1], reverse=True)
    top = stats[:topk]
    others = stats[topk:]
    bars = top + ([("Others", float(np.mean([m for _, m in others])))] if others else [])
    labels = [c for c,_ in bars]
    values = [m for _,m in bars]

    plt.figure(figsize=(max(8, 0.6*len(labels)+3), 4.5))
    xs = np.arange(len(labels))
    plt.bar(xs, values)
    plt.xticks(xs, labels, rotation=45, ha="right")
    plt.ylabel(metric_name)
    plt.title(f"{metric_name}: Top-{topk} + Others")
    plt.tight_layout()
    ensure_dir(os.path.dirname(out_png))
    plt.savefig(out_png, dpi=140)
    plt.close()

# ------------------ selection per directory ------------------
def select_recs_per_dir(recs: List[Dict[str,Any]], args) -> List[Dict[str,Any]]:
    buckets: Dict[str, List[Dict[str,Any]]] = {}
    for rec in recs:
        p = rec.get("path")
        if not p or not os.path.isfile(p): 
            continue
        aud = _probe_audio_path_fast(p, args.audio, args.mirror_from, args.mirror_to)
        if aud is None:
            continue
        d = os.path.dirname(p)
        buckets.setdefault(d, []).append(rec)

    rng = random.Random(getattr(args, "seed", 123))
    selected: List[Dict[str,Any]] = []
    for d, lst in buckets.items():
        lst = sorted(lst, key=lambda r: r.get("path") or "")
        if args.per_dir_policy == "random":
            rng.shuffle(lst)
        take = lst[: max(0, int(args.max_per_dir))]
        if not take:
            continue
        print(f"[INFO] dir={d} -> pick {len(take)} / {len(lst)}")
        selected.extend(take)
    return selected

# ------------------ Main ------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--audio", default=None)
    ap.add_argument("--mirror_from", default=r"D:\music\place_365\data_256")
    ap.add_argument("--mirror_to",   default=r"D:\music\place_365\audio_5s")
    ap.add_argument("--mirror_out_from", default=r"D:\music\place_365\data_256")
    ap.add_argument("--mirror_out_to",   default=r"D:\music\place_365\music_video")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--fps", type=int, default=10)

    # selection
    ap.add_argument("--max_per_dir", type=int, default=10)
    ap.add_argument("--per_dir_policy", choices=["first","random"], default="first")
    ap.add_argument("--seed", type=int, default=123)

    # tolerance & peaks
    ap.add_argument("--tol_policy", choices=["relative","absolute"], default="relative")
    ap.add_argument("--tol_sec", type=float, default=0.05)
    ap.add_argument("--rel_tol_frac", type=float, default=0.10)
    ap.add_argument("--mbs_thr_q", type=float, default=0.75)
    ap.add_argument("--mbs_thr_q_alt", type=float, default=0.65)
    ap.add_argument("--redo_tol_sec", type=float, default=0.07)
    ap.add_argument("--redo_rel_frac", type=float, default=0.12)

    # suspect thresholds
    ap.add_argument("--min_beats", type=int, default=4)
    ap.add_argument("--min_peaks", type=int, default=4)
    ap.add_argument("--suspect_f1_hi", type=float, default=0.99)
    ap.add_argument("--suspect_f1_lo", type=float, default=0.02)
    ap.add_argument("--redo_on_suspect", action="store_true")

    # plotting / output
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--plot_dir", default="./eval_plots")
    ap.add_argument("--csv_out",  default="./eval_plots/metrics_plan.csv")

    args = ap.parse_args()

    recs = [r for r in read_jsonl(args.control)]
    todo = select_recs_per_dir(recs, args)
    if not todo:
        print("[INFO] nothing to evaluate"); return

    rows = []
    for r in todo:
        try:
            out = eval_one_record(r, args)
            if out: rows.append(out)
        except Exception as e:
            print(f"[ERR] {r.get('path')}: {e}")

    if not rows:
        print("[INFO] no rows evaluated"); return

    # save CSV
    ensure_dir(os.path.dirname(args.csv_out))
    fieldnames = ["path","category","P","R","F1","AMC_rho","fps","bpm","beats_n","peaks_n","beat_src","tol_s","flag","redo_stage"]
    with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows: w.writerow(r)
    print(f"[OK] saved: {args.csv_out}  ({len(rows)} items)")

    # per-category TopK+Others bars (suspect 제외)
    for metric in ["F1", "AMC_rho"]:
        cat2vals = group_by_category(rows, key=metric, drop_flags=False)
        out_png = os.path.join(args.plot_dir, f"{metric}_top{args.topk}_plus_others.png")
        topk_plus_others_bar(metric, cat2vals, args.topk, out_png)
        print(f"[OK] plot: {out_png}")

if __name__ == "__main__":
    main()