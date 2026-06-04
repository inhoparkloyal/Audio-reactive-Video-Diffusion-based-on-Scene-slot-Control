# gpt_eval_pack.py
import os, csv, argparse, random, math
from typing import List, Tuple
import numpy as np
import cv2
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# ---------------- commons ----------------
def ensure_dir(p): os.makedirs(p, exist_ok=True)

def get_category_from_path(p: str) -> str:
    d1 = os.path.dirname(p)
    base = os.path.basename(d1)
    if base in ("indoor","outdoor"):
        parent = os.path.basename(os.path.dirname(d1))
        return f"{parent}_{base}"
    if len(base) <= 2 and base.isalpha():
        return os.path.basename(os.path.dirname(d1))
    return base

def scan_pairs(videos_root: str, audio_root: str) -> List[Tuple[str,str,str]]:
    pairs = []
    for root, _, files in os.walk(videos_root):
        for fn in files:
            if not fn.lower().endswith(".mp4"): continue
            vpath = os.path.join(root, fn)
            rel   = os.path.relpath(vpath, videos_root)
            apath = os.path.join(audio_root, os.path.dirname(rel), os.path.splitext(fn)[0] + ".wav")
            if os.path.isfile(apath):
                pairs.append((vpath, apath, get_category_from_path(vpath)))
    return pairs

# ---------------- manifest ----------------
def cmd_manifest(args):
    pairs = scan_pairs(args.videos_root, args.audio_root)
    if not pairs:
        print("[ERR] no (video,audio) pairs found"); return
    rng = random.Random(args.seed)
    if len(pairs) > args.n:
        pairs = rng.sample(pairs, args.n)
        print(f"[INFO] sampled {args.n} from {len(scan_pairs(args.videos_root, args.audio_root))}")
    else:
        print(f"[INFO] only {len(pairs)} pairs available; using all")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id","video","audio","category"])
        for v,a,c in pairs:
            rid = os.path.splitext(os.path.relpath(v, args.videos_root))[0].replace("\\","/")
            w.writerow([rid, v, a, c])
    print(f"[OK] wrote manifest: {args.out}")

# ---------------- bundles ----------------
def save_mel_png(audio_path: str, out_png: str, sr_target=None, n_mels=128, hop_length=512):
    y, sr = librosa.load(audio_path, sr=sr_target, mono=True)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length, power=2.0)
    Sdb = librosa.power_to_db(S + 1e-9)
    plt.figure(figsize=(6,3), dpi=150)
    plt.axis("off")
    plt.imshow(Sdb, aspect="auto", origin="lower")
    plt.tight_layout(pad=0)
    ensure_dir(os.path.dirname(out_png))
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0)
    plt.close()

def extract_frames_1fps(video_path: str, out_dir: str, num=5, start_offset=0.5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): raise RuntimeError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = frames / fps if fps > 0 else 0
    times = [min(dur-1e-3, start_offset + i*1.0) for i in range(num)]
    paths = []
    for i, t in enumerate(times):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t)*1000.0)
        ok, frame = cap.read()
        if not ok:
            # fallback: read next available
            ok, frame = cap.read()
            if not ok: break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        p = os.path.join(out_dir, f"f{i:02d}.png")
        im.save(p, quality=95)
        paths.append(p)
    cap.release()
    return paths

def cmd_bundles(args):
    # read manifest
    rows = []
    with open(args.manifest_csv, "r", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd: rows.append(r)
    if not rows:
        print("[ERR] empty manifest"); return

    out_index = []
    for r in rows:
        rid, vpath, apath, cat = r["id"], r["video"], r["audio"], r.get("category","")
        bdir = os.path.join(args.out_root, rid)
        ensure_dir(bdir)
        # 1) mel
        mel_png = os.path.join(bdir, "mel.png")
        try:
            save_mel_png(apath, mel_png, sr_target=args.mel_sr, n_mels=args.mel_bins)
        except Exception as e:
            print(f"[WARN] mel failed {rid}: {e}"); continue
        # 2) frames
        try:
            fps_paths = extract_frames_1fps(vpath, bdir, num=args.num_frames, start_offset=args.start_offset)
        except Exception as e:
            print(f"[WARN] frames failed {rid}: {e}"); continue
        if len(fps_paths) < args.num_frames:
            print(f"[WARN] insufficient frames ({len(fps_paths)}) {rid}")
        # record
        out_index.append({
            "id": rid,
            "category": cat,
            "mel": mel_png.replace("\\","/"),
            **{f"f{i}": (fps_paths[i].replace("\\","/") if i < len(fps_paths) else "") for i in range(args.num_frames)}
        })

    # write bundle index CSV
    ensure_dir(args.out_root)
    idx_csv = os.path.join(args.out_root, args.index_name)
    with open(idx_csv, "w", newline="", encoding="utf-8") as f:
        cols = ["id","category","mel"] + [f"f{i}" for i in range(args.num_frames)]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for row in out_index: w.writerow(row)
    print(f"[OK] wrote bundle index: {idx_csv}")
    print(f"[OK] bundles root: {args.out_root}")

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description="GPT scoring prep: manifest + image bundles")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_m = sub.add_parser("manifest", help="scan and sample random N pairs")
    ap_m.add_argument("--videos_root", default=r"D:\music\place_365\music_video")
    ap_m.add_argument("--audio_root", default=r"D:\music\place_365\audio_5s")
    ap_m.add_argument("--n", type=int, default=100)
    ap_m.add_argument("--seed", type=int, default=123)
    ap_m.add_argument("--out", default="gpt_random100_manifest.csv")
    ap_m.set_defaults(func=cmd_manifest)

    ap_b = sub.add_parser("bundles", help="build mel + 1fps frame bundles from a manifest CSV")
    ap_b.add_argument("--manifest_csv", required=True)
    ap_b.add_argument("--out_root", default="gpt_bundles_random100")
    ap_b.add_argument("--num_frames", type=int, default=5)     # 5s → 5장
    ap_b.add_argument("--start_offset", type=float, default=0.5)
    ap_b.add_argument("--mel_sr", type=int, default=None)      # None=원본 sr
    ap_b.add_argument("--mel_bins", type=int, default=128)
    ap_b.add_argument("--index_name", default="bundle_index.csv")
    ap_b.set_defaults(func=cmd_bundles)

    args = ap.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()