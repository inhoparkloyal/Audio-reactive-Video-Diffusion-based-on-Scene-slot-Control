import os, json, argparse, collections
import numpy as np

try:
    import pandas as pd
    _HAS_PANDAS = True
except Exception:
    _HAS_PANDAS = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_jsonl(path):
    recs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            try:
                recs.append(json.loads(line))
            except Exception:
                pass
    return recs

def to_map(recs):
    m = {}
    for r in recs:
        p = r.get("path")
        if not p: continue
        m[p] = r
    return m

def get_music(r):
    return r.get("music") or {}

def get_slots(r):
    return r.get("slots") or {}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    B = to_map(load_jsonl(args.before))
    A = to_map(load_jsonl(args.after))
    common = sorted(set(B.keys()) & set(A.keys()))
    if not common:
        raise SystemExit("No overlapping paths between before/after")

    rows = []
    reverb_trans = collections.Counter()
    amb_trans    = collections.Counter()
    rhythm_before_counts = collections.Counter()
    rhythm_after_counts  = collections.Counter()

    for p in common:
        rb = B[p]; ra = A[p]
        mb, ma = get_music(rb), get_music(ra)
        sb, sa = get_slots(rb), get_slots(ra)

        eb = float(mb.get("energy", np.nan))
        ea = float(ma.get("energy", np.nan))
        rbef = int(mb.get("rhythm_density", -1))
        raft = int(ma.get("rhythm_density", -1))
        rbb = mb.get("reverb_room", None)
        raa = ma.get("reverb_room", None)

        ab = (sb.get("ambience") or [None])[0]
        aa = (sa.get("ambience") or [None])[0]

        rows.append({
            "path": p,
            "energy_before": eb, "energy_after": ea,
            "delta_energy": (ea - eb) if (not np.isnan(eb) and not np.isnan(ea)) else np.nan,
            "rhythm_before": rbef, "rhythm_after": raft,
            "delta_rhythm": (raft - rbef) if (rbef!=-1 and raft!=-1) else np.nan,
            "reverb_before": rbb, "reverb_after": raa,
            "ambience_before": ab, "ambience_after": aa
        })

        if rbb is not None and raa is not None:
            reverb_trans[(str(rbb), str(raa))] += 1
        if ab is not None and aa is not None:
            amb_trans[(str(ab), str(aa))] += 1
        if rbef != -1:
            rhythm_before_counts[rbef] += 1
        if raft != -1:
            rhythm_after_counts[raft]  += 1

    # DataFrame and CSV
    if _HAS_PANDAS:
        import pandas as pd
        df = pd.DataFrame(rows)
        csv_path = os.path.join(args.out, "topk_compare.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"[OK] CSV -> {csv_path}")
        # summary
        summ = {
            "n": len(df),
            "energy_mean_delta": float(np.nanmean(df["delta_energy"])),
            "energy_abs_mean_delta": float(np.nanmean(np.abs(df["delta_energy"]))),
            "rhythm_mean_delta": float(np.nanmean(df["delta_rhythm"])),
            "rhythm_abs_mean_delta": float(np.nanmean(np.abs(df["delta_rhythm"])))
        }
        with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summ, f, ensure_ascii=False, indent=2)
        print(f"[OK] summary -> {os.path.join(args.out, 'summary.json')}")
    else:
        print("[WARN] pandas missing. CSV summary skipped.")

    # Plots
    # 1) Scatter energy before vs after
    eb = np.array([r["energy_before"] for r in rows], dtype=float)
    ea = np.array([r["energy_after"]  for r in rows], dtype=float)
    m = ~np.isnan(eb) & ~np.isnan(ea)
    if np.any(m):
        plt.figure()
        plt.scatter(eb[m], ea[m], s=8)
        mn = float(np.nanmin([eb[m].min(), ea[m].min()]))
        mx = float(np.nanmax([eb[m].max(), ea[m].max()]))
        plt.plot([mn, mx], [mn, mx])
        plt.xlabel("Energy (before)")
        plt.ylabel("Energy (after)")
        plt.title("Energy: before vs after")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "scatter_energy_before_after.png"), dpi=150)
        plt.close()

    # 2) Histogram of delta energy
    de = np.array([r["delta_energy"] for r in rows], dtype=float)
    de = de[~np.isnan(de)]
    if len(de) > 0:
        plt.figure()
        plt.hist(de, bins=30)
        plt.xlabel("Delta Energy (after - before)")
        plt.ylabel("Count")
        plt.title("Delta Energy Distribution")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "hist_delta_energy.png"), dpi=150)
        plt.close()

    # 3) Rhythm counts before
    if rhythm_before_counts:
        ks = sorted(rhythm_before_counts.keys())
        vs = [rhythm_before_counts[k] for k in ks]
        plt.figure()
        plt.bar([str(k) for k in ks], vs)
        plt.xlabel("Rhythm Density (before)")
        plt.ylabel("Count")
        plt.title("Rhythm Density Counts (before)")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "bar_rhythm_before.png"), dpi=150)
        plt.close()

    # 4) Rhythm counts after
    if rhythm_after_counts:
        ks = sorted(rhythm_after_counts.keys())
        vs = [rhythm_after_counts[k] for k in ks]
        plt.figure()
        plt.bar([str(k) for k in ks], vs)
        plt.xlabel("Rhythm Density (after)")
        plt.ylabel("Count")
        plt.title("Rhythm Density Counts (after)")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "bar_rhythm_after.png"), dpi=150)
        plt.close()

    # 5) Reverb transitions bar (one bar per "src->dst")
    if reverb_trans:
        labels = [f"{a}->{b}" for (a,b),_ in reverb_trans.items()]
        values = [c for _,c in reverb_trans.items()]
        plt.figure()
        plt.bar(labels, values)
        plt.xlabel("Reverb transition")
        plt.ylabel("Count")
        plt.title("Reverb transitions (before -> after)")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "bar_reverb_transitions.png"), dpi=150)
        plt.close()

    # 6) Ambience transitions bar
    if amb_trans:
        labels = [f"{a}->{b}" for (a,b),_ in amb_trans.items()]
        values = [c for _,c in amb_trans.items()]
        plt.figure()
        plt.bar(labels, values)
        plt.xlabel("Ambience transition")
        plt.ylabel("Count")
        plt.title("Ambience transitions (before -> after)")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "bar_ambience_transitions.png"), dpi=150)
        plt.close()

    print("[OK] figures written:")
    for fn in ["scatter_energy_before_after.png", "hist_delta_energy.png",
               "bar_rhythm_before.png", "bar_rhythm_after.png",
               "bar_reverb_transitions.png", "bar_ambience_transitions.png"]:
        fp = os.path.join(args.out, fn)
        if os.path.isfile(fp):
            print("  -", fp)

if __name__ == "__main__":
    main()