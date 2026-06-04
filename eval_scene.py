# eval_scene_accuracy.py
import os, json, argparse
from collections import Counter

def load_gt_from_path(p, name2idx):
    for seg in reversed(os.path.normpath(p).split(os.sep)):
        s = seg.strip().lower()
        if s in name2idx: return name2idx[s]
    for seg in reversed(p.split('#')):
        s = seg.strip().lower()
        if s in name2idx: return name2idx[s]
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_jsonl", type=str, default="./images.jsonl")
    ap.add_argument("--categories", type=str, required=True)  # categories_places365.txt
    args = ap.parse_args()

    # name2idx
    name2idx={}
    with open(args.categories,"r",encoding="utf-8") as f:
        for line in f:
            s=line.strip()
            if not s: continue
            a,b=s.split()
            name=os.path.basename(a.strip('/')).lower()
            name2idx[name]=int(b)

    n=0; top1=0; top5=0
    miss=Counter()
    with open(args.images_jsonl,"r",encoding="utf-8") as fr:
        for line in fr:
            r = json.loads(line)
            if "scene_topk" not in r: continue
            gt = load_gt_from_path(r.get("path",""), name2idx)
            if gt is None: continue
            idxs = [int(x["idx"]) for x in r["scene_topk"]]
            if len(idxs)==0: continue
            n+=1
            if idxs[0]==gt: top1+=1
            if gt in idxs: top5+=1
            if idxs[0]!=gt:
                miss[(idxs[0], gt)]+=1
    if n==0:
        print("no GT inferred."); return
    print(f"Samples: {n}")
    print(f"Top1: {top1/n:.3f}  Top5: {top5/n:.3f}")
    print("Common confusions (pred→gt):")
    for (p,g),c in miss.most_common(10):
        print(f"  {p}->{g}: {c}")

if __name__=="__main__":
    main()
