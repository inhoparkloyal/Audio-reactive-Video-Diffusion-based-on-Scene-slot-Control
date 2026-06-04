# gpt_av_eval.py
import os, json, base64, re, time, argparse, math
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------- Prompt (0–100, 5pt steps) ----------
def build_prompt_ko(id_str: str, category: str, frame_times: list[float]) -> str:
    ts = ", ".join([f"{t:.1f}s" for t in frame_times])
    return f"""
다음은 동일한 5초 구간을 나타내는 6장 이미지입니다:
(1) 멜 스펙트로그램(5s 전체), (2~6) 비디오 정지프레임: {ts} (1초 간격, 총 5장).
멜의 온셋/강세/프레이즈 변화와 각 프레임의 카메라·콘텐츠 모션을 비교해
오디오-비디오 동기 품질과 깜빡임 위험을 평가하세요.

평가 규칙(정수 0–100, 5점 단위):
- av_sync_score: 0=전무, 25=낮음, 50=보통, 75=좋음, 100=완벽. 프레임 변화가 멜의 리듬·구조와 맞으면 높게.
- flicker_likelihood: 0=없음, 25=약함, 50=보통, 75=높음, 100=심함. 프레임 간 불연속·깜빡임 징후가 크면 높게.

출력(JSON, 한글, 추가 텍스트 금지):
{{
  "id": "{id_str}",
  "category": "{category}",
  "av_sync_score": 0..100의 5배수 정수,
  "flicker_likelihood": 0..100의 5배수 정수,
  "rationale_ko": "한 문장 근거"
}}
""".strip()

# ---------- Utils ----------
def encode_image_to_datauri(path: str) -> str:
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    ext = os.path.splitext(path)[1].lower().replace(".", "")
    if ext not in {"jpg","jpeg","png","webp"}: ext = "png"
    return f"data:image/{ext};base64,{b64}"

def _post_chat_images(model: str, api_key: str, prompt_text: str, image_paths, max_tokens=300, temperature=0.0):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    content = [{"type":"text","text": prompt_text}]
    for p in image_paths:
        content.append({"type":"image_url","image_url":{"url": encode_image_to_datauri(p)}})
    payload = {"model": model, "messages": [{"role":"user","content": content}],
               "max_tokens": max_tokens, "temperature": temperature}
    r = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI API error {r.status_code}: {r.text[:500]}")
    return r.json()["choices"][0]["message"]["content"]

def _force_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m: raise ValueError("no JSON block found")
    return json.loads(m.group(0))

def _round5_0_100(x) -> int:
    try:
        v = float(x)
    except Exception:
        return 0
    v = max(0.0, min(100.0, v))
    return int(round(v/5.0)*5)

# ---------- Scoring + Summary + Plots ----------
def run_score_and_report(bundle_index_csv: str, api_key: str, out_dir: str,
                         model="gpt-4o-mini", num_frames=5, start_offset=0.5,
                         sleep_sec=0.4, out_csv="gpt_scores_random100.csv",
                         topk=10):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(bundle_index_csv)
    rows = df.to_dict("records")

    results = []
    for r in rows:
        rid = r["id"]; cat = r.get("category","")
        mel = r["mel"]; frames = [r.get(f"f{i}","") for i in range(num_frames)]
        if not (os.path.isfile(mel) and all(os.path.isfile(f) for f in frames if f)):
            print(f"[WARN] skip missing: {rid}"); continue
        times = [start_offset + i*1.0 for i in range(num_frames)]
        prompt = build_prompt_ko(rid, cat, times)
        try:
            txt = _post_chat_images(model, api_key, prompt, [mel]+frames, max_tokens=400, temperature=0.0)
            js = _force_json(txt)
            # 강제 라운딩/클리핑(0–100, 5점 단위)
            js["av_sync_score"]       = _round5_0_100(js.get("av_sync_score", 0))
            js["flicker_likelihood"]  = _round5_0_100(js.get("flicker_likelihood", 0))
            js["id"] = rid; js["category"] = cat; js["model"] = model
            js["mel"] = mel
            for i, fp in enumerate(frames): js[f"f{i}"] = fp
            results.append(js)
        except Exception as e:
            with open(os.path.join(out_dir, f"{rid.replace('/','_')}_err.txt"), "w", encoding="utf-8") as f:
                f.write(str(e))
            print(f"[ERR] {rid}: {e}")
        time.sleep(sleep_sec)

    if not results:
        print("[INFO] no results"); return

    cols = ["id","category","av_sync_score","flicker_likelihood","rationale_ko","model","mel"] + [f"f{i}" for i in range(num_frames)]
    score_csv = os.path.join(out_dir, out_csv)
    pd.DataFrame(results)[cols].to_csv(score_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] wrote scores: {score_csv}")

    # ===== 요약/그래프 (composite 제거) =====
    df_sc = pd.DataFrame(results)
    # Global summary
    gsum = pd.DataFrame({
        "metric":["av_sync_score","flicker_likelihood"],
        "mean":[df_sc["av_sync_score"].mean(), df_sc["flicker_likelihood"].mean()],
        "std":[df_sc["av_sync_score"].std(ddof=1), df_sc["flicker_likelihood"].std(ddof=1)],
        "n":[len(df_sc)]*2
    })
    gsum_path = os.path.join(out_dir, "GPT-Global-Summary.csv")
    gsum.to_csv(gsum_path, index=False, encoding="utf-8-sig")

    # Global plot
    plt.figure(figsize=(5.5,4))
    xs = np.arange(2)
    means = [gsum.loc[gsum['metric']=="av_sync_score","mean"].values[0],
             100.0 - gsum.loc[gsum['metric']=="flicker_likelihood","mean"].values[0]]  # 품질=100-깜빡임
    plt.bar(xs, means)
    plt.xticks(xs, ["AV Sync (mean)","Flicker Quality (100 - mean)"])
    plt.ylim(0,100); plt.ylabel("Score (0–100)")
    plt.title("GPT-Global-Summary")
    plt.tight_layout()
    gplot_path = os.path.join(out_dir, "GPT-Global-Summary.png")
    plt.savefig(gplot_path, dpi=150); plt.close()

    # Category Top-10 + Others
    cat = df_sc.groupby("category").agg(
        AV_sync_mean=("av_sync_score","mean"),
        Flicker_quality_mean=("flicker_likelihood", lambda s: 100.0 - s.mean())
    ).sort_values("AV_sync_mean", ascending=False)

    top = cat.head(topk)
    others = cat.iloc[topk:].mean().to_frame().T if len(cat) > topk else pd.DataFrame()
    if not others.empty: others.index = ["Others"]
    bar_df = pd.concat([top, others])
    bar_csv = os.path.join(out_dir, f"GPT-Category-Top{topk}+Others.csv")
    bar_df.to_csv(bar_csv, encoding="utf-8-sig")

    # Category plot
    plt.figure(figsize=(max(10, 0.8*len(bar_df)), 4.2))
    labels = bar_df.index.tolist()
    x = np.arange(len(labels)); w = 0.38
    plt.bar(x - w/2, bar_df["AV_sync_mean"].values, width=w, label="AV Sync (mean)")
    plt.bar(x + w/2, bar_df["Flicker_quality_mean"].values, width=w, label="Flicker Quality (mean)")
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylim(0,100); plt.ylabel("Score (0–100)"); plt.title(f"GPT-Category-Top{topk}+Others")
    plt.legend(); plt.tight_layout()
    cplot_path = os.path.join(out_dir, f"GPT-Category-Top{topk}+Others.png")
    plt.savefig(cplot_path, dpi=150); plt.close()

    print("Artifacts:")
    print("-", score_csv)
    print("-", gsum_path, gplot_path)
    print("-", bar_csv, cplot_path)

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle_index_csv", required=True, help="멜+프레임 번들 인덱스 CSV")
    ap.add_argument("--api_key", default=os.getenv("OPENAI_API_KEY"), help="OpenAI API key")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--num_frames", type=int, default=5)
    ap.add_argument("--start_offset", type=float, default=0.5)
    ap.add_argument("--sleep_sec", type=float, default=0.4)
    ap.add_argument("--out_dir", default="gpt_scores")
    ap.add_argument("--out_csv", default="gpt_scores_random100.csv")
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()
    if not args.api_key: raise SystemExit("Set --api_key or OPENAI_API_KEY")
    run_score_and_report(**vars(args))

if __name__ == "__main__":
    main()