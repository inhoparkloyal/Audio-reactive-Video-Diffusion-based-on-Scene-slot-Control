import os, sys, argparse, json, time, math
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import random

# ----------------------- Utils -----------------------

def ensure_dir(p: str):
    os.makedirs(os.path.dirname(p), exist_ok=True)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except Exception:
                pass
    return out

def stem_noext(p: str) -> str:
    return os.path.splitext(p)[0]

def seconds_to_tokens(seconds: int, frame_rate: int = 50) -> int:
    # MusicGen ≈ 50 tokens/sec (20ms per token). Conservative default.
    return max(1, int(round(float(seconds) * float(frame_rate))))

def replace_prefix(path: str, src_prefix: Optional[str], dst_prefix: Optional[str]) -> str:
    if not src_prefix or not dst_prefix:
        return path
    norm_path = os.path.normpath(path)
    norm_src = os.path.normpath(src_prefix)
    if norm_path.lower().startswith(norm_src.lower()):
        rel = os.path.relpath(norm_path, norm_src)
        return os.path.normpath(os.path.join(dst_prefix, rel))
    return path

def make_out_wav_path(image_path: str, mirror_from: Optional[str], mirror_to: Optional[str]) -> str:
    # default: same folder as image, same stem with .wav
    base = replace_prefix(image_path, mirror_from, mirror_to)
    return stem_noext(base) + ".wav"

def class_key_from_path(img_path: str, class_depth: int = 1) -> str:

    parts = os.path.normpath(img_path).split(os.sep)
    idx = -2 - (class_depth - 1)

    return parts[idx] if len(parts) >= (2 + class_depth - 1) else "__unknown__"

# ----------------------- Prompt builder -----------------------

STYLE_MAP = {
    "modern_minimal": "minimal ambient",
    "modern_luxe": "cinematic ambient with gentle strings",
    "classic_euro": "neoclassical chamber",
    "classic_kor": "light traditional strings with ambient",
    "industrial_raw": "dark ambient with metallic pulses",
    "midcentury": "retro lounge",
    "art_deco": "glam jazz-inspired ambient",
    "zen": "meditative drones with soft plucks",
    "scandinavian": "warm minimal folk-ambient",
    "japandi": "organic minimal ambient",
    "contemporary_corporate": "clean corporate ambient",
    "resort_tropical": "tropical downtempo"
}

REVERB_MAP = {
    "room": "small room reverb",
    "hall": "large hall reverb",
    "plate": "plate reverb"
}

def prompt_from_record(rec: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    slots = rec.get("slots", {})
    music = rec.get("music", {})

    # slots
    ambience = ", ".join(slots.get("ambience", [])) or "calm_relaxed"
    style_key = (slots.get("style") or ["modern_minimal"])[0]
    style_txt = STYLE_MAP.get(style_key, "minimal ambient")
    palette = ", ".join(slots.get("palette", [])) or "gray, white"
    hue_primary = (slots.get("hue_primary") or ["gray"])[0]
    openess = (slots.get("spatial_openness") or ["balanced"])[0]
    illum = ", ".join(slots.get("illumination_type", [])) or "diffuse lighting"
    contrast = (slots.get("lighting_contrast") or ["medium"])[0]

    # music meta (defaults)
    tempo = int(music.get("tempo_bpm", 92))
    key = str(music.get("key", "C-minor"))
    energy = float(music.get("energy", 0.5))
    rhythm_density = int(music.get("rhythm_density", 2))
    brightness = float(music.get("brightness", 0.4))
    reverb_room = str(music.get("reverb_room", "room"))
    articulation = str(music.get("articulation", "legato"))
    instr = music.get("instrument_family", ["pads","piano"])
    duration_s = int(music.get("duration_s", 5))

    # descriptive prompt
    mood = {
        "calm_relaxed":"calm, relaxed",
        "intimate_cozy":"intimate, cozy",
        "lively_bustling":"lively, bustling",
        "mysterious":"mysterious",
        "formal_elegant":"formal, elegant"
    }.get(ambience.split(",")[0], "calm, relaxed")

    density_words = {1:"sparse",2:"light",3:"medium",4:"rich",5:"dense"}.get(rhythm_density, "medium")
    energy_words = "low energy" if energy<0.33 else ("moderate energy" if energy<0.66 else "high energy")
    bright_words = "dark" if brightness<0.33 else ("balanced" if brightness<0.66 else "bright")

    rev_txt = REVERB_MAP.get(reverb_room, "room reverb")
    instr_txt = ", ".join(instr)

    prompt = (
        f"{style_txt}, {mood}; palette {palette} with primary hue {hue_primary}; "
        f"{openess} space, {illum}, {contrast} contrast. "
        f"{energy_words}, {density_words} rhythm, {bright_words} tone. "
        f"Instruments: {instr_txt}. "
        f"Tempo {tempo} BPM, key {key}, {articulation} articulation, {rev_txt}."
    )

    # generation kwargs (only those accepted by transformers MusicGen)
    temperature = 0.9 if energy>=0.66 else (0.7 if energy>=0.33 else 0.6)
    top_p = 0.95 if brightness>=0.5 else 0.90
    guidance = 5.0

    forward = {
        "do_sample": True,
        "guidance_scale": guidance,
        "temperature": temperature,
        "top_p": top_p,
        "duration_s": duration_s,  # keep for token conversion
        "tempo_bpm": tempo,        # for logging only
        "key": key
    }
    return prompt, forward

#  HF MusicGen (Transformers)

def _extract_from_pipeline_output(out) -> Tuple[Optional[np.ndarray], int]:
    # Accept dict or list-of-dicts
    if isinstance(out, dict):
        audio = out.get("audio", None)
        sr = int(out.get("sampling_rate", 32000))
        return (np.asarray(audio) if audio is not None else None), sr
    if isinstance(out, list) and out:
        return _extract_from_pipeline_output(out[0])
    return None, 0

def load_pipeline(model_id: str, device_arg: str = "auto"):
    from transformers import pipeline
    import torch
    dev = device_arg
    if device_arg == "auto":
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    pipe = pipeline("text-to-audio", model=model_id, device=dev)
    return pipe, dev

def _gen_kwargs_from_forward(forward: Dict[str, Any], frame_rate: int = 50) -> Dict[str, Any]:
    dur = int(forward.get("duration_s", 5))
    max_new_tokens = seconds_to_tokens(dur, frame_rate)
    return {
        "do_sample": forward.get("do_sample", True),
        "guidance_scale": forward.get("guidance_scale", 3.0),
        "temperature": forward.get("temperature", 0.9),
        "top_p": forward.get("top_p", 0.95),
        "max_new_tokens": max_new_tokens
    }

def generate_with_pipeline(pipe, prompt: str, forward: Dict[str, Any]) -> Tuple[Optional[np.ndarray], int]:
    # Assume ~50Hz token rate for pipeline
    kwargs = _gen_kwargs_from_forward(forward, frame_rate=50)
    out = pipe(prompt, forward_params=kwargs)
    audio, sr = _extract_from_pipeline_output(out)
    return audio, sr

# ----------------------- Save WAV -----------------------

def save_wav(path: str, audio: np.ndarray, sr: int):
    ensure_dir(path)
    # Prefer soundfile; fallback to wave
    try:
        import soundfile as sf
        sf.write(path, audio.astype(np.float32), sr)
        return
    except Exception:
        pass
    try:
        from scipy.io import wavfile
        a16 = np.clip(audio, -1.0, 1.0)
        a16 = (a16 * 32767.0).astype(np.int16)
        wavfile.write(path, sr, a16)
        return
    except Exception:
        pass
    import wave, struct
    a16 = np.clip(audio, -1.0, 1.0)
    a16 = (a16 * 32767.0).astype(np.int16)
    ensure_dir(path)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1 if a16.ndim == 1 else a16.shape[0])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        if a16.ndim == 1:
            frames = a16.tobytes()
        else:
            frames = np.transpose(a16).tobytes()
        wf.writeframes(frames)

# ----------------------- Main -----------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control_sheet", type=str, default='./control_sheet3.jsonl', help="control_sheet2.jsonl")
    ap.add_argument("--model_id", type=str, default="facebook/musicgen-small")
    ap.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda:0 ...")
    ap.add_argument("--mirror_from", type=str, default=r'D:\music\place_365\data_256', help="optional: replace this prefix in image path")
    ap.add_argument("--mirror_to", type=str, default=r"D:\music\place_365\audio_5s", help="optional: with this prefix for output")
    ap.add_argument("--save_prompt_sidecar", action="store_true", help="also save .txt prompt next to .wav")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--per_class", type=int, default=10, help="각 클래스에서 샘플링할 개수. 0이면 전체")
    ap.add_argument("--class_depth", type=int, default=1, help="클래스 폴더 깊이(부모=1, 조부모=2)")
    ap.add_argument("--sample_seed", type=int, default=42, help="샘플링 시드")
    args = ap.parse_args()

    recs = load_jsonl(args.control_sheet)

    if not recs:

        print("[ERROR] No records in control_sheet.", file=sys.stderr)
        sys.exit(1)

    if args.per_class > 0:

        rng = random.Random(int(args.sample_seed))
        groups: Dict[str, List[Dict[str, Any]]] = {}

        for rec in recs:
            img_path = rec.get("path") or rec.get("image_path") or ""
            if not img_path:
                continue
            key = class_key_from_path(img_path, args.class_depth)
            groups.setdefault(key, []).append(rec)

        selected: List[Dict[str, Any]] = []

        for key, lst in groups.items():
            k = min(args.per_class, len(lst))
            if k <= 0:
                continue
            pick = rng.sample(lst, k)
            selected.extend(pick)

        recs = selected

        print(f"[SAMPLE] classes={len(groups)}  selected={len(recs)}  per_class={args.per_class}")

    # Load pipeline once
    try:
        pipe, dev = load_pipeline(args.model_id, args.device)
        print(f"Device set to use {dev}")
    except Exception as e:
        print(f"[WARN] pipeline load failed: {type(e).__name__}: {e}")
        pipe, dev = None, "cpu"

    ok = 0; fail = 0; t0 = time.time()
    for i, rec in enumerate(recs, 1):
        img_path = rec.get("path") or rec.get("image_path") or ""
        if not img_path:
            print(f"[SKIP] record {i}: no image path")
            continue

        out_wav = make_out_wav_path(img_path, args.mirror_from, args.mirror_to)
        if (not args.overwrite) and os.path.isfile(out_wav):
            print(f"[SKIP] exists {out_wav}")
            ok += 1
            continue

        try:
            prompt, forward = prompt_from_record(rec)
            audio = None; sr = 0

            if pipe is not None:
                try:
                    audio, sr = generate_with_pipeline(pipe, prompt, forward)
                except Exception as e1:
                    print(f"[PIPELINE-ERROR] {type(e1).__name__}: {e1}")

            if audio is None or sr <= 0:
                # Fallback: just save prompt as .txt (no audio generated)
                print(f"[DRY] audio not generated; saving prompt only for {out_wav}")
                if args.save_prompt_sidecar:
                    txt_path = out_wav + ".txt"
                    ensure_dir(txt_path)
                    with open(txt_path, "w", encoding="utf-8") as fw:
                        fw.write(prompt)
                fail += 1
                continue

            save_wav(out_wav, audio, sr)
            if args.save_prompt_sidecar:
                txt_path = out_wav + ".txt"
                ensure_dir(txt_path)
                with open(txt_path, "w", encoding="utf-8") as fw:
                    fw.write(prompt)

            print(f"[OK] {out_wav}")
            ok += 1
        except Exception as e:
            print(f"[FAIL] {out_wav}\n{type(e).__name__}: {e}")
            fail += 1

        if i % 20 == 0:
            el = time.time() - t0
            print(f"[{i}/{len(recs)}] ok={ok} fail={fail} elapsed={el:.1f}s")

    print(f"Done. total={len(recs)} ok={ok} fail={fail} time={time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()