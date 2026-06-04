import os, json, math, argparse, gc, subprocess
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
from PIL import Image
import cv2
import librosa

try:
    from moviepy.editor import ImageSequenceClip, AudioFileClip
    _HAS_MOVIEPY = True
except Exception:
    _HAS_MOVIEPY = False

# ---------- AnimateDiff / ControlNet ----------
_HAS_AD = False
_HAS_CN = False
try:
    import torch
    from diffusers import (
        MotionAdapter,
        AnimateDiffVideoToVideoPipeline,
        AnimateDiffVideoToVideoControlNetPipeline,
        DDIMScheduler,
        AutoencoderKL,
        ControlNetModel,
    )
    _HAS_AD = True
    try:
        from controlnet_aux.processor import ZoeDetector
        _HAS_CN = True
    except Exception:
        _HAS_CN = False
except Exception:
    pass

# ---------- YOLO (seg) ----------
_HAS_YOLO = False
try:
    from ultralytics import YOLO
    _HAS_YOLO = True
except Exception:
    _HAS_YOLO = False

# ---------- YAML (COCO names) ----------
try:
    import yaml as _yaml
except Exception:
    _yaml = None

# ============== globals ==============
ARGS = None

# =================== Utils ===================
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def clip(x, a, b): return a if x < a else b if x > b else x
def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln: yield json.loads(ln)

def free_torch():
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.synchronize()
    except Exception: pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception: pass

# =================== Color helpers ===================
WARM = {"red","orange","amber","yellow","pink","magenta"}
COOL = {"blue","indigo","violet","teal","cyan","olive","green"}

def tint_rgb(img_rgb: np.ndarray, primary: str, exposure: float=1.0) -> np.ndarray:
    f = img_rgb.astype(np.float32) / 255.0
    if primary in WARM:   t = np.array([1.0, 0.96, 0.90], np.float32)
    elif primary in COOL: t = np.array([0.90, 0.95, 1.02], np.float32)
    else:                 t = np.array([1.0, 1.0, 1.0],   np.float32)
    f = np.clip(f * exposure * t, 0, 1)
    return (f*255.0).astype(np.uint8)

def shift_hue_rgb(img_rgb: np.ndarray, deg: float) -> np.ndarray:
    if abs(deg) < 1e-3: return img_rgb
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h = hsv[...,0] * (360.0/180.0)
    h = (h + deg) % 360.0
    hsv[...,0] = h * (180.0/360.0)
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def apply_vignette(img_rgb: np.ndarray, strength: float=0.08) -> np.ndarray:
    if strength <= 0: return img_rgb
    H, W = img_rgb.shape[:2]
    Y, X = np.ogrid[:H, :W]
    cx, cy = W/2.0, H/2.0
    r = np.sqrt((X-cx)**2 + (Y-cy)**2)
    r_norm = r / np.sqrt(cx**2 + cy**2)
    mask = 1.0 - strength * (r_norm**1.5)
    mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
    out = (img_rgb.astype(np.float32) * mask[...,None]).astype(np.uint8)
    return out

def edge_preserve_blend(base_rgb: np.ndarray, gen_rgb: np.ndarray, edge_alpha: float=0.6) -> np.ndarray:
    if edge_alpha <= 0: return gen_rgb
    g = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(g, 80, 160)
    mask = cv2.dilate(edges, np.ones((3,3),np.uint8), 2)
    mask = cv2.GaussianBlur(mask.astype(np.float32)/255.0, (21,21), 0)[...,None]
    out = (mask*edge_alpha*base_rgb + (1-mask*edge_alpha)*gen_rgb).astype(np.uint8)
    return out

# =================== Prompt ===================
def build_prompt_from_slots(slots: Dict[str, Any], base: str = "", joiner: str=", ") -> Tuple[str, Optional[str]]:
    hue = (slots.get("hue_primary") or ["neutral"])
    hue = hue[0] if isinstance(hue, list) else hue
    amb = (slots.get("ambience") or ["calm_relaxed"])
    amb = amb[0] if isinstance(amb, list) else amb
    illum_list = (slots.get("illumination_type") or [])
    style = (slots.get("style") or ["modern_minimal"])
    style = style[0] if isinstance(style, list) else style
    parts = [
        base or "",
        f"ambient {amb.replace('_',' ')}",
        f"{style.replace('_',' ')} style",
        f"primary color tone {hue}",
        f"lighting {', '.join(illum_list)}" if illum_list else "",
        "photorealistic, clean composition"
    ]
    prompt = joiner.join([p for p in parts if p]).strip(joiner)
    return prompt, None

# =================== Control helpers ===================
def pick_records(control_jsonl: str) -> List[Dict[str, Any]]:
    return [rec for rec in read_jsonl(control_jsonl)]

def resolve_audio_path(rec: Dict[str, Any], override_audio: Optional[str],
                       mirror_from: Optional[str], mirror_to: Optional[str]) -> str:
    if override_audio: return override_audio
    img_path = rec.get("path")
    if not img_path: raise RuntimeError("record has no 'path'")
    stem = os.path.splitext(os.path.basename(img_path))[0]
    if mirror_from and mirror_to and img_path.startswith(mirror_from):
        rel = os.path.relpath(os.path.dirname(img_path), mirror_from)
        aud = os.path.join(mirror_to, rel, stem + ".wav")
    else:
        aud = os.path.join(os.path.dirname(img_path), stem + ".wav")
    if not os.path.isfile(aud):
        raise RuntimeError(f"audio not found: {aud}")
    return aud

def _probe_audio_path(rec, args, img_path: Optional[str]) -> Optional[str]:
    if args.audio:
        return args.audio if os.path.isfile(args.audio) else None
    if not img_path:
        return None
    stem = os.path.splitext(os.path.basename(img_path))[0]
    if args.mirror_from and args.mirror_to and img_path.startswith(args.mirror_from):
        rel = os.path.relpath(os.path.dirname(img_path), args.mirror_from)
        cand = os.path.join(args.mirror_to, rel, stem + ".wav")
    else:
        cand = os.path.join(os.path.dirname(img_path), stem + ".wav")
    return cand if os.path.isfile(cand) else None

def _has_any_input(rec, args) -> bool:
    p = rec.get("path") or ""
    img_ok = os.path.isfile(p)
    aud = _probe_audio_path(rec, args, p)
    aud_ok = aud is not None
    return img_ok or aud_ok

# =================== Audio emotion ===================
KRUMHANSL_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88], dtype=np.float32)
KRUMHANSL_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17], dtype=np.float32)
def _softsig(x): return 1/(1+np.exp(-x))

def audio_emotion_curves(y, sr, hop_len=512):
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_len)) + 1e-9
    sc  = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    rms = librosa.feature.rms(S=S)[0]
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop_len)[0]
    flux = np.sqrt(np.sum(np.diff(S, axis=1).clip(min=0.0)**2, axis=0))
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_len)

    L = min(sc.shape[0], rms.shape[0], zcr.shape[0], flux.shape[0], chroma.shape[1])
    if L <= 1:
        t = np.array([0.0], dtype=np.float32)
        return t, np.array([0.5]), np.array([0.5]), np.array([0.5]), np.array([0.5])

    sc   = sc[:L]; rms  = rms[:L]; zcr  = zcr[:L]; flux = flux[:L]; chroma = chroma[:, :L]

    maj_scores = []; min_scores = []
    for k in range(12):
        maj_scores.append(np.dot(chroma.T, np.roll(KRUMHANSL_MAJOR, k)))
        min_scores.append(np.dot(chroma.T, np.roll(KRUMHANSL_MINOR, k)))
    maj_scores = np.stack(maj_scores, axis=1)
    min_scores = np.stack(min_scores, axis=1)
    maj_best = maj_scores.max(axis=1); min_best = min_scores.max(axis=1)
    mode_margin = maj_best - min_best
    mode_prob   = _softsig(mode_margin / (np.std(mode_margin)+1e-8))

    def nz(x):
        x = x.astype(np.float32)
        p5, p95 = np.percentile(x, [5,95])
        if not np.isfinite(p5) or not np.isfinite(p95) or p95 <= p5:
            return np.zeros_like(x, dtype=np.float32)
        return np.clip((x - p5)/(p95 - p5), 0, 1).astype(np.float32)

    rms_n  = nz(rms); sc_n = nz(sc); zcr_n = nz(zcr); flux_n = nz(flux)

    arousal = np.clip(0.50*rms_n + 0.35*flux_n + 0.15*sc_n, 0, 1)
    valence = np.clip(0.55*mode_prob + 0.25*sc_n + 0.20*(1.0-zcr_n), 0, 1)
    tension = np.clip(0.55*(1.0*valence) + 0.45*flux_n, 0, 1)
    smooth  = np.clip(1.0 - nz(np.gradient(rms_n)), 0, 1)

    t = librosa.frames_to_time(np.arange(L), sr=sr, hop_length=hop_len).astype(np.float32)
    return t, arousal, valence, tension, smooth

# =================== Audio schedule ===================
def _smooth(x, win=21):
    if win <= 1: return x
    k = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(x, k, mode="same")

def _norm01(z):
    a, b = np.percentile(z, [5, 95])
    z = np.clip((z - a) / (b - a + 1e-9), 0, 1)
    return z.astype(np.float32)

def _safe_beat_track(y, sr, onset_env=None, tempo_hint: Optional[float]=None):
    try:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, onset_envelope=onset_env,
                                               bpm=tempo_hint if tempo_hint else None, units="time")
        return float(tempo), beats
    except TypeError:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, onset_envelope=onset_env,
                                               start_bpm=tempo_hint if tempo_hint else None, units="time")
        return float(tempo), beats

def build_audio_cfg(slots: Dict[str, Any], music: Dict[str, Any], beat_weight: float) -> Dict[str, Any]:
    tempo_bpm = music.get("tempo_bpm", None)
    tempo_hint = float(tempo_bpm) if tempo_bpm else None
    energy = float(music.get("energy", 0.5))
    rhythm = int(music.get("rhythm_density", 3))
    brightness = float(music.get("brightness", 0.5))
    reverb = music.get("reverb_room", "room")
    mode = music.get("mode", "major")
    hue_primary = (slots.get("hue_primary") or ["neutral"])
    hue_primary = hue_primary[0] if isinstance(hue_primary, list) else hue_primary

    w_p = clip(0.5 + 0.1*(rhythm-3), 0.2, 0.8); w_h = 1.0 - w_p
    onset_boost = (0.10 + 0.25 * ((rhythm-1)/4.0)) * clip(beat_weight, 0.0, 1.0)
    beat_eps_scale = (0.06 if rhythm >= 4 else 0.10) * clip(beat_weight*1.0 + 0.2, 0.2, 1.0)
    smooth_mul = 1.25 if reverb == "hall" else (1.05 if reverb == "room" else 0.9)
    aev_gamma = 1.0 if energy >= 0.6 else 1.12
    if mode == "major" and hue_primary in WARM:
        w_h = clip(w_h * 1.08, 0.2, 0.9); w_p = 1.0 - w_h

    return {
        "w_h": float(w_h), "w_p": float(w_p),
        "onset_boost": float(onset_boost),
        "tempo_hint": tempo_hint,
        "beat_eps_scale": float(beat_eps_scale),
        "smooth_mul": float(smooth_mul),
        "aev_gamma": float(aev_gamma),
        "energy": energy, "rhythm": rhythm,
        "brightness": brightness, "reverb": reverb,
        "mode": mode, "hue_primary": hue_primary
    }

def make_schedule(audio_path: str, fps: int, audio_cfg: Dict[str, Any],
                  sr_target: Optional[int] = None) -> Dict[str, Any]:
    y, sr = librosa.load(audio_path, sr=sr_target, mono=True)
    T = len(y)/sr
    n_frames = int(np.ceil(T * fps))

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_t = librosa.times_like(onset_env, sr=sr)
    y_h, y_p = librosa.effects.hpss(y)
    mel_h = librosa.feature.melspectrogram(y=y_h, sr=sr, n_mels=64)
    mel_p = librosa.feature.melspectrogram(y=y_p, sr=sr, n_mels=64)
    e_h = librosa.power_to_db(mel_h+1e-9).mean(0)
    e_p = librosa.power_to_db(mel_p+1e-9).mean(0)
    t_mel = librosa.frames_to_time(np.arange(len(e_h)), sr=sr)

    eh = _norm01(e_h); ep = _norm01(e_p); onset_n = _norm01(onset_env)
    w_h = audio_cfg["w_h"]; w_p = audio_cfg["w_p"]
    onset_boost = audio_cfg["onset_boost"]
    smooth_mul = audio_cfg["smooth_mul"]; aev_gamma = audio_cfg["aev_gamma"]
    tempo_hint = audio_cfg.get("tempo_hint", None)

    win = min(15, max(3, int(round(11 * smooth_mul))))
    e = _smooth(w_h * eh + w_p * ep, win=win)
    onset_boost_curve = np.interp(t_mel, onset_t, onset_n, left=0, right=0)
    e = np.clip(e + onset_boost * onset_boost_curve, 0, 1)

    times = np.arange(n_frames) / fps
    aev = np.interp(times, t_mel, e, left=e[0], right=e[-1])
    aev = np.power(aev, aev_gamma)

    tempo_est, beats = _safe_beat_track(y, sr, onset_env=onset_env, tempo_hint=tempo_hint)
    beat_eps = (60.0 / (tempo_hint if tempo_hint else tempo_est)) * audio_cfg["beat_eps_scale"]
    beat_flags = np.zeros(n_frames, dtype=np.int32)
    for bt in beats:
        j = int(round(bt * fps))
        if 0 <= j < n_frames: beat_flags[j] = 1
        else:
            k = np.argmin(np.abs(times - bt))
            if abs(times[k] - bt) <= beat_eps: beat_flags[k] = 1

    t_em, arou, vali, tens, smoo = audio_emotion_curves(y, sr)
    arou_f = np.interp(times, t_em, arou, left=arou[0], right=arou[-1])
    vali_f = np.interp(times, t_em, vali, left=vali[0], right=vali[-1])
    tens_f = np.interp(times, t_em, tens, left=tens[0], right=tens[-1])
    smoo_f = np.interp(times, t_em, smoo, left=smoo[0], right=smoo[-1])
    K = max(3, int(1.5 * fps))
    phrase = _smooth(arou_f, win=K)
    phrase = _norm01(phrase)

    items = []
    for i, t in enumerate(times):
        items.append({
            "t": float(t),
            "aev": float(aev[i]),
            "on_beat": int(beat_flags[i]),
            "arou": float(arou_f[i]),
            "vali": float(vali_f[i]),
            "tens": float(tens_f[i]),
            "smoo": float(smoo_f[i]),
            "phrase": float(phrase[i]),
        })
    return {"meta": {"fps": fps, "duration": T, "tempo_est": float(tempo_est),
                     "beat_eps": float(beat_eps), "win": int(win)},
            "items": items}

# =================== Affine params (AEV 통합) ===================
def _affine_params(i:int, fps:int, ar:float, te:float, sm:float, ph:float, aev:float):
    t = i / max(1, fps)
    feel = 0.6*ar + 0.4*te
    amp  = clip(0.5*feel + 0.5*aev, 0.0, 1.0)
    roll = (4.0 + 9.0*te) * (0.8 + 0.6*amp) * math.sin(2*math.pi*(0.10*t + 0.07*sm))
    tx   = (12.0 + 70.0*ar) * (0.8 + 0.6*amp) * math.sin(2*math.pi*(0.055*t))
    ty   = ( 8.0 + 50.0*ar) * (0.8 + 0.6*amp) * math.sin(2*math.pi*(0.041*t) + math.pi/3)
    scale = 1.0 + 0.02*(0.6*te + 0.4*ph) + 0.04*amp
    g = ARGS.affine_gain if ARGS is not None else 1.0
    roll *= g; tx *= g; ty *= g
    scale = 1.0 + (scale-1.0)*g
    return roll, tx, ty, scale

def warp_alpha_affine(alpha0: np.ndarray, W:int, H:int, roll:float, tx:float, ty:float, scale:float) -> np.ndarray:
    a = alpha0[...,0] if alpha0.ndim==3 else alpha0
    if a.shape != (H, W):
        a = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    M = cv2.getRotationMatrix2D((W/2, H/2), roll, 1.0); M[:,2] += [tx, ty]
    a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    M2 = cv2.getRotationMatrix2D((W/2, H/2), 0, scale)
    a = cv2.warpAffine(a, M2, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return a[...,None].astype(np.float32)

# =================== RenderPlan ===================
def build_render_plan(rec: Dict[str,Any], schedule: Dict[str,Any],
                      base_prompt: str, steps: int, cfg: float,
                      beat_weight: float) -> Dict[str,Any]:
    slots = rec.get("slots") or {}
    music = rec.get("music") or {}
    fps = int(schedule["meta"]["fps"])

    energy = float(music.get("energy", 0.5))
    brightness = float(music.get("brightness", 0.5))
    reverb = music.get("reverb_room", "room")
    mode = music.get("mode", "major")

    hue_primary = (slots.get("hue_primary") or ["neutral"])
    hue_primary = hue_primary[0] if isinstance(hue_primary, list) else hue_primary
    openness = slots.get("spatial_openness") or "balanced"
    openness = openness[0] if isinstance(openness, list) else openness

    prompt, negative = build_prompt_from_slots(slots, base=base_prompt)

    zoom_base = 0.015 + 0.035*max(energy, 0.35)
    pan_base  = 28   + 110*max(0.2, energy)
    open_mul  = 1.25 if openness in ("open_airy","open") else (1.0 if openness=="balanced" else 0.85)
    zoom_rate_base = zoom_base * open_mul
    pan_speed_base = pan_base * open_mul
    vignette_base  = 0.05 if reverb=="hall" else (0.09 if reverb=="room" else 0.12)
    hue_wobble_amp = 3.0 if mode=="major" else 1.8
    exposure_base  = 0.88 + 0.22*brightness

    frames_plan = []
    bw = clip(beat_weight, 0.0, 1.0)
    fw = 1.0 - bw

    for i, it in enumerate(schedule["items"]):
        ar = float(it["arou"]); va = float(it["vali"]); te = float(it["tens"])
        sm = float(it["smoo"]); ph = float(it["phrase"]); onb = int(it["on_beat"])
        aev = float(it["aev"]); t = float(it["t"])

        beat_k = (0.98 + 0.06*onb) if bw > 0 else 1.0

        steps_i = int(round(steps * (0.92 + 0.45*(0.6*te + 0.4*(1-sm))*fw)))
        cfg_i   = float(cfg   * (0.94 + 0.20*(0.7*te + 0.3*ar)*fw))
        zoom_i  = zoom_rate_base * (0.70 + 1.00*(0.6*te + 0.4*ph)*fw) * beat_k
        pan_spd = pan_speed_base * (0.60 + 0.90*(0.7*ar + 0.3*ph)*fw) * beat_k
        zoom_i  *= (0.9 + 0.6*aev)
        pan_spd *= (0.9 + 0.6*aev)

        hue_shift_i = (1.5 + 6.0*abs(va-0.5)*fw) * math.sin(2*math.pi*i/ max(8, int(16*(0.5+0.5*sm))))
        exposure_i  = exposure_base * (0.90 + 0.25*va*fw)

        frames_plan.append({
            "i": i, "t": t, "on_beat": onb, "aev": aev,
            "arou": ar, "vali": va, "tens": te, "smoo": sm, "phrase": ph,
            "steps": int(steps_i), "cfg": float(cfg_i),
            "zoom_rate": float(zoom_i), "pan_speed": float(pan_spd),
            "exposure": float(exposure_i), "hue_shift": float(hue_shift_i),
            "vignette": float(vignette_base)
        })

    return {
        "prompt": prompt, "negative_prompt": negative, "seed": None,
        "frames": frames_plan,
        "meta": {"fps": fps, "zoom_rate": zoom_rate_base, "pan_speed": pan_speed_base,
                 "vignette": vignette_base, "hue_wobble_amp": hue_wobble_amp, "exposure_base": exposure_base}
    }

# =================== 2D base motion ===================
def apply_motion2d_affine(img_rgb: np.ndarray, i: int, fps: int,
                          ar: float, va: float, te: float, sm: float, ph: float, aev: float,
                          out_wh: Tuple[int,int]) -> np.ndarray:
    H, W = img_rgb.shape[:2]; ow, oh = out_wh
    roll, tx, ty, scale = _affine_params(i, fps, ar, te, sm, ph, aev)

    M = cv2.getRotationMatrix2D((W/2, H/2), roll, 1.0); M[:,2] += [tx, ty]
    warped = cv2.warpAffine(img_rgb, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    M2 = cv2.getRotationMatrix2D((W/2, H/2), 0, scale)
    warped = cv2.warpAffine(warped, M2, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    x0 = max(0, (W-ow)//2); y0 = max(0, (H-oh)//2)
    crop = warped[y0:y0+oh, x0:x0+ow]
    if crop.shape[:2] != (oh, ow): crop = cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_AREA)
    return crop

def render_base_motion_frames(img_path: str, frames_plan: Dict[str,Any],
                              slots: Dict[str,Any], out_wh: Tuple[int,int], fps: int) -> List[Image.Image]:
    base_rgb = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    hue_primary = (slots.get("hue_primary") or ["neutral"])
    hue_primary = hue_primary[0] if isinstance(hue_primary, list) else hue_primary

    frames: List[Image.Image] = []
    for f in frames_plan["frames"]:
        i=f["i"]; ar=f["arou"]; va=f["vali"]; te=f["tens"]; sm=f["smoo"]; ph=f["phrase"]; aev=f["aev"]
        fr = base_rgb.copy()
        if not ARGS.base_disable_affine:
            fr = apply_motion2d_affine(fr, i, fps, ar, va, te, sm, ph, aev, out_wh)
        fr = tint_rgb(fr, hue_primary, f["exposure"])
        fr = shift_hue_rgb(fr, f["hue_shift"])
        fr = apply_vignette(fr, f["vignette"])
        frames.append(Image.fromarray(fr))
    return frames

# =================== chunk/blend ===================
def chunk_frames(frames: List[Image.Image], chunk: int, overlap: int):
    n = len(frames); i = 0
    while i < n:
        j = min(n, i+chunk)
        yield i, j, frames[i:j]
        if j == n: break
        i = j - overlap

def blend_overlap(prev_frames: List[Image.Image], new_frames: List[Image.Image], overlap: int) -> List[Image.Image]:
    if not prev_frames: return new_frames
    if overlap <= 0: return prev_frames + new_frames
    k = min(overlap, len(prev_frames), len(new_frames))
    head = prev_frames[:-k] if k>0 else prev_frames[:]
    tail_prev = prev_frames[-k:]
    head_new  = new_frames[:k]
    blended = []
    for i in range(k):
        a = (i+1)/(k+1)
        blended.append(Image.blend(tail_prev[i], head_new[i], a))
    return head + blended + new_frames[k:]

# =================== YOLO helpers ===================
_DYNAMIC_NAMES = {
    "person","bicycle","car","motorcycle","bus","train","truck","boat",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe",
    "kite","skateboard","surfboard","sports ball","frisbee","baseball bat",
    "baseball glove","snowboard","skis","tennis racket"
}

def _load_coco_names(coco_yaml_path, model_names: Optional[dict]) -> dict:
    if coco_yaml_path and _yaml is not None and os.path.isfile(coco_yaml_path):
        with open(coco_yaml_path, "r", encoding="utf-8") as f:
            y = _yaml.safe_load(f)
        names = y.get("names")
        if isinstance(names, dict): return {int(k): v for k, v in names.items()}
        if isinstance(names, list): return {i: v for i, v in enumerate(names)}
    return model_names or {}

def _build_allow_idx(names_map: dict, mode: str, custom: str) -> Optional[set]:
    if not names_map: return None
    if mode == "all":
        return set(names_map.keys())
    if mode == "dynamic":
        return {i for i,n in names_map.items() if n in _DYNAMIC_NAMES}
    toks = {t.strip() for t in custom.split(",") if t.strip()}
    if not toks: return set()
    allow = set()
    for i, n in names_map.items():
        if n in toks or str(i) in toks:
            allow.add(i)
    return allow

def _center_crop_resize(rgb: np.ndarray, out_wh: Tuple[int,int]) -> Tuple[np.ndarray, Tuple[int,int,int,int]]:
    Wt, Ht = out_wh; h0, w0 = rgb.shape[:2]
    s = min(w0/Wt, h0/Ht); nw, nh = int(Wt*s), int(Ht*s)
    x0 = (w0 - nw)//2; y0 = (h0 - nh)//2
    crop = rgb[y0:y0+nh, x0:x0+nw]
    if (nh, nw) != (Ht, Wt): crop = cv2.resize(crop, (Wt, Ht), interpolation=cv2.INTER_AREA)
    return crop, (x0, y0, nw, nh)

def build_obj_alpha_with_model(yolo_model, img_path: str, out_wh: Tuple[int,int], allow_idx: Optional[set],
                               conf: float=0.25, dilate: int=5, blur: int=9) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """YOLO seg로 전경 알파를 만들고, 원본 중심크롭 배경을 반환."""
    rgb = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    crop, roi = _center_crop_resize(rgb, out_wh)
    x0,y0,nw,nh = roi
    H0, W0 = rgb.shape[:2]

    try:
        results = yolo_model.predict(rgb, conf=conf, imgsz=max(out_wh), retina_masks=True, verbose=False)
        res = results[0]
    except Exception as e:
        raise RuntimeError(f"YOLO predict failed: {e}")

    mask_full = np.zeros((H0, W0), np.uint8)
    cls_used = []

    # seg 우선
    mdata = getattr(getattr(res, "masks", None), "data", None)
    boxes = getattr(res, "boxes", None)

    if mdata is not None and hasattr(mdata, "shape") and int(mdata.shape[0]) > 0:
        # mdata: [N, Hm, Wm] torch.Tensor
        mdata_np = mdata.detach().cpu().numpy()
        for i in range(mdata_np.shape[0]):
            cid = int(boxes.cls[i].item()) if boxes is not None and hasattr(boxes, "cls") else -1
            if allow_idx is not None and cid not in allow_idx: 
                continue
            m = (mdata_np[i] > 0.5).astype(np.uint8)
            m = cv2.resize(m, (W0, H0), interpolation=cv2.INTER_NEAREST)
            mask_full = np.maximum(mask_full, m*255)
            cls_used.append(cid)
    elif boxes is not None and hasattr(boxes, "xyxy") and int(boxes.xyxy.shape[0]) > 0:
        # fallback: bbox 사각형
        for i in range(int(boxes.xyxy.shape[0])):
            cid = int(boxes.cls[i].item()) if hasattr(boxes, "cls") else -1
            if allow_idx is not None and cid not in allow_idx: 
                continue
            x1,y1,x2,y2 = map(int, boxes.xyxy[i].tolist())
            cv2.rectangle(mask_full, (x1,y1), (x2,y2), 255, -1)
            cls_used.append(cid)
    else:
        # 검출 없음
        alpha = np.zeros((out_wh[1], out_wh[0], 1), np.float32)
        return alpha, crop

    # 중심크롭에 맞게 자르고 타깃 해상도로 리사이즈
    mask_crop = mask_full[y0:y0+nh, x0:x0+nw]
    Wt,Ht = out_wh
    if (nh, nw) != (Ht, Wt):
        mask_crop = cv2.resize(mask_crop, (Wt, Ht), interpolation=cv2.INTER_NEAREST)

    if dilate > 0:
        mask_crop = cv2.dilate(mask_crop, np.ones((dilate,dilate), np.uint8), 1)
    if blur > 0:
        k = blur if blur % 2 == 1 else blur+1
        mask_crop = cv2.GaussianBlur(mask_crop, (k,k), 0)

    alpha = (mask_crop.astype(np.float32)/255.0)[...,None]
    if len(cls_used):
        try:
            uniq, cnt = np.unique(np.array(cls_used), return_counts=True)
            print(f"[INFO] YOLO classes used: {dict(zip(uniq.tolist(), cnt.tolist()))}")
        except Exception:
            pass
    return alpha, crop

# =================== AnimateDiff ===================
def build_ad_pipe(adapter_id, model_id, device, dtype, use_depth=False):
    adapter = MotionAdapter.from_pretrained(adapter_id, torch_dtype=dtype)
    scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler",
                                              clip_sample=False, beta_schedule="linear", steps_offset=1)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)

    if use_depth and _HAS_CN:
        controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-depth", torch_dtype=dtype)
        pipe = AnimateDiffVideoToVideoControlNetPipeline.from_pretrained(
            model_id, motion_adapter=adapter, controlnet=controlnet, vae=vae, torch_dtype=dtype
        )
    else:
        pipe = AnimateDiffVideoToVideoPipeline.from_pretrained(
            model_id, motion_adapter=adapter, vae=vae, torch_dtype=dtype
        )
    pipe.scheduler = scheduler
    try: pipe.enable_vae_slicing(); pipe.enable_vae_tiling(); pipe.enable_attention_slicing()
    except: pass
    pipe = pipe.to(device)
    try: pipe.enable_sequential_cpu_offload()
    except: pass
    return pipe

def animatediff_infer(pipe, frames, prompt, negative, steps, cfg, seed,
                      strength, use_depth=False, depth_scale=0.8, zoe=None):
    import torch
    generator = torch.Generator(device=pipe._execution_device).manual_seed(seed)
    with torch.inference_mode():
        if use_depth and _HAS_CN and zoe is not None:
            cond = [zoe(im) for im in frames]
            out = pipe(video=frames, prompt=prompt, negative_prompt=negative,
                       guidance_scale=cfg, num_inference_steps=steps, strength=strength,
                       conditioning_frames=cond, controlnet_conditioning_scale=float(depth_scale),
                       generator=generator)
        else:
            out = pipe(video=frames, prompt=prompt, negative_prompt=negative,
                       guidance_scale=cfg, num_inference_steps=steps, strength=strength,
                       generator=generator)
    return out.frames[0]

# =================== FFmpeg ===================
def open_ffmpeg_writer(out_mp4, W, H, fps, audio_path, crf=20, preset="veryfast"):
    cmd = [
        "ffmpeg","-y",
        "-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(fps),"-i","-",
        "-i", audio_path, "-shortest",
        "-c:v","libx264","-pix_fmt","yuv420p","-preset",preset,"-crf",str(crf),
        "-c:a","aac", out_mp4
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)

def write_frame(proc, pil_image):
    arr = np.asarray(pil_image, dtype=np.uint8)
    proc.stdin.write(arr.tobytes())

def close_ffmpeg(proc):
    try: proc.stdin.close()
    except Exception: pass
    proc.wait()

# =================== Plot ===================
def save_emotion_plot(frames_dir: str, stem: str, schedule: Dict[str,Any]):
    try:
        import matplotlib.pyplot as plt
        t = [it["t"] for it in schedule["items"]]
        aev  = [it["aev"]  for it in schedule["items"]]
        arou = [it["arou"] for it in schedule["items"]]
        vali = [it["vali"] for it in schedule["items"]]
        tens = [it["tens"] for it in schedule["items"]]
        smoo = [it["smoo"] for it in schedule["items"]]
        phr  = [it["phrase"] for it in schedule["items"]]
        plt.figure(figsize=(10,4))
        plt.plot(t, aev,  label="AEV", linewidth=1.1)
        plt.plot(t, arou, label="Arousal", linewidth=1.0)
        plt.plot(t, vali, label="Valence", linewidth=1.0)
        plt.plot(t, tens, label="Tension", linewidth=1.0)
        plt.plot(t, smoo, label="Smooth", linewidth=1.0)
        plt.plot(t, phr,  label="Phrase", linewidth=1.2)
        plt.xlabel("Time (s)"); plt.ylabel("Norm"); plt.title("Audio Curves")
        plt.grid(True, linewidth=0.3); plt.legend(loc="upper right", ncol=6, fontsize=8)
        outp = os.path.join(frames_dir, f"{stem}_emotion.png")
        plt.tight_layout(); plt.savefig(outp, dpi=120); plt.close()
    except Exception as e:
        print(f"[WARN] emotion plot failed: {e}")

# =================== Process ===================
def process_one(rec, args, pipe, zoe_runner, yolo_model, allow_idx):
    slots = rec.get("slots") or {}
    music = rec.get("music") or {}

    # jpg·wav 모두 없으면 스킵(폴더 생성 금지)
    img_path = rec.get("path")
    img_ok = bool(img_path) and os.path.isfile(img_path)
    aud_cand = _probe_audio_path(rec, args, img_path)
    aud_ok = aud_cand is not None
    if not img_ok and not aud_ok:
        print(f"[SKIP] no jpg and no wav for record: {rec.get('path')}")
        return
    if not img_ok:
        print(f"[SKIP] bad image path: {img_path}")
        return

    stem = os.path.splitext(os.path.basename(img_path))[0]
    img_dir = os.path.dirname(img_path)
    if args.mirror_out_from and args.mirror_out_to and img_dir.startswith(args.mirror_out_from):
        rel = os.path.relpath(img_dir, args.mirror_out_from)
        dest_dir = os.path.join(args.mirror_out_to, rel)
    else:
        if not args.out_dir: raise RuntimeError("out_dir required when mirror_out_* not provided")
        dest_dir = args.out_dir
    frames_dir = os.path.join(dest_dir, f"_{stem}_frames")  # 생성 지연
    out_mp4 = os.path.join(dest_dir, f"{stem}.mp4")

    audio_path = aud_cand if aud_ok else resolve_audio_path(rec, args.audio, args.mirror_from, args.mirror_to)

    # schedule 먼저
    audio_cfg  = build_audio_cfg(slots, music, args.beat_weight)
    sched = make_schedule(audio_path, fps=args.fps, audio_cfg=audio_cfg)

    # 이후 폴더 생성
    ensure_dir(dest_dir); ensure_dir(frames_dir)

    with open(os.path.join(frames_dir, "_schedule.json"), "w", encoding="utf-8") as f:
        json.dump(sched, f, ensure_ascii=False, indent=2)
    save_emotion_plot(frames_dir, stem, sched)

    Wt, Ht = map(int, args.size.lower().split("x"))
    plan = build_render_plan(rec, sched, base_prompt=args.base_prompt, steps=args.steps, cfg=args.cfg,
                             beat_weight=args.beat_weight)
    plan["seed"] = int(args.seed)
    with open(os.path.join(frames_dir, "_plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

    # YOLO 알파
    alpha = None; bg_static = None
    if _HAS_YOLO and yolo_model is not None:
        try:
            alpha, bg_static = build_obj_alpha_with_model(
                yolo_model, img_path, (Wt,Ht), allow_idx,
                conf=args.yolo_conf, dilate=args.yolo_mask_dilate, blur=args.yolo_mask_blur
            )
            mval = float(alpha.mean()) if alpha is not None else 0.0
            print(f"[INFO] alpha mean={mval:.6f}")
            if mval < args.alpha_min_mean:
                print(f"[WARN] alpha too small -> fallback to full-frame motion")
                alpha = None
        except Exception as e:
            print(f"[WARN] YOLO alpha failed: {e}")
            alpha = None
    if bg_static is None:
        rgb0 = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        bg_static, _ = _center_crop_resize(rgb0, (Wt,Ht))

    # 배경 베이스 프레임
    base_frames = render_base_motion_frames(img_path, plan, slots, (Wt,Ht), args.fps)

    # 인코더
    ff_proc = None
    if args.stream_ffmpeg:
        try:
            ff_proc = open_ffmpeg_writer(out_mp4, Wt, Ht, args.fps, audio_path, crf=args.ff_crf, preset=args.ff_preset)
        except Exception as e:
            print(f"[WARN] ffmpeg stream failed: {e}. Fallback to file frames.")
            ff_proc = None

    merged_frames: List[Image.Image] = []
    first = True
    frame_index_global = 0

    # 청크 처리
    for i0, i1, seg in chunk_frames(base_frames, args.chunk_size, args.chunk_overlap):
        ar_local = float(np.mean([sched["items"][k]["arou"] for k in range(i0, i1)]))
        te_local = float(np.mean([sched["items"][k]["tens"] for k in range(i0, i1)]))
        ph_local = float(np.mean([sched["items"][k]["phrase"] for k in range(i0, i1)]))
        aev_local = float(np.mean([sched["items"][k]["aev"] for k in range(i0, i1)]))
        mot = 0.5*(0.6*ar_local + 0.4*te_local) + 0.5*aev_local
        strength_i = args.ad_strength_base + args.ad_strength_gain*(mot - 0.5) + 0.10*(ph_local-0.5)
        if alpha is None:
            strength_i += 0.10
        strength_i = clip(strength_i, args.ad_strength_min, args.ad_strength_max)

        seed_i = args.seed + i0*args.seed_jitter + 1337

        out_seg = animatediff_infer(
            pipe=pipe, frames=seg,
            prompt=plan["prompt"], negative=args.neg_prompt or plan.get("negative_prompt"),
            steps=args.steps, cfg=args.cfg, seed=seed_i,
            strength=strength_i, use_depth=args.ad_use_depth, depth_scale=args.ad_depth_scale, zoe=zoe_runner
        )

        # 모션 진단
        mad = 0.0
        for n in range(1, len(out_seg)):
            prev = np.asarray(out_seg[n-1], dtype=np.int16)
            cur  = np.asarray(out_seg[n],   dtype=np.int16)
            mad += float(np.mean(np.abs(cur - prev)))
        mad /= max(1, len(out_seg)-1)
        if mad < args.mad_warn_threshold:
            print(f"[WARN] low motion MAD={mad:.3f} (strength_i={strength_i:.3f})")

        # 합성
        for j in range(len(out_seg)):
            k = i0 + j
            it = sched["items"][k]
            b = np.array(seg[j]).astype(np.uint8)
            g = np.array(out_seg[j]).astype(np.uint8)

            if args.identity_mix > 0:
                a_id = float(args.identity_mix)
                g = np.clip(g*(1.0-a_id) + b*a_id, 0, 255).astype(np.uint8)
            if args.edge_blend > 0:
                g = edge_preserve_blend(b, g, args.edge_blend)

            if alpha is not None:
                h, w = g.shape[:2]
                roll, tx, ty, scale = _affine_params(
                    i=k, fps=args.fps,
                    ar=float(it["arou"]), te=float(it["tens"]),
                    sm=float(it["smoo"]), ph=float(it["phrase"]),
                    aev=float(it["aev"])
                )
                a_w = warp_alpha_affine(alpha, w, h, roll, tx, ty, scale)

                bg = bg_static
                if bg.shape[:2] != (h, w):
                    bg = cv2.resize(bg_static, (w, h), interpolation=cv2.INTER_CUBIC)

                if args.force_fg_affine:
                    M = cv2.getRotationMatrix2D((w/2, h/2), roll, 1.0); M[:, 2] += [tx, ty]
                    g = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    M2 = cv2.getRotationMatrix2D((w/2, h/2), 0, scale)
                    g = cv2.warpAffine(g, M2, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

                g = (a_w * g.astype(np.float32) + (1.0 - a_w) * bg.astype(np.float32)).astype(np.uint8)

            out_seg[j] = Image.fromarray(g)

        if ff_proc is not None:
            start_i = 0 if first else args.chunk_overlap
            for im in out_seg[start_i:]:
                write_frame(ff_proc, im)
                if args.save_frames == "all":
                    ext = ".png" if args.image_fmt.lower()=="png" else ".jpg"
                    p = os.path.join(frames_dir, f"frame_{frame_index_global:06d}{ext}")
                    (im.save(p, compress_level=3) if ext==".png" else im.save(p, quality=90))
                frame_index_global += 1
        else:
            out_seg = out_seg if first else out_seg[args.chunk_overlap:]
            merged_frames = out_seg if first else blend_overlap(merged_frames, out_seg, 0)

        first = False
        free_torch()

    if ff_proc is not None:
        close_ffmpeg(ff_proc)
    else:
        if not _HAS_MOVIEPY:
            raise RuntimeError("moviepy not available and ffmpeg streaming disabled. Install moviepy or enable --stream_ffmpeg.")
        pngs = []
        for i, im in enumerate(merged_frames):
            p = os.path.join(frames_dir, f"_tmp_{i:06d}.jpg"); im.save(p, quality=90); pngs.append(p)
        if not pngs:
            print(f"[SKIP] no frames for {img_path}"); return
        clip_v = ImageSequenceClip(pngs, fps=args.fps)
        clip_a = AudioFileClip(audio_path)
        clip_v = clip_v.set_duration(clip_a.duration).set_audio(clip_a)
        clip_v.write_videofile(out_mp4, codec="libx264", audio_codec="aac", bitrate="4M", threads=4)
        try: clip_v.close(); clip_a.close()
        except Exception: pass
        for p in pngs:
            try: os.remove(p)
            except Exception: pass

    print(f"[OK] {out_mp4}")

# =================== Main ===================
def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", default=r"D:\music\control_sheet3.jsonl")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--record_index", type=int, default=None)
    ap.add_argument("--path_substr", default=None)
    ap.add_argument("--audio", default=None)
    ap.add_argument("--mirror_from", default=r"D:\music\place_365\data_256")
    ap.add_argument("--mirror_to",   default=r"D:\music\place_365\audio_5s")
    ap.add_argument("--mirror_out_from", default=r"D:\music\place_365\data_256")
    ap.add_argument("--mirror_out_to",   default=r"D:\music\place_365\music_video")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--size", default="512x512")
    ap.add_argument("--model_id", default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--steps", type=int, default=22)
    ap.add_argument("--cfg", type=float, default=5.5)
    ap.add_argument("--base_prompt", default="cinematic, photorealistic")

    # beat vs feel
    ap.add_argument("--beat_weight", type=float, default=0.20)

    # AnimateDiff
    ap.add_argument("--ad_adapter_id", default="guoyww/animatediff-motion-adapter-v1-5-2")
    ap.add_argument("--ad_strength_base", type=float, default=0.26)
    ap.add_argument("--ad_strength_gain", type=float, default=0.28)
    ap.add_argument("--ad_strength_min", type=float, default=0.16)
    ap.add_argument("--ad_strength_max", type=float, default=0.55)
    ap.add_argument("--ad_use_depth", action="store_true")
    ap.add_argument("--ad_depth_scale", type=float, default=0.9)
    ap.add_argument("--neg_prompt", default="low quality, artifacts, text, watermark")

    # chunk
    ap.add_argument("--chunk_size", type=int, default=24)
    ap.add_argument("--chunk_overlap", type=int, default=4)

    # frame dump
    ap.add_argument("--save_base", choices=["none","all"], default="none")
    ap.add_argument("--save_frames", choices=["none","all"], default="none")
    ap.add_argument("--image_fmt", choices=["jpg","png"], default="jpg")

    # streaming encode
    ap.add_argument("--stream_ffmpeg", action="store_true")
    ap.add_argument("--ff_crf", type=int, default=20)
    ap.add_argument("--ff_preset", default="veryfast")

    # preservation
    ap.add_argument("--edge_blend", type=float, default=0.35)
    ap.add_argument("--identity_mix", type=float, default=0.10)

    # mask safety
    ap.add_argument("--alpha_min_mean", type=float, default=0.01)
    # motion diagnostic
    ap.add_argument("--mad_warn_threshold", type=float, default=0.8)

    # motion forcing
    ap.add_argument("--affine_gain", type=float, default=1.0)
    ap.add_argument("--seed_jitter", type=int, default=17)
    ap.add_argument("--force_fg_affine", action="store_true")
    ap.add_argument("--base_disable_affine", action="store_true")

    # YOLO seg + COCO
    ap.add_argument("--yolo_weights", default="yolo11m-seg.pt")
    ap.add_argument("--yolo_conf", type=float, default=0.25)
    ap.add_argument("--yolo_mask_dilate", type=int, default=5)
    ap.add_argument("--yolo_mask_blur", type=int, default=9)
    ap.add_argument("--coco_yaml", default=None)
    ap.add_argument("--object_mode", choices=["dynamic","all","custom"], default="dynamic")
    ap.add_argument("--object_names", default="")

    args = ap.parse_args()
    ARGS = args

    recs = pick_records(args.control)
    if not recs: raise RuntimeError("no records in control_sheet")

    # single-load AD
    if not _HAS_AD:
        raise RuntimeError("AnimateDiff not installed. pip install -U diffusers accelerate transformers safetensors")
    dtype = torch.float16 if ("cuda" in args.device and _HAS_AD and torch.cuda.is_available()) else torch.float32
    pipe = build_ad_pipe(args.ad_adapter_id, args.model_id, args.device, dtype, use_depth=args.ad_use_depth)

    # single-load YOLO
    yolo_model = None
    allow_idx = None
    if _HAS_YOLO:
        try:
            yolo_model = YOLO(args.yolo_weights)
            names_map = _load_coco_names(args.coco_yaml, getattr(yolo_model, "names", None))
            allow_idx = _build_allow_idx(names_map, args.object_mode, args.object_names)
        except Exception as e:
            print(f"[WARN] YOLO load failed: {e}")
            yolo_model = None
            allow_idx = None
    else:
        print("[WARN] ultralytics not installed; running without object masks.")

    # Zoe
    zoe_runner = None
    if args.ad_use_depth and _HAS_CN:
        try:
            zoe_runner = ZoeDetector.from_pretrained("lllyasviel/Annotators").to(args.device)
        except Exception:
            zoe_runner = None

    # iterate
    if args.path_substr:
        sel = [r for r in recs if args.path_substr in (r.get("path") or "")]
        if not sel:
            print(f"[SKIP] no match for path_substr: {args.path_substr}")
        elif _has_any_input(sel[0], args):
            process_one(sel[0], args, pipe, zoe_runner, yolo_model, allow_idx)
        else:
            print(f"[SKIP] no jpg and no wav for record: {sel[0].get('path')}")
    elif args.record_index is not None:
        if 0 <= args.record_index < len(recs):
            r = recs[args.record_index]
            if _has_any_input(r, args):
                process_one(r, args, pipe, zoe_runner, yolo_model, allow_idx)
            else:
                print(f"[SKIP] no jpg and no wav for record: {r.get('path')}")
        else:
            raise RuntimeError("record_index out of range")
    else:
        print(f"[INFO] batch processing {len(recs)} records with single AD/YOLO instances")
        for r in recs:
            if not _has_any_input(r, args):
                print(f"[SKIP] no jpg and no wav for record: {r.get('path')}")
                continue
            try:
                process_one(r, args, pipe, zoe_runner, yolo_model, allow_idx)
            except Exception as e:
                print(f"[ERR] {r.get('path')}: {e}")

    # cleanup
    try:
        pipe.to("cpu"); del pipe
        if zoe_runner is not None:
            try: zoe_runner.to("cpu")
            except: pass
        del zoe_runner
    except Exception: pass
    free_torch()

if __name__ == "__main__":
    main()