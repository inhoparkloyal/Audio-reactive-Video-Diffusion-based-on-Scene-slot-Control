import os, sys, json, math, argparse, gc, subprocess
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
from PIL import Image
import cv2
import librosa
import random
try:
    from moviepy.editor import ImageSequenceClip, AudioFileClip
    _HAS_MOVIEPY = True
except Exception:
    _HAS_MOVIEPY = False

try:
    import torch
except Exception as e:
    print(f"[FATAL] torch not available: {e}", file=sys.stderr); raise

_HAS_SVD, SVDPipe = False, None
try:
    from diffusers import StableVideoDiffusionPipeline as SVDPipe
    _HAS_SVD = True
except Exception as e1:
    try:
        from diffusers.pipelines.stable_video_diffusion.pipeline_stable_video_diffusion import (
            StableVideoDiffusionPipeline as SVDPipe
        )
        _HAS_SVD = True
    except Exception as e2:
        import diffusers
        print(f"[SVD import error] diffusers={diffusers.__version__} -> {e1} / {e2}", file=sys.stderr)
        SVDPipe = None
        _HAS_SVD = False

# =================== Utils ===================
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def clip(x, a, b): return a if x < a else b if x > b else x
def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln: yield json.loads(ln)

def is_done(path: str, min_bytes: int) -> bool:
    try:
        return os.path.isfile(path) and os.path.getsize(path) >= max(1, min_bytes)
    except Exception:
        return False

def free_torch():
    try:
        if torch.cuda.is_available(): torch.cuda.synchronize()
    except Exception: pass
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.ipc_collect()
    except Exception: pass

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

def resolve_audio_path(rec: Dict[str, Any], override_audio: Optional[str],
                       mirror_from: Optional[str], mirror_to: Optional[str]) -> str:
    p = _probe_audio_path_fast(rec.get("path"), override_audio, mirror_from, mirror_to)
    if p is None: raise RuntimeError("audio not found")
    return p
    

# =================== Color / Tone helpers ===================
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
    h = hsv[...,0] * (360.0/180.0); h = (h + deg) % 360.0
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

# =================== Audio features ===================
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
    phrase = _norm01(_smooth(arou_f, win=K))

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
    return {"meta": {"fps": fps, "duration": float(T), "tempo_est": float(tempo_est),
                     "beat_eps": float(beat_eps), "win": int(win),
                     "beat_times": [float(x) for x in beats.tolist()]},
            "items": items}

# =================== Motion trajectory ===================
def _gauss_impulses(t: np.ndarray, centers: np.ndarray, sigma: float, weights: Optional[np.ndarray]=None):
    if centers.size == 0: return np.zeros_like(t, dtype=np.float32)
    out = np.zeros_like(t, dtype=np.float32)
    inv2s2 = 1.0/(2.0*sigma*sigma + 1e-9)
    for i, c in enumerate(centers):
        w = 1.0 if weights is None else float(weights[i])
        out += w * np.exp(-(t - c)*(t - c) * inv2s2)
    return out

def build_motion_traj(schedule: Dict[str, Any],
                      fps: int,
                      aev_gain: float=1.4, ar_gain: float=1.0, te_gain: float=1.0,
                      g_tx: float=1.6, g_ty: float=1.6, g_rot: float=1.3, g_scale: float=1.2,
                      f_rot: float=0.20, beat_sigma: float=0.06,
                      svd_motion_min: int=80, svd_motion_max: int=170,
                      svd_noise_min: float=0.16, svd_noise_max: float=0.32,
                      time_sig: int=4,
                      rho_t: float=0.965, rho_r: float=0.96, rho_s: float=0.975,
                      dir_omega: float=1.2,      # 오디오-구동 헤딩 회전 속도 [rad/s]
                      dir_beta: float=2.4,       # tanh 민감도
                      lfo_tran: float=1.0,       # 저주파 평행이동 LFO
                      lfo_rot: float=0.7,        # 저주파 회전 LFO
                      lfo_scl: float=0.6         # 저주파 스케일 LFO
                      ) -> Dict[str, Any]:
    """
    입력: schedule["items"]에 t, aev, arou, tens, vali, smoo, phrase, on_beat가 있어야 함.
    출력: 프레임별 tx, ty, theta, scale, motion_bucket, noise, bars.
    """
    import math
    import numpy as np

    items = schedule["items"]
    N = len(items)
    if N == 0 or fps <= 0:
        return {"t": [], "tx": [], "ty": [], "theta": [], "scale": [],
                "motion_bucket": [], "noise": [], "bars": []}

    t   = np.asarray([it["t"]     for it in items], np.float32)
    aev = np.asarray([it["aev"]   for it in items], np.float32)
    ar  = np.asarray([it["arou"]  for it in items], np.float32)
    te  = np.asarray([it["tens"]  for it in items], np.float32)
    va  = np.asarray([it["vali"]  for it in items], np.float32)
    ph  = np.asarray([it["phrase"]for it in items], np.float32)
    ob  = np.asarray([it.get("on_beat",0) for it in items], np.int32)

    # 비트 타임스탬프(없어도 OK)
    beat_times = t[ob > 0.5]
    # 가우시안 임펄스(초 단위 sigma)
    def gauss_impulses(tt, centers, sigma, weights=None):
        if centers.size == 0: return np.zeros_like(tt, np.float32)
        out = np.zeros_like(tt, np.float32)
        inv2s2 = 1.0/(2.0*sigma*sigma + 1e-9)
        if weights is None:
            for c in centers: out += np.exp(-(tt-c)*(tt-c)*inv2s2)
        else:
            for i, c in enumerate(centers): out += float(weights[i]) * np.exp(-(tt-c)*(tt-c)*inv2s2)
        return out

    # 비트 가중은 AEV 기준
    w_bt = None
    if beat_times.size > 0:
        idx = np.clip((beat_times * fps).astype(int), 0, N-1)
        w_bt = 0.4 + 0.6 * aev[idx]
    imp = gauss_impulses(t, beat_times, sigma=beat_sigma, weights=w_bt)

    # 모션 에너지(센터) 0~1
    wsum = aev_gain + ar_gain + te_gain + 1e-9
    m = (aev_gain*aev + ar_gain*ar + te_gain*te) / wsum

    # 1D 스무딩
    def smooth1d(x, win):
        win = max(1, int(win))
        if win == 1: return x.astype(np.float32)
        k = np.ones(win, np.float32) / float(win)
        return np.convolve(x.astype(np.float32), k, mode="same")

    # 방향 유도 신호: 스펙트럴 변화 대용으로 ar, phrase 미분 사용
    win_s = max(3, int(0.25*fps))
    ar_s  = smooth1d(ar,  win_s)
    ph_s  = smooth1d(ph,  win_s)
    d_ar  = np.gradient(ar_s)
    d_ph  = np.gradient(ph_s)
    dir_sig = 0.7*d_ar + 0.3*d_ph
    dir_sig -= np.mean(dir_sig)
    # 크기 제한
    dir_sig = np.tanh(dir_beta * dir_sig)

    # 상태 변수(감쇠 적분기)
    tx = np.zeros(N, np.float32)
    ty = np.zeros(N, np.float32)
    th = np.zeros(N, np.float32)
    sc = np.ones (N, np.float32)

    dt = 1.0 / float(fps)
    angle = 0.0

    for k in range(N):
        # 느린 LFO들
        lfo_x = lfo_tran * (0.6*np.sin(2*math.pi*0.05*t[k]) + 0.4*np.sin(2*math.pi*0.013*t[k]+0.3))
        lfo_y = lfo_tran * (0.6*np.cos(2*math.pi*0.043*t[k]+0.2) + 0.4*np.sin(2*math.pi*0.017*t[k]))
        lfo_th = lfo_rot * np.sin(2*math.pi*f_rot*t[k])
        lfo_sc = lfo_scl * 0.01*np.sin(2*math.pi*0.033*t[k])

        # 오디오-구동 헤딩 갱신
        angle += (dir_omega * dt) * (0.35 + 0.65*ph[k]) * dir_sig[k]
        # 비트 순간에는 현재 방향으로 약간 더 밀기
        if imp[k] > 0.25:
            angle += 0.10 * (0.35*te[k] + 0.20*abs(va[k]-0.5) + 0.45*aev[k]) * np.sign(dir_sig[k])

        ux, uy = math.cos(angle), math.sin(angle)

        # 임펄스 크기: 음악 에너지와 AEV 결합
        amp = (0.55*m[k] + 0.45*aev[k])

        # 가속 성분
        ax = (lfo_x + imp[k]*amp) * g_tx
        ay = (lfo_y + imp[k]*amp) * g_ty
        a_th = (lfo_th + 0.5*imp[k]*(va[k]-0.5)) * g_rot
        a_sc = (lfo_sc + 0.25*imp[k]*amp) * g_scale

        # 진행 방향 투영
        ax_dir = ax * ux
        ay_dir = ay * uy

        # 상태 업데이트(감쇠 적분)
        tx[k] = (tx[k-1] if k>0 else 0.0)*rho_t + ax_dir
        ty[k] = (ty[k-1] if k>0 else 0.0)*rho_t + ay_dir
        th[k] = (th[k-1] if k>0 else 0.0)*rho_r + a_th
        sc[k] = (sc[k-1] if k>0 else 1.0)*rho_s + a_sc

    # 스케일 중앙 정렬
    sc = 1.0 + (sc - float(np.mean(sc)))

    # 바 단위 DC 제거 및 SVD 파라미터 고정
    bars = []
    if beat_times.size >= 2:
        # time_sig 비트 = 1 bar. 경계 인덱스 계산
        b_idx = (beat_times * fps).astype(int)
        b_idx = np.clip(b_idx, 0, N-1)
        # bar 구간 생성
        for b in range(0, len(b_idx), time_sig):
            i0 = int(b_idx[b])
            i1 = int(b_idx[b+time_sig] if b+time_sig < len(b_idx) else N)
            if i1 - i0 < 2: continue
            tx[i0:i1] -= float(np.mean(tx[i0:i1]))
            ty[i0:i1] -= float(np.mean(ty[i0:i1]))
            mot_bar = float(np.mean(m[i0:i1]))
            mb = int(round(svd_motion_min + mot_bar*(svd_motion_max - svd_motion_min)))
            nz = float(svd_noise_min + mot_bar*(svd_noise_max - svd_noise_min))
            bars.append((i0, i1, mb, nz))
    else:
        # 비트가 없으면 1초 단위
        step = int(max(1, fps))
        for i0 in range(0, N, step):
            i1 = min(N, i0+step)
            if i1 - i0 < 2: continue
            tx[i0:i1] -= float(np.mean(tx[i0:i1]))
            ty[i0:i1] -= float(np.mean(ty[i0:i1]))
            mot_bar = float(np.mean(m[i0:i1]))
            mb = int(round(svd_motion_min + mot_bar*(svd_motion_max - svd_motion_min)))
            nz = float(svd_noise_min + mot_bar*(svd_noise_max - svd_noise_min))
            bars.append((i0, i1, mb, nz))

    # 바별 고정값을 프레임 배열로 확장
    motion_bucket = np.zeros(N, np.int32)
    noise = np.zeros(N, np.float32)
    for (i0, i1, mb, nz) in bars:
        motion_bucket[i0:i1] = int(mb)
        noise[i0:i1] = float(nz)
    # 남은 구간(초기 바 이전)이 있으면 채움
    if len(bars) > 0 and bars[0][0] > 0:
        mb0, nz0 = bars[0][2], bars[0][3]
        motion_bucket[:bars[0][0]] = int(mb0); noise[:bars[0][0]] = float(nz0)
    elif len(bars) == 0:
        motion_bucket[:] = int(round(0.5*(svd_motion_min+svd_motion_max)))
        noise[:] = float(0.5*(svd_noise_min+svd_noise_max))

    return {
        "t": t.tolist(),
        "tx": tx.tolist(),
        "ty": ty.tolist(),
        "theta": th.tolist(),
        "scale": sc.tolist(),
        "motion_bucket": [int(x) for x in motion_bucket.tolist()],
        "noise": noise.tolist(),
        "bars": bars
    }

# =================== Absolute warp ===================
def warp_abs(img_rgb: np.ndarray, tx: float, ty: float, theta_deg: float, scale: float) -> np.ndarray:
    H, W = img_rgb.shape[:2]
    M = cv2.getRotationMatrix2D((W/2, H/2), float(theta_deg), float(scale))
    M[:,2] += [float(tx), float(ty)]
    return cv2.warpAffine(img_rgb, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

# =================== SVD build + infer ===================
def build_svd_pipe(model_id, device, dtype):
    if not _HAS_SVD or SVDPipe is None:
        raise RuntimeError("StableVideoDiffusionPipeline import failed.")
    pipe = SVDPipe.from_pretrained(model_id, torch_dtype=dtype)
    try: pipe.enable_attention_slicing()
    except: pass
    try:
        if device.startswith("cuda"): pipe.enable_sequential_cpu_offload()
        else: pipe.to(device)
    except Exception:
        pipe.to(device)
    return pipe

def svd_infer(pipe, init_image: Image.Image, num_frames: int, steps: int,
              noise: float, seed: int, fps: int, motion_bucket: Optional[int], decode_chunk_size: int = 1):
    generator = torch.Generator(device=pipe._execution_device).manual_seed(int(seed))
    kwargs = dict(
        image=init_image,
        num_frames=int(num_frames),
        num_inference_steps=int(steps),
        decode_chunk_size=int(decode_chunk_size),
        noise_aug_strength=float(noise),
        generator=generator,
        fps=int(fps),
    )
    if motion_bucket is not None:
        kwargs["motion_bucket_id"] = int(motion_bucket)
    with torch.inference_mode():
        out = pipe(**kwargs)
    frames = []
    for f in out.frames[0]:
        frames.append(Image.fromarray(f) if not isinstance(f, Image.Image) else f)
    return frames

# =================== FFmpeg ===================
def _find_ffmpeg(user_exe: Optional[str]):
    if user_exe:
        return user_exe
    from shutil import which
    p = which("ffmpeg")
    if p: return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

def open_ffmpeg_writer(out_mp4, W, H, fps, audio_path, crf=20, preset="veryfast", ffmpeg_exe=None):
    ffexe = _find_ffmpeg(ffmpeg_exe)
    if ffexe is None:
        raise RuntimeError("ffmpeg not found. set --ffmpeg_exe or install ffmpeg.")
    cmd = [
        ffexe, "-y",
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

# =================== Plots ===================
def save_emotion_plot(frames_dir: str, stem: str, schedule: Dict[str,Any]):
    try:
        import matplotlib.pyplot as plt, numpy as np
        t = [it["t"] for it in schedule["items"]]
        aev  = [it["aev"]  for it in schedule["items"]]
        arou = [it["arou"] for it in schedule["items"]]
        tens = [it["tens"] for it in schedule["items"]]
        phr  = [it["phrase"] for it in schedule["items"]]
        ob   = [it["on_beat"] for it in schedule["items"]]
        t = np.array(t); ob = np.array(ob)
        plt.figure(figsize=(10,3.2))
        plt.plot(t, aev,  label="AEV", linewidth=1.1)
        plt.plot(t, arou, label="Arousal", linewidth=1.0)
        plt.plot(t, tens, label="Tension", linewidth=1.0)
        plt.plot(t, phr,  label="Phrase", linewidth=1.0)
        bt = t[ob==1]
        if bt.size>0: plt.vlines(bt, ymin=0, ymax=1, alpha=0.12)
        plt.xlabel("Time (s)"); plt.ylabel("Norm"); plt.title("Audio Curves")
        plt.grid(True, linewidth=0.3); plt.legend(loc="upper right", ncol=4, fontsize=8)
        outp = os.path.join(frames_dir, f"{stem}_audio_curves.png")
        plt.tight_layout(); plt.savefig(outp, dpi=120); plt.close()
    except Exception as e:
        print(f"[WARN] emotion plot failed: {e}")

def save_motion_plot(frames_dir: str, stem: str, schedule: Dict[str,Any], traj: Dict[str,Any]):
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        t   = np.array([it["t"]    for it in schedule["items"]], dtype=np.float32)
        aev = np.array([it["aev"]  for it in schedule["items"]], dtype=np.float32)
        ar  = np.array([it["arou"] for it in schedule["items"]], dtype=np.float32)
        te  = np.array([it["tens"] for it in schedule["items"]], dtype=np.float32)
        ph  = np.array([it["phrase"] for it in schedule["items"]], dtype=np.float32)
        ob  = np.array([it["on_beat"] for it in schedule["items"]], dtype=np.int32)

        tx = np.asarray(traj.get("tx", np.zeros_like(t)))
        ty = np.asarray(traj.get("ty", np.zeros_like(t)))
        th = np.asarray(traj.get("theta", np.zeros_like(t)))
        sc = np.asarray(traj.get("scale", np.ones_like(t)))
        mb = np.asarray(traj.get("motion_bucket", np.zeros_like(t)))
        nz = np.asarray(traj.get("noise", np.zeros_like(t)))

        # 1) 오디오 감정
        plt.figure(figsize=(10,3.2))
        plt.plot(t, aev,  label="AEV")
        plt.plot(t, ar,   label="Arousal")
        plt.plot(t, te,   label="Tension")
        plt.plot(t, ph,   label="Phrase")
        # beat 마커
        bt = t[ob==1]
        if bt.size > 0: plt.vlines(bt, ymin=0, ymax=1, alpha=0.15)
        plt.ylim(0,1); plt.xlabel("Time (s)"); plt.ylabel("Norm"); plt.title("Audio Curves")
        plt.legend(loc="upper right", ncol=4, fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(frames_dir, f"{stem}_audio_curves.png"), dpi=120); plt.close()

        # 2) 트래젝터리(이동/회전/스케일)
        plt.figure(figsize=(10,3.2))
        plt.plot(t, tx, label="tx")
        plt.plot(t, ty, label="ty")
        plt.plot(t, th, label="theta")
        plt.plot(t, sc, label="scale")
        if bt.size > 0: plt.vlines(bt, ymin=min(tx.min(),ty.min(),th.min(),sc.min()),
                                   ymax=max(tx.max(),ty.max(),th.max(),sc.max()), alpha=0.08)
        plt.xlabel("Time (s)"); plt.title("Motion Trajectory")
        plt.legend(loc="upper right", ncol=4, fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(frames_dir, f"{stem}_traj.png"), dpi=120); plt.close()

        # 3) SVD 제어 파라미터
        plt.figure(figsize=(10,3.2))
        plt.step(t, mb, where="post", label="motion_bucket")
        plt.plot(t, nz, label="noise")
        if bt.size > 0: plt.vlines(bt, ymin=min(nz.min(), mb.min()), ymax=max(nz.max(), mb.max()), alpha=0.08)
        plt.xlabel("Time (s)"); plt.title("SVD Controls")
        plt.legend(loc="upper right", ncol=2, fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(frames_dir, f"{stem}_svd_ctrl.png"), dpi=120); plt.close()
    except Exception as e:
        print(f"[WARN] motion plot failed: {e}")

# =================== Processing ===================
def process_one(rec, args, pipe):
    img_path = rec.get("path")
    img_ok = bool(img_path) and os.path.isfile(img_path)
    aud_path = _probe_audio_path_fast(img_path, args.audio, args.mirror_from, args.mirror_to)
    aud_ok = aud_path is not None
    if not (img_ok and aud_ok):
        print(f"[SKIP] need both jpg & wav. img_ok={img_ok}, aud_ok={aud_ok}, path={img_path}")
        return

    stem = os.path.splitext(os.path.basename(img_path))[0]
    img_dir = os.path.dirname(img_path)

    # 목적지 경로만 계산. 아직 폴더 만들지 말 것.
    if args.mirror_out_from and args.mirror_out_to and img_dir.startswith(args.mirror_out_from):
        rel = os.path.relpath(img_dir, args.mirror_out_from)
        dest_dir = os.path.join(args.mirror_out_to, rel)
    else:
        if not args.out_dir:
            raise RuntimeError("out_dir required when mirror_out_* not provided")
        dest_dir = args.out_dir

    out_mp4 = os.path.join(dest_dir, f"{stem}.mp4")

    # 이미 생성되었으면 깔끔히 스킵
    if getattr(args, "skip_existing", False) and is_done(out_mp4, getattr(args, "min_bytes", 1024)):
        print(f"[SKIP] exists: {out_mp4}")
        return

    # 여기서부터 필요할 때만 폴더 생성
    ensure_dir(dest_dir)
    frames_dir = os.path.join(dest_dir, f"_{stem}_frames")
    ensure_dir(frames_dir)

    # prepare init image at user size (logical)
    Wt, Ht = map(int, args.size.lower().split("x"))
    rgb0 = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h0, w0 = rgb0.shape[:2]
    s = min(w0/Wt, h0/Ht); nw, nh = int(Wt*s), int(Ht*s)
    x0 = (w0 - nw)//2; y0 = (h0 - nh)//2
    crop = rgb0[y0:y0+nh, x0:x0+nw]
    if (nh, nw) != (Ht, Wt):
        crop = cv2.resize(crop, (Wt, Ht), interpolation=cv2.INTER_AREA)
    init_im = Image.fromarray(crop)
    base_ref = crop.copy()

    slots = rec.get("slots") or {}
    music = rec.get("music") or {}
    audio_cfg  = build_audio_cfg(slots, music, args.beat_weight)
    sched = make_schedule(aud_path, fps=args.fps, audio_cfg=audio_cfg)
    traj = build_motion_traj(
        schedule=sched, fps=args.fps,
        aev_gain=args.aev_gain, ar_gain=args.ar_gain, te_gain=args.te_gain,
        g_tx=args.g_tx, g_ty=args.g_ty, g_rot=args.g_rot, g_scale=args.g_scale,
        f_rot=args.f_rot, beat_sigma=args.beat_sigma,
        svd_motion_min=args.svd_motion_min, svd_motion_max=args.svd_motion_max,
        svd_noise_min=args.svd_noise_min, svd_noise_max=args.svd_noise_max,
        time_sig=args.time_sig
    )
    with open(os.path.join(frames_dir, "_schedule.json"), "w", encoding="utf-8") as f:
        json.dump(sched, f, ensure_ascii=False, indent=2)
    with open(os.path.join(frames_dir, "_traj.json"), "w", encoding="utf-8") as f:
        json.dump(traj, f, ensure_ascii=False, indent=2)
    if args.save_emotion_plot:
        save_emotion_plot(frames_dir, stem, sched)
        save_motion_plot(frames_dir, stem, sched, traj)
    if getattr(args, "save_motion_plot", False):
        pass  # (이미 위에서 저장)

    prompt, negative = build_prompt_from_slots(slots, base=args.base_prompt)
    bars = traj["bars"]
    tx_arr  = np.array(traj["tx"], dtype=np.float32)
    ty_arr  = np.array(traj["ty"], dtype=np.float32)
    th_arr  = np.array(traj["theta"], dtype=np.float32)
    sc_arr  = np.array(traj["scale"], dtype=np.float32)

    # 줌 캡
    zoom_cap = getattr(args, "zoom_cap", 0.03)
    sc_arr = 1.0 + np.clip(sc_arr - 1.0, -zoom_cap, zoom_cap)

    # 드리프트 HPF
    if getattr(args, "drift_hp_sec", 0) > 0:
        win = max(1, int(args.fps * args.drift_hp_sec))
        k = np.ones(win, np.float32) / float(win)
        tx_arr = tx_arr - np.convolve(tx_arr, k, mode="same")
        ty_arr = ty_arr - np.convolve(ty_arr, k, mode="same")

    val_arr = np.array([it["vali"] for it in sched["items"]], dtype=np.float32)
    sm_arr  = np.array([it["smoo"] for it in sched["items"]], dtype=np.float32)
    hue_primary = (slots.get("hue_primary") or ["neutral"])
    hue_primary = hue_primary[0] if isinstance(hue_primary, list) else hue_primary
    exposure_base = 0.90

    ff_proc = None
    out_w = out_h = None
    base_big = None
    sx = sy = 1.0
    merged_frames: List[Image.Image] = []
    global_idx = 0

    for bi, (i0,i1,mb,nz) in enumerate(bars):
        seg_len = int(i1 - i0)
        if seg_len <= 0: continue

        out_seg = svd_infer(pipe, init_image=init_im, num_frames=seg_len, steps=args.steps,
                            noise=nz, seed=(args.seed+bi), fps=args.fps, motion_bucket=mb)

        # detect SVD output size once
        if out_w is None or out_h is None:
            w0_svd, h0_svd = out_seg[0].size  # PIL: (W,H)
            out_w, out_h = int(w0_svd), int(h0_svd)
            base_big = cv2.resize(base_ref, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            sx = out_w / float(Wt); sy = out_h / float(Ht)
            if args.stream_ffmpeg:
                try:
                    ff_proc = open_ffmpeg_writer(out_mp4, out_w, out_h, args.fps, aud_path,
                                                 crf=args.ff_crf, preset=args.ff_preset, ffmpeg_exe=args.ffmpeg_exe)
                except Exception as e:
                    print(f"[WARN] ffmpeg stream failed: {e}. Fallback to file frames.")
                    ff_proc = None

        # motion diagnostic
        mad = 0.0
        for n in range(1, len(out_seg)):
            prev = np.asarray(out_seg[n-1], dtype=np.int16)
            cur  = np.asarray(out_seg[n],   dtype=np.int16)
            mad += float(np.mean(np.abs(cur - prev)))
        mad /= max(1, len(out_seg)-1)
        if mad < getattr(args, "mad_warn_threshold", 0.8):
            print(f"[WARN] low motion MAD={mad:.3f} at bar #{bi}")

        for j in range(seg_len):
            k = i0 + j
            gen = np.asarray(out_seg[j]).astype(np.uint8)

            # absolute warp with scaled offsets
            tx = float(tx_arr[k]) * sx
            ty = float(ty_arr[k]) * sy
            th = float(th_arr[k])
            sc = float(sc_arr[k])

            gen_w  = warp_abs(gen,     tx, ty, th, sc)
            base_w = warp_abs(base_big, tx, ty, th, sc)

            if getattr(args, "identity_mix", 0.0) > 0:
                a = float(args.identity_mix)
                gen_w = np.clip(gen_w*(1.0-a) + base_w*a, 0, 255).astype(np.uint8)
            if getattr(args, "edge_blend", 0.0) > 0:
                gen_w = edge_preserve_blend(base_w, gen_w, edge_alpha=args.edge_blend)

            exposure = exposure_base * (0.92 + 0.20*val_arr[k])
            hue_shift = (1.5 + 6.0*abs(val_arr[k]-0.5)) * math.sin(2*math.pi*k/ max(8, int(16*(0.6+0.4*sm_arr[k]))))
            gen_w = tint_rgb(gen_w, hue_primary, exposure)
            gen_w = shift_hue_rgb(gen_w, hue_shift)
            gen_w = apply_vignette(gen_w, 0.08)

            im = Image.fromarray(gen_w)
            if ff_proc is not None:
                write_frame(ff_proc, im)
            else:
                merged_frames.append(im)
            global_idx += 1

        free_torch()

    # encode
    if ff_proc is not None:
        close_ffmpeg(ff_proc)
    else:
        if not merged_frames:
            print(f"[SKIP] no frames for {img_path}")
            return
        if not _HAS_MOVIEPY:
            raise RuntimeError("moviepy not available and ffmpeg streaming disabled. Install moviepy or enable --stream_ffmpeg.")
        jpgs = []
        for i, im in enumerate(merged_frames):
            p = os.path.join(frames_dir, f"_tmp_{i:06d}.jpg"); im.save(p, quality=90); jpgs.append(p)
        clip_v = ImageSequenceClip(jpgs, fps=args.fps)
        clip_a = AudioFileClip(aud_path)
        clip_v = clip_v.set_duration(clip_a.duration).set_audio(clip_a)
        clip_v.write_videofile(out_mp4, codec="libx264", audio_codec="aac", bitrate="4M", threads=4)
        try: clip_v.close(); clip_a.close()
        except Exception: pass
        for p in jpgs:
            try: os.remove(p)
            except Exception: pass

    print(f"[OK] {out_mp4}")

def select_recs_per_dir(recs: List[Dict[str,Any]], args) -> List[Dict[str,Any]]:

    def dest_dir_for(img_dir: str) -> str:
        if args.mirror_out_from and args.mirror_out_to and img_dir.startswith(args.mirror_out_from):
            rel = os.path.relpath(img_dir, args.mirror_out_from)
            return os.path.join(args.mirror_out_to, rel)
        if args.out_dir:
            return args.out_dir
        raise RuntimeError("out_dir required when mirror_out_* not provided")

    # 폴더별 후보 모으기(+오디오 존재 확인)
    buckets: Dict[str, List[Dict[str,Any]]] = {}
    for rec in recs:
        p = rec.get("path")
        if not p or not os.path.isfile(p):
            continue
        if _probe_audio_path_fast(p, args.audio, args.mirror_from, args.mirror_to) is None:
            continue
        d = os.path.dirname(p)
        buckets.setdefault(d, []).append(rec)

    rng = random.Random(getattr(args, "seed", 123))
    selected: List[Dict[str,Any]] = []

    for img_dir, lst in buckets.items():
        lst = sorted(lst, key=lambda r: r.get("path") or "")
        if args.per_dir_policy == "random":
            rng.shuffle(lst)

        d_out = dest_dir_for(img_dir)
        os.makedirs(d_out, exist_ok=True)

        # 이미 완성된 mp4 개수 집계(파일 크기 기준)
        done_count = 0
        want_count = max(0, int(args.max_per_dir))
        for rec in lst:
            stem = os.path.splitext(os.path.basename(rec["path"]))[0]
            out_mp4 = os.path.join(d_out, f"{stem}.mp4")
            if is_done(out_mp4, getattr(args, "min_bytes", 1024)):
                done_count += 1

        remaining = max(0, want_count - done_count)
        if remaining <= 0:
            print(f"[INFO] dir={img_dir} -> already has {done_count} ≥ {want_count}; skip new")
            continue

        # 아직 완성 안 된 것들만에서 남은 슬롯만 선택
        picked = []
        for rec in lst:
            if len(picked) >= remaining:
                break
            stem = os.path.splitext(os.path.basename(rec["path"]))[0]
            out_mp4 = os.path.join(d_out, f"{stem}.mp4")
            if not is_done(out_mp4, getattr(args, "min_bytes", 1024)):
                picked.append(rec)

        if picked:
            print(f"[INFO] dir={img_dir} -> done {done_count}, pick {len(picked)} (cap {want_count})")
            selected.extend(picked)
        else:
            print(f"[INFO] dir={img_dir} -> nothing to pick (done {done_count}/{want_count})")

    return selected

# =================== Main ===================
def main():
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
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--size", default="256x256")
    ap.add_argument("--svd_model_id", default="stabilityai/stable-video-diffusion-img2vid")
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--svd_decode_chunk", type=int, default=1)
    ap.add_argument("--svd_motion_min", type=int, default=80)
    ap.add_argument("--svd_motion_max", type=int, default=170)
    ap.add_argument("--svd_noise_min", type=float, default=0.16)
    ap.add_argument("--svd_noise_max", type=float, default=0.32)
    ap.add_argument("--beat_weight", type=float, default=0.20)
    ap.add_argument("--aev_gain", type=float, default=1.4)
    ap.add_argument("--ar_gain",  type=float, default=1.0)
    ap.add_argument("--te_gain",  type=float, default=1.0)
    ap.add_argument("--g_tx", type=float, default=1.5)
    ap.add_argument("--g_ty", type=float, default=1.5)
    ap.add_argument("--g_rot", type=float, default=1.4)
    ap.add_argument("--g_scale", type=float, default=1.3)
    ap.add_argument("--f_rot", type=float, default=0.20)
    ap.add_argument("--beat_sigma", type=float, default=0.06)
    ap.add_argument("--time_sig", type=int, default=4)
    ap.add_argument("--base_prompt", default="cinematic, photorealistic")
    ap.add_argument("--identity_mix", type=float, default=0.0)
    ap.add_argument("--edge_blend",   type=float, default=0.10)
    ap.add_argument("--zoom_cap", type=float, default=0.03, help="스케일 편차 최대치(±)")
    ap.add_argument("--drift_hp_sec", type=float, default=0.0, help="tx,ty 드리프트 제거 평균창 길이(초). 0=끔")

    ap.add_argument("--save_emotion_plot", action="store_true")
    ap.add_argument("--stream_ffmpeg", action="store_true")
    ap.add_argument("--ff_crf", type=int, default=20)
    ap.add_argument("--ff_preset", default="veryfast")
    ap.add_argument("--ffmpeg_exe", default=None)
    ap.add_argument("--mad_warn_threshold", type=float, default=0.8)
    ap.add_argument("--skip_existing", action="store_true", help="이미 생성된 mp4면 스킵")
    ap.add_argument("--min_bytes", type=int, default=100_000, help="완성판으로 간주할 최소 파일 크기")

    ap.add_argument("--max_per_dir", type=int, default=1, help="폴더당 최대 생성 개수")
    ap.add_argument("--per_dir_policy", choices=["first","random"], default="random",
                    help="폴더 내 선택 정책: 파일명 순(first) / 무작위(random, seed 기반)")

    args = ap.parse_args()
    recs = [rec for rec in read_jsonl(args.control)]
    if not recs: raise RuntimeError("no records in control_sheet")
    if not _HAS_SVD: raise RuntimeError("StableVideoDiffusionPipeline import failed.")

    dtype = torch.float16 if (torch.cuda.is_available()) else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = build_svd_pipe(args.svd_model_id, device=device, dtype=dtype)

    if args.path_substr:
        sel = [r for r in recs if args.path_substr in (r.get("path") or "")]
        if not sel: raise RuntimeError(f"path_substr not found: {args.path_substr}")
        process_one(sel[0], args, pipe)
    elif args.record_index is not None:
        if args.record_index < 0 or args.record_index >= len(recs):
            raise RuntimeError("record_index out of range")
        process_one(recs[args.record_index], args, pipe)
    else:
        # ▼ 폴더별 최대 N개로 제한
        todo = select_recs_per_dir(recs, args)
        if not todo:
            print("[INFO] nothing to process after per-dir filtering")
        else:
            print(f"[INFO] batch processing {len(todo)} records (per-dir capped) with a single SVD instance")
            for r in todo:
                try: process_one(r, args, pipe)
                except Exception as e: print(f"[ERR] {r.get('path')}: {e}")

    try:
        pipe.to("cpu"); del pipe
    except Exception: pass
    free_torch()

if __name__ == "__main__":
    main()