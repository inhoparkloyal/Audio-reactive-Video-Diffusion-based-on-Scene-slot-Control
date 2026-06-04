# make_plan_jsons.py
import os, sys, json, argparse, random
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import librosa

# ---------- utils ----------
def ensure_dir(p): 
    if p: os.makedirs(p, exist_ok=True)

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln: yield json.loads(ln)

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

# ---------- audio features ----------
KRUMHANSL_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88], dtype=np.float32)
KRUMHANSL_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17], dtype=np.float32)
def _softsig(x): return 1/(1+np.exp(-x))
def _smooth(x, win=21):
    if win <= 1: return x
    k = np.ones(win, dtype=np.float32)/float(win)
    return np.convolve(x, k, mode="same")
def _norm01(z):
    a, b = np.percentile(z, [5,95]); return np.clip((z-a)/(b-a+1e-9),0,1).astype(np.float32)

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
    sc, rms, zcr, flux, chroma = sc[:L], rms[:L], zcr[:L], flux[:L], chroma[:,:L]

    maj_scores = np.stack([np.dot(chroma.T, np.roll(KRUMHANSL_MAJOR, k)) for k in range(12)], axis=1)
    min_scores = np.stack([np.dot(chroma.T, np.roll(KRUMHANSL_MINOR, k)) for k in range(12)], axis=1)
    mode_prob  = _softsig((maj_scores.max(1)-min_scores.max(1)) / (np.std(maj_scores.max(1)-min_scores.max(1))+1e-8))

    def nz(x):
        p5,p95 = np.percentile(x,[5,95])
        if not np.isfinite(p5) or not np.isfinite(p95) or p95<=p5: return np.zeros_like(x, np.float32)
        return np.clip((x-p5)/(p95-p5),0,1).astype(np.float32)

    rms_n, sc_n, zcr_n, flux_n = nz(rms), nz(sc), nz(zcr), nz(flux)
    arousal = np.clip(0.50*rms_n + 0.35*flux_n + 0.15*sc_n, 0, 1)
    valence = np.clip(0.55*mode_prob + 0.25*sc_n + 0.20*(1.0-zcr_n), 0, 1)
    tension = np.clip(0.55*(1.0*valence) + 0.45*flux_n, 0, 1)
    smooth  = np.clip(1.0 - _norm01(np.gradient(rms_n)), 0, 1)
    t = librosa.frames_to_time(np.arange(L), sr=sr, hop_length=hop_len).astype(np.float32)
    return t, arousal, valence, tension, smooth

def _safe_beat_track(y, sr, onset_env=None, tempo_hint: Optional[float]=None):
    try:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, onset_envelope=onset_env,
                                               bpm=tempo_hint if tempo_hint else None, units="time")
    except TypeError:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, onset_envelope=onset_env,
                                               start_bpm=tempo_hint if tempo_hint else None, units="time")
    tempo = float(np.asarray(tempo).reshape(-1)[0])
    return tempo, np.asarray(beats, dtype=np.float32)

def build_audio_cfg(slots: Dict[str,Any], music: Dict[str,Any], beat_weight: float) -> Dict[str,Any]:
    tempo_bpm = music.get("tempo_bpm", None)
    tempo_hint = float(tempo_bpm) if tempo_bpm else None
    energy = float(music.get("energy", 0.5))
    rhythm = int(music.get("rhythm_density", 3))
    w_p = max(0.2, min(0.8, 0.5 + 0.1*(rhythm-3))); w_h = 1.0 - w_p
    onset_boost = (0.10 + 0.25 * ((rhythm-1)/4.0)) * max(0.0, min(1.0, beat_weight))
    beat_eps_scale = (0.06 if rhythm >= 4 else 0.10) * max(0.2, min(1.0, beat_weight*1.0 + 0.2))
    smooth_mul = 1.25 if music.get("reverb_room","room") == "hall" else (1.05 if music.get("reverb_room","room")=="room" else 0.9)
    aev_gamma = 1.0 if energy >= 0.6 else 1.12
    return {"w_h":w_h,"w_p":w_p,"onset_boost":onset_boost,"tempo_hint":tempo_hint,
            "beat_eps_scale":beat_eps_scale,"smooth_mul":smooth_mul,"aev_gamma":aev_gamma}

def make_schedule(audio_path: str, fps: int, audio_cfg: Dict[str, Any],
                  sr_target: Optional[int]=None) -> Dict[str,Any]:
    y, sr = librosa.load(audio_path, sr=sr_target, mono=True)
    T = len(y)/sr; n_frames = int(np.ceil(T*fps))
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_t = librosa.times_like(onset_env, sr=sr)
    y_h, y_p = librosa.effects.hpss(y)
    mel_h = librosa.feature.melspectrogram(y=y_h, sr=sr, n_mels=64)
    mel_p = librosa.feature.melspectrogram(y=y_p, sr=sr, n_mels=64)
    e_h = librosa.power_to_db(mel_h+1e-9).mean(0)
    e_p = librosa.power_to_db(mel_p+1e-9).mean(0)
    t_mel = librosa.frames_to_time(np.arange(len(e_h)), sr=sr)

    eh, ep, onset_n = _norm01(e_h), _norm01(e_p), _norm01(onset_env)
    w_h, w_p = audio_cfg["w_h"], audio_cfg["w_p"]
    win = min(15, max(3, int(round(11 * audio_cfg["smooth_mul"]))))
    e = _smooth(w_h*eh + w_p*ep, win=win)
    onset_boost_curve = np.interp(t_mel, onset_t, onset_n, left=0, right=0)
    e = np.clip(e + audio_cfg["onset_boost"] * onset_boost_curve, 0, 1)

    times = np.arange(n_frames) / fps
    aev = np.power(np.interp(times, t_mel, e, left=e[0], right=e[-1]), audio_cfg["aev_gamma"])

    tempo_est, beats = _safe_beat_track(y, sr, onset_env=onset_env, tempo_hint=audio_cfg.get("tempo_hint"))
    beat_eps = (60.0 / (audio_cfg.get("tempo_hint") or tempo_est)) * audio_cfg["beat_eps_scale"]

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
    phrase = _norm01(_smooth(arou_f, win=max(3,int(1.5*fps))))

    items = [{"t": float(t), "aev": float(aev[i]), "on_beat": int(beat_flags[i]),
              "arou": float(arou_f[i]), "vali": float(vali_f[i]), "tens": float(tens_f[i]),
              "smoo": float(smoo_f[i]), "phrase": float(phrase[i])} for i,t in enumerate(times)]
    return {"meta":{"fps":fps,"duration":float(T),"tempo_est":float(tempo_est),
                    "beat_eps":float(beat_eps),"win":int(win),
                    "beat_times":[float(x) for x in beats.tolist()]},
            "items": items}

# ---------- motion ----------
def build_motion_traj(schedule: Dict[str,Any], fps: int,
                      aev_gain: float=1.4, ar_gain: float=1.0, te_gain: float=1.0,
                      g_tx: float=1.6, g_ty: float=1.6, g_rot: float=1.3, g_scale: float=1.2,
                      f_rot: float=0.20, beat_sigma: float=0.06,
                      svd_motion_min: int=80, svd_motion_max: int=170,
                      svd_noise_min: float=0.16, svd_noise_max: float=0.32,
                      time_sig: int=4,
                      rho_t: float=0.965, rho_r: float=0.96, rho_s: float=0.975,
                      dir_omega: float=1.2, dir_beta: float=2.4,
                      lfo_tran: float=1.0, lfo_rot: float=0.7, lfo_scl: float=0.6) -> Dict[str,Any]:
    import math
    it = schedule["items"]; N = len(it)
    if N==0 or fps<=0:
        return {"t": [], "tx": [], "ty": [], "theta": [], "scale": [], "motion_bucket": [], "noise": [], "bars": []}
    t   = np.asarray([x["t"] for x in it], np.float32)
    aev = np.asarray([x["aev"] for x in it], np.float32)
    ar  = np.asarray([x["arou"] for x in it], np.float32)
    te  = np.asarray([x["tens"] for x in it], np.float32)
    va  = np.asarray([x["vali"] for x in it], np.float32)
    ph  = np.asarray([x["phrase"] for x in it], np.float32)
    ob  = np.asarray([x["on_beat"] for x in it], np.int32)

    beat_times = t[ob>0.5]
    def gauss_impulses(tt, centers, sigma, weights=None):
        if centers.size==0: return np.zeros_like(tt, np.float32)
        out = np.zeros_like(tt, np.float32); inv2s2 = 1.0/(2.0*sigma*sigma+1e-9)
        if weights is None:
            for c in centers: out += np.exp(-(tt-c)*(tt-c)*inv2s2)
        else:
            for i,c in enumerate(centers): out += float(weights[i])*np.exp(-(tt-c)*(tt-c)*inv2s2)
        return out
    w_bt = None
    if beat_times.size>0:
        idx = np.clip((beat_times*fps).astype(int), 0, N-1)
        w_bt = 0.4 + 0.6 * aev[idx]
    imp = gauss_impulses(t, beat_times, sigma=beat_sigma, weights=w_bt)

    m = (aev_gain*aev + ar_gain*ar + te_gain*te) / (aev_gain+ar_gain+te_gain+1e-9)
    def smooth1d(x, win):
        win = max(1, int(win))
        if win==1: return x.astype(np.float32)
        k = np.ones(win, np.float32)/float(win)
        return np.convolve(x.astype(np.float32), k, mode="same")
    win_s = max(3, int(0.25*fps))
    dir_sig = np.tanh(dir_beta*(0.7*np.gradient(smooth1d(ar,win_s)) + 0.3*np.gradient(smooth1d(ph,win_s))))
    tx = np.zeros(N, np.float32); ty = np.zeros(N, np.float32)
    th = np.zeros(N, np.float32); sc = np.ones (N, np.float32)
    dt = 1.0/float(fps); angle = 0.0
    for k in range(N):
        lfo_x = lfo_tran * (0.6*np.sin(2*np.pi*0.05*t[k]) + 0.4*np.sin(2*np.pi*0.013*t[k]+0.3))
        lfo_y = lfo_tran * (0.6*np.cos(2*np.pi*0.043*t[k]+0.2) + 0.4*np.sin(2*np.pi*0.017*t[k]))
        lfo_th = lfo_rot * np.sin(2*np.pi*f_rot*t[k])
        lfo_sc = lfo_scl * 0.01*np.sin(2*np.pi*0.033*t[k])
        angle += (dir_omega*dt)*(0.35+0.65*ph[k])*dir_sig[k]
        if imp[k] > 0.25:
            angle += 0.10*(0.35*te[k] + 0.20*abs(va[k]-0.5) + 0.45*aev[k]) * np.sign(dir_sig[k])
        ux, uy = np.cos(angle), np.sin(angle)
        amp = (0.55*m[k] + 0.45*aev[k])
        ax = (lfo_x + imp[k]*amp) * g_tx
        ay = (lfo_y + imp[k]*amp) * g_ty
        a_th = (lfo_th + 0.5*imp[k]*(va[k]-0.5)) * g_rot
        a_sc = (lfo_sc + 0.25*imp[k]*amp) * g_scale
        tx[k] = (tx[k-1] if k>0 else 0.0)*rho_t + ax * ux
        ty[k] = (ty[k-1] if k>0 else 0.0)*rho_t + ay * uy
        th[k] = (th[k-1] if k>0 else 0.0)*rho_r + a_th
        sc[k] = (sc[k-1] if k>0 else 1.0)*rho_s + a_sc
    sc = 1.0 + (sc - float(np.mean(sc)))

    bars = []
    if beat_times.size>=2:
        b_idx = np.clip((beat_times*fps).astype(int), 0, N-1)
        for b in range(0, len(b_idx), time_sig):
            i0 = int(b_idx[b]); i1 = int(b_idx[b+time_sig] if b+time_sig<len(b_idx) else N)
            if i1-i0<2: continue
            tx[i0:i1] -= float(np.mean(tx[i0:i1])); ty[i0:i1] -= float(np.mean(ty[i0:i1]))
            mot_bar = float(np.mean(m[i0:i1]))
            mb = int(round(svd_motion_min + mot_bar*(svd_motion_max - svd_motion_min)))
            nz = float(svd_noise_min + mot_bar*(svd_noise_max - svd_noise_min))
            bars.append((i0,i1,mb,nz))
    else:
        step = int(max(1,fps))
        for i0 in range(0,N,step):
            i1 = min(N, i0+step)
            if i1-i0<2: continue
            tx[i0:i1] -= float(np.mean(tx[i0:i1])); ty[i0:i1] -= float(np.mean(ty[i0:i1]))
            mot_bar = float(np.mean(m[i0:i1]))
            mb = int(round(svd_motion_min + mot_bar*(svd_motion_max - svd_motion_min)))
            nz = float(svd_noise_min + mot_bar*(svd_noise_max - svd_noise_min))
            bars.append((i0,i1,mb,nz))

    motion_bucket = np.zeros(N, np.int32); noise = np.zeros(N, np.float32)
    for (i0,i1,mb,nz) in bars:
        motion_bucket[i0:i1] = int(mb); noise[i0:i1] = float(nz)
    if len(bars)>0 and bars[0][0]>0:
        mb0, nz0 = bars[0][2], bars[0][3]
        motion_bucket[:bars[0][0]] = int(mb0); noise[:bars[0][0]] = float(nz0)
    elif len(bars)==0:
        motion_bucket[:] = int(round(0.5*(svd_motion_min+svd_motion_max)))
        noise[:] = float(0.5*(svd_noise_min+svd_noise_max))

    return {"t": t.tolist(), "tx": tx.tolist(), "ty": ty.tolist(),
            "theta": th.tolist(), "scale": sc.tolist(),
            "motion_bucket": [int(x) for x in motion_bucket.tolist()],
            "noise": noise.tolist(), "bars": bars}

# ---------- plots (optional) ----------
def save_emotion_plot(frames_dir: str, stem: str, schedule: Dict[str,Any]):
    try:
        import matplotlib.pyplot as plt, numpy as np
        t = np.array([it["t"] for it in schedule["items"]])
        aev  = [it["aev"] for it in schedule["items"]]
        arou = [it["arou"] for it in schedule["items"]]
        tens = [it["tens"] for it in schedule["items"]]
        phr  = [it["phrase"] for it in schedule["items"]]
        ob   = np.array([it["on_beat"] for it in schedule["items"]])
        plt.figure(figsize=(10,3.2))
        plt.plot(t,aev,label="AEV"); plt.plot(t,arou,label="Arousal"); plt.plot(t,tens,label="Tension"); plt.plot(t,phr,label="Phrase")
        bt = t[ob==1]; 
        if bt.size>0: plt.vlines(bt,0,1,alpha=0.12)
        plt.ylim(0,1); plt.xlabel("Time (s)"); plt.ylabel("Norm"); plt.title("Audio Curves")
        plt.legend(loc="upper right", ncol=4, fontsize=8); plt.tight_layout()
        plt.savefig(os.path.join(frames_dir, f"{stem}_audio_curves.png"), dpi=120); plt.close()
    except Exception as e:
        print(f"[WARN] emotion plot failed: {e}")

def save_motion_plot(frames_dir: str, stem: str, schedule: Dict[str,Any], traj: Dict[str,Any]):
    try:
        import matplotlib.pyplot as plt, numpy as np
        t = np.array([it["t"] for it in schedule["items"]], np.float32)
        tx = np.asarray(traj.get("tx", np.zeros_like(t))); ty = np.asarray(traj.get("ty", np.zeros_like(t)))
        th = np.asarray(traj.get("theta", np.zeros_like(t))); sc = np.asarray(traj.get("scale", np.ones_like(t)))
        mb = np.asarray(traj.get("motion_bucket", np.zeros_like(t))); nz = np.asarray(traj.get("noise", np.zeros_like(t)))
        bt = t[np.array([it["on_beat"] for it in schedule["items"]], np.int32)==1]

        plt.figure(figsize=(10,3.2))
        lo, hi = float(min(tx.min(),ty.min(),th.min(),sc.min())), float(max(tx.max(),ty.max(),th.max(),sc.max()))
        plt.plot(t,tx,label="tx"); plt.plot(t,ty,label="ty"); plt.plot(t,th,label="theta"); plt.plot(t,sc,label="scale")
        if bt.size>0: plt.vlines(bt, lo, hi, alpha=0.08)
        plt.xlabel("Time (s)"); plt.title("Motion Trajectory"); plt.legend(loc="upper right", ncol=4, fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(frames_dir,f"{stem}_traj.png"), dpi=120); plt.close()

        plt.figure(figsize=(10,3.2))
        plt.step(t,mb,where="post",label="motion_bucket"); plt.plot(t,nz,label="noise")
        if bt.size>0: plt.vlines(bt, float(min(nz.min(),mb.min())), float(max(nz.max(),mb.max())), alpha=0.08)
        plt.xlabel("Time (s)"); plt.title("SVD Controls"); plt.legend(loc="upper right", ncol=2, fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(frames_dir,f"{stem}_svd_ctrl.png"), dpi=120); plt.close()
    except Exception as e:
        print(f"[WARN] motion plot failed: {e}")

# ---------- selection ----------
def select_recs_per_dir(recs: List[Dict[str,Any]], args) -> List[Dict[str,Any]]:
    def dest_dir_for(img_dir: str) -> str:
        if args.mirror_out_from and args.mirror_out_to and img_dir.startswith(args.mirror_out_from):
            rel = os.path.relpath(img_dir, args.mirror_out_from); return os.path.join(args.mirror_out_to, rel)
        if args.out_dir: return args.out_dir
        raise RuntimeError("out_dir required when mirror_out_* not provided")
    buckets: Dict[str,List[Dict[str,Any]]] = {}
    for rec in recs:
        p = rec.get("path")
        if not p or not os.path.isfile(p): continue
        if _probe_audio_path_fast(p, args.audio, args.mirror_from, args.mirror_to) is None: continue
        buckets.setdefault(os.path.dirname(p), []).append(rec)

    rng = random.Random(getattr(args, "seed", 123))
    selected: List[Dict[str,Any]] = []
    for img_dir, lst in buckets.items():
        lst = sorted(lst, key=lambda r: r.get("path") or "")
        if args.per_dir_policy == "random": rng.shuffle(lst)
        d_out = dest_dir_for(img_dir); os.makedirs(d_out, exist_ok=True)

        done = 0; want = max(0, int(args.max_per_dir)); picks=[]
        for rec in lst:
            stem = os.path.splitext(os.path.basename(rec["path"]))[0]
            frames_dir = os.path.join(d_out, f"_{stem}_frames")
            sch = os.path.join(frames_dir, "_schedule.json")
            trj = os.path.join(frames_dir, "_traj.json")
            if os.path.isfile(sch) and os.path.isfile(trj): done += 1
        remain = max(0, want - done)
        if remain <= 0:
            print(f"[INFO] dir={img_dir} -> already has {done} ≥ {want}; skip new"); continue
        for rec in lst:
            if len(picks) >= remain: break
            stem = os.path.splitext(os.path.basename(rec["path"]))[0]
            frames_dir = os.path.join(d_out, f"_{stem}_frames")
            sch = os.path.join(frames_dir, "_schedule.json")
            trj = os.path.join(frames_dir, "_traj.json")
            if not (os.path.isfile(sch) and os.path.isfile(trj)): picks.append(rec)
        if picks:
            print(f"[INFO] dir={img_dir} -> done {done}, pick {len(picks)} (cap {want})")
            selected.extend(picks)
    return selected

# ---------- process ----------
def process_one(rec, args):
    img_path = rec.get("path")
    img_ok = bool(img_path) and os.path.isfile(img_path)
    aud_path = _probe_audio_path_fast(img_path, args.audio, args.mirror_from, args.mirror_to)
    if not (img_ok and aud_path):
        print(f"[SKIP] need jpg & wav. img_ok={img_ok}, aud_ok={bool(aud_path)}, path={img_path}")
        return
    stem = os.path.splitext(os.path.basename(img_path))[0]
    img_dir = os.path.dirname(img_path)
    if args.mirror_out_from and args.mirror_out_to and img_dir.startswith(args.mirror_out_from):
        rel = os.path.relpath(img_dir, args.mirror_out_from); dest_dir = os.path.join(args.mirror_out_to, rel)
    else:
        if not args.out_dir: raise RuntimeError("out_dir required when mirror_out_* not provided")
        dest_dir = args.out_dir
    frames_dir = os.path.join(dest_dir, f"_{stem}_frames"); ensure_dir(frames_dir)

    slots = rec.get("slots") or {}; music = rec.get("music") or {}
    audio_cfg = build_audio_cfg(slots, music, args.beat_weight)
    sched = make_schedule(aud_path, fps=args.fps, audio_cfg=audio_cfg)
    traj  = build_motion_traj(sched, fps=args.fps,
                              aev_gain=args.aev_gain, ar_gain=args.ar_gain, te_gain=args.te_gain,
                              g_tx=args.g_tx, g_ty=args.g_ty, g_rot=args.g_rot, g_scale=args.g_scale,
                              f_rot=args.f_rot, beat_sigma=args.beat_sigma,
                              svd_motion_min=args.svd_motion_min, svd_motion_max=args.svd_motion_max,
                              svd_noise_min=args.svd_noise_min, svd_noise_max=args.svd_noise_max,
                              time_sig=args.time_sig)

    with open(os.path.join(frames_dir, "_schedule.json"), "w", encoding="utf-8") as f:
        json.dump(sched, f, ensure_ascii=False, indent=2)
    with open(os.path.join(frames_dir, "_traj.json"), "w", encoding="utf-8") as f:
        json.dump(traj, f, ensure_ascii=False, indent=2)
    if args.save_plots:
        save_emotion_plot(frames_dir, stem, sched)
        save_motion_plot(frames_dir, stem, sched, traj)
    print(f"[OK] wrote {frames_dir}/_schedule.json & _traj.json")

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", default=r"D:\music\control_sheet3.jsonl")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--path_substr", default=None)
    ap.add_argument("--record_index", type=int, default=None)

    ap.add_argument("--audio", default=None)
    ap.add_argument("--mirror_from", default=r"D:\music\place_365\data_256")
    ap.add_argument("--mirror_to",   default=r"D:\music\place_365\audio_5s")
    ap.add_argument("--mirror_out_from", default=r"D:\music\place_365\data_256")
    ap.add_argument("--mirror_out_to",   default=r"D:\music\place_365\music_video")

    ap.add_argument("--fps", type=int, default=12)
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
    ap.add_argument("--svd_motion_min", type=int, default=80)
    ap.add_argument("--svd_motion_max", type=int, default=170)
    ap.add_argument("--svd_noise_min", type=float, default=0.16)
    ap.add_argument("--svd_noise_max", type=float, default=0.32)

    ap.add_argument("--save_plots", action="store_true")
    ap.add_argument("--max_per_dir", type=int, default=10)
    ap.add_argument("--per_dir_policy", choices=["first","random"], default="random")
    ap.add_argument("--seed", type=int, default=123)

    args = ap.parse_args()
    recs = [r for r in read_jsonl(args.control)]
    if not recs: 
        print("[ERR] no records"); return

    if args.path_substr:
        sel = [r for r in recs if args.path_substr in (r.get("path") or "")]
        if not sel: 
            print(f"[ERR] path_substr not found: {args.path_substr}"); return
        process_one(sel[0], args)
    elif args.record_index is not None:
        if args.record_index < 0 or args.record_index >= len(recs):
            print("[ERR] record_index out of range"); return
        process_one(recs[args.record_index], args)
    else:
        todo = select_recs_per_dir(recs, args)
        if not todo:
            print("[INFO] nothing to process after per-dir filtering")
        else:
            for r in todo:
                try: process_one(r, args)
                except Exception as e: print(f"[ERR] {r.get('path')}: {e}")

if __name__ == "__main__":
    main()


#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

csv_path = r"D:\music\eval_plots\metrics_plan.csv"
df = pd.read_csv(csv_path)

# Optionally drop rows flagged as suspect if column exists
if "flag" in df.columns:
    df = df[df["flag"] != "suspect"]

# Group means per category
g = (
    df.groupby("category", dropna=False)
      .agg(F1=("F1", "mean"), AMC=("AMC_rho", "mean"))
      .reset_index()
)

# Normalize AMC rho to [0,1] for plotting
g["AMC01"] = ((g["AMC"] + 1.0) / 2.0).clip(0, 1)

# Top-K by F1 + Others
TOPK = 10
g_sorted = g.sort_values("F1", ascending=False).reset_index(drop=True)
top = g_sorted.iloc[:min(TOPK, len(g_sorted))].copy()
rest = g_sorted.iloc[min(TOPK, len(g_sorted)):]

if not rest.empty:
    others = pd.DataFrame({
        "category": ["Others"],
        "F1": [rest["F1"].mean()],
        "AMC": [rest["AMC"].mean()],
        "AMC01": [rest["AMC01"].mean()],
    })
    plot_df = pd.concat([top, others], ignore_index=True)
else:
    plot_df = top

# Plot
fig, ax = plt.subplots(figsize=(16, 4.5))
x = np.arange(len(plot_df))
width = 0.38

ax.bar(x - width/2, plot_df["F1"].to_numpy(), width, label="F1")
ax.bar(x + width/2, plot_df["AMC01"].to_numpy(), width, label="AMCrho→[0,1]")

ax.set_xticks(x)
ax.set_xticklabels(plot_df["category"].tolist(), rotation=45, ha="right")
ax.set_ylabel("score (0-1)")
ax.set_title("Sync metrics (Top-10 + Others)")
ax.legend()
plt.tight_layout()

out_png = "./sync_grouped_top10.png"
plt.savefig(out_png, dpi=160)
plt.show()

out_png
# %%
