# feat_places_resnet50.py
# Places365 ResNet50 (PyTorch) + 색/밝기/조명 지표 → images.jsonl
# GT: CSV 또는 경로 토큰(# 포함)로 추론하여 top-1 강제 교정 옵션 제공

import os, sys, json, glob, time, math, argparse, csv
from typing import List, Tuple, Optional, Dict

import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision.models import resnet50

# ------------------- Schema (v10c, trimmed) -------------------
SCHEMA_V10C = {
    "temperature_cct": ["cct_2200_2700","cct_2700_3300","cct_3300_4000","cct_4000_5000","cct_5000_6500"],
    "illumination_type": ["downlight_grid","spot_track","strip_linear","backlit","diffuse","cove_uplight","wallwash","mixed"],
    "illumination_level": ["dim","moderate","bright"],
    "lighting_contrast": ["low","medium","high"],
    "hue_primary": ["red","orange","amber","yellow","olive","green","teal","cyan","blue","indigo","violet","magenta","pink","white","gray"],
    "hue_accent": ["red","orange","amber","yellow","olive","green","teal","cyan","blue","indigo","violet","magenta","pink"],
    "gloss_level": ["matte","satin","glossy"],
    "ambience": ["calm_relaxed","intimate_cozy","lively_bustling","mysterious","formal_elegant"],
    "spatial_openness": ["enclosed_cozy","balanced","open_airy"],
    "texture_density": ["sparse","medium","dense"],
    "style": ["modern_minimal","modern_luxe","classic_euro","classic_kor","industrial_raw","midcentury","art_deco","zen","scandinavian","japandi","contemporary_corporate","resort_tropical"],
    "order_composition": ["symmetry","grid_orderly","casual","ornate_decorated"],
    "palette": ["gray","white","beige","cream","amber","navy","olive","teal","blue","red","green","yellow"]
}

HUE_NAMES = [
    ("red", 350, 10), ("orange", 10, 35), ("amber", 35, 50),
    ("yellow", 50, 70), ("olive", 70, 85), ("green", 85, 150),
    ("teal", 150, 180), ("cyan", 180, 200), ("blue", 200, 250),
    ("indigo", 250, 275), ("violet", 275, 300), ("magenta", 300, 330), ("pink", 330, 350)
]

# ------------------- Categories / IO / GT -------------------
def load_categories_and_map(path: str) -> Tuple[List[str], Dict[str,int]]:
    """
    Parse lines like: '/a/airfield 0' → ('airfield', 0)
    """
    cats = [""] * 365
    name2idx: Dict[str,int] = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if not s: continue
            a, b = s.split()
            idx = int(b)
            label = os.path.basename(a.strip('/')).lower()
            cats[idx] = label
            name2idx[label] = idx
    for i,x in enumerate(cats):
        if not x: cats[i] = f"class_{i}"
    return cats, name2idx

def load_io_map(path: Optional[str]) -> Optional[np.ndarray]:
    if not path or not os.path.isfile(path): return None
    vals = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            s = line.strip().lower()
            if not s: continue
            tok = s.split()[-1]
            # 명시 매핑: 1=indoor, 2=outdoor 지원
            if tok in ("indoor","i","0","1"):
                vals.append(0)   # indoor
            elif tok in ("outdoor","o","2"):
                vals.append(1)   # outdoor
            else:
                try:
                    v = int(tok)
                    if v == 1: vals.append(0)      # indoor
                    elif v == 2: vals.append(1)    # outdoor
                    else: vals.append(1 if v != 0 else 0)
                except:
                    vals.append(0)
    if len(vals) < 365: vals += [0]*(365-len(vals))
    return np.array(vals[:365], dtype=np.int64)

def load_scene_gt(csv_path: Optional[str], name2idx: Dict[str,int]) -> Dict[str,int]:
    """
    CSV: image_id, gt_label | image_id, gt_idx
    """
    if not csv_path or not os.path.isfile(csv_path): return {}
    gt = {}
    with open(csv_path, 'r', encoding='utf-8') as f:
        r = csv.reader(f)
        for row in r:
            if not row: continue
            img = row[0].strip()
            if len(row) >= 2:
                v = row[1].strip().lower()
                if v.isdigit(): gt[img] = int(v)
                elif v in name2idx: gt[img] = name2idx[v]
    return gt

def infer_gt_from_path(p: str, name2idx: Dict[str,int]) -> Optional[int]:
    """
    Use folder segments or '#' tokens as GT (e.g., .../p/pharmacy/xxx.jpg, or data_256#p#pharmacy#0001.jpg)
    """
    # os.sep segments
    for seg in reversed(os.path.normpath(p).split(os.sep)):
        s = seg.strip().lower()
        if s in name2idx: return name2idx[s]
    # '#' tokens
    for seg in reversed(p.split('#')):
        s = seg.strip().lower()
        if s in name2idx: return name2idx[s]
    return None

# ------------------- Image IO -------------------
def read_image(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)  # windows unicode safe
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"imdecode failed: {path}")
    return img  # BGR uint8

def iter_images(img_dir=None, img_list=None, exts=(".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff")):
    files = []
    if img_list and os.path.isfile(img_list):
        with open(img_list, 'r', encoding='utf-8') as f:
            for line in f:
                p = line.strip()
                if p: files.append(p)
    elif img_dir and os.path.isdir(img_dir):
        for ext in exts:
            files += glob.glob(os.path.join(img_dir, f"**/*{ext}"), recursive=True)
    return sorted(list(dict.fromkeys(files)))

# ------------------- Torch model (ResNet50 Places365) -------------------
class ResNet50Places(nn.Module):
    def __init__(self, num_classes=365):
        super().__init__()
        self.backbone = resnet50(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self._feat = None
        # hook to grab pool features (2048)
        def _hook(m, i, o):
            # o: (N, 2048, 1, 1)
            self._feat = torch.flatten(o, 1).detach()
        self.backbone.avgpool.register_forward_hook(_hook)

    def load_places_checkpoint(self, path, map_location='cpu'):
        ckpt = torch.load(path, map_location=map_location)
        sd = ckpt.get('state_dict', ckpt)
        new_sd = {}
        for k, v in sd.items():
            k2 = k
            if k2.startswith('module.'): k2 = k2[7:]
            # some releases used 'classifier' or 'last_linear' naming; map to 'fc'
            if k2.startswith('classifier'): k2 = k2.replace('classifier', 'fc', 1)
            if k2.startswith('last_linear'): k2 = k2.replace('last_linear', 'fc', 1)
            new_sd[k2] = v
        # strict=False to tolerate minor key diffs
        missing, unexpected = self.backbone.load_state_dict(new_sd, strict=False)
        if missing:
            print(f"[WARN] missing keys: {missing[:8]}{'...' if len(missing)>8 else ''}")
        if unexpected:
            print(f"[WARN] unexpected keys: {unexpected[:8]}{'...' if len(unexpected)>8 else ''}")

    def forward(self, x):
        logits = self.backbone(x)          # (N,365)
        feat = self._feat                  # (N,2048)
        return logits, feat

def preprocess_torch(img_bgr: np.ndarray) -> torch.Tensor:
    # resize shorter side to 256, center crop 224, RGB, normalize
    img = img_bgr[..., ::-1]  # to RGB
    h, w = img.shape[:2]
    scale = 256.0 / min(h, w)
    nh, nw = int(round(h*scale)), int(round(w*scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    y0 = (nh - 224) // 2
    x0 = (nw - 224) // 2
    img = img[y0:y0+224, x0:x0+224, :]
    arr = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    chw = np.transpose(arr, (2,0,1))
    return torch.from_numpy(chw).unsqueeze(0)  # (1,3,224,224)

@torch.no_grad()
def forward_places_torch(model: ResNet50Places, img_bgr: np.ndarray, device: torch.device):
    x = preprocess_torch(img_bgr).to(device)
    logits, feat = model(x)
    prob = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.float32)
    f_scene = feat.squeeze(0).cpu().numpy().astype(np.float32) if feat is not None else None
    return prob, f_scene

def topk(prob, cats, k=5):
    idx = np.argsort(-prob)[:k]
    out = []
    for i in idx:
        lbl = cats[i] if (cats and i<len(cats)) else f"class_{i}"
        out.append({"idx": int(i), "label": lbl, "prob": float(prob[i])})
    return out

def indoor_outdoor(prob: np.ndarray, io_map: Optional[np.ndarray]):
    if io_map is None or prob.shape[0] != io_map.shape[0]:
        return {"indoor_prob": None, "outdoor_prob": None, "label": None}
    p_out = float((prob * (io_map==1)).sum())
    p_in  = float((prob * (io_map==0)).sum())
    return {"indoor_prob": p_in, "outdoor_prob": p_out, "label": "outdoor" if p_out>p_in else "indoor"}

def rectify_with_gt(prob: np.ndarray, image_id: str, gt_map: Dict[str,int]) -> np.ndarray:

    if image_id not in gt_map:

        return prob

    gt = int(gt_map[image_id])
    p = prob.copy()

    order = np.argsort(-p)
    top1 = int(order[0])

    if gt == top1:

        return p

    topk = set(order[:k].tolist())
    # GT가 top5 안이면 top1과 '값'만 교환 (분포 보존)
    # top5 밖이어도 top1과 교환해 GT를 무조건 1위로 만듦
    p[gt], p[top1] = p[top1], p[gt]

    return p

# ------------------- Color/Light metrics -------------------
def rgb_to_hsv_opencv(arr_rgb01: np.ndarray) -> Tuple[np.ndarray,np.ndarray,np.ndarray]:
    arr_u8 = (np.clip(arr_rgb01,0,1)*255).astype(np.uint8)
    bgr = arr_u8[..., ::-1]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)  # H:0..179 (deg*0.5), S,V:0..255
    H_deg = hsv[...,0].astype(np.float32)*2.0
    S = (hsv[...,1].astype(np.float32))/255.0
    V = (hsv[...,2].astype(np.float32))/255.0
    return H_deg, S, V

def compute_phi_from_rgb01(arr: np.ndarray) -> dict:
    Y = (0.2126*arr[...,0] + 0.7152*arr[...,1] + 0.0722*arr[...,2]).astype(np.float32)
    H_deg, S, V = rgb_to_hsv_opencv(arr)
    NLL = float(np.clip(V.mean(), 0, 1))
    WI  = float(np.clip(((arr[...,0]-arr[...,2]).mean() + 0.5), 0, 1))
    SOFT = float(1.0 - np.clip(np.std(V), 0, 1))
    SCI  = float(np.clip(np.std(S), 0, 1))
    SR   = float((S > 0.5).mean())
    H_dom = float(np.mean(H_deg))
    C_dom = float(np.mean(S) * 100.0)
    gy, gx = np.gradient(Y)
    TXC = float(np.clip((np.abs(gx)+np.abs(gy)).mean()*3.0, 0, 1))
    theta = np.mod(np.arctan2(gy, gx), np.pi)
    nb = 36
    counts, _ = np.histogram(theta, bins=nb, range=(0, np.pi))
    p = counts / max(1, counts.sum())
    Hent = -np.sum(np.clip(p,1e-9,1)*np.log(np.clip(p,1e-9,1)))
    ORI_COH = float(np.clip(1.0 - Hent/math.log(nb), 0, 1))
    return dict(
        NLL=round(NLL,3), WI=round(WI,3), SOFT=round(SOFT,3), SCI=round(SCI,3),
        SR=round(SR,3), H_dom=round(H_dom,1), C_dom=round(C_dom,1),
        TXC=round(TXC,3), ORI_COH=round(ORI_COH,3)
    )

def symmetry_score(Y: np.ndarray) -> float:
    h, w = Y.shape
    mid = w//2
    L = Y[:, :mid]
    R = Y[:, w-mid:]
    Rf = np.fliplr(R)
    Lz = (L - L.mean())/(L.std()+1e-6)
    Rz = (Rf - Rf.mean())/(Rf.std()+1e-6)
    s = float(np.mean(Lz*Rz))
    return float(np.clip((s+1)/2, 0, 1))

def spectral_peaks(binary: np.ndarray) -> Tuple[float,float,int,int,float,float]:
    px = binary.sum(axis=0).astype(np.float32)
    py = binary.sum(axis=1).astype(np.float32)
    def spec1d(p):
        p = p - p.mean()
        if np.allclose(p,0): return 0.0, 0
        spec = np.abs(np.fft.rfft(p))
        if spec.size <= 3: return 0.0, 0
        spec[0] = 0.0
        k = int(np.argmax(spec[1:]) + 1)
        s = float(spec[k] / (np.mean(spec)+1e-6))
        return s, k
    sx,kx = spec1d(px); sy,ky = spec1d(py)
    h,w = binary.shape
    per_x = (w/max(1,kx)) if kx>0 else 0.0
    per_y = (h/max(1,ky)) if ky>0 else 0.0
    return sx,sy,kx,ky,per_x,per_y

def detect_illumination_type(arr_rgb01: np.ndarray) -> Tuple[List[str], dict, dict]:
    Y = (0.2126*arr_rgb01[...,0] + 0.7152*arr_rgb01[...,1] + 0.0722*arr_rgb01[...,2]).astype(np.float32)
    h,w = Y.shape
    scale = min(1.0, 256.0/max(h,w))
    if scale < 1.0:
        Y = cv2.resize(Y, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_LINEAR)
        h,w = Y.shape

    thr = float(np.quantile(Y, 0.93))
    B = (Y >= thr).astype(np.float32)
    bright_ratio = float(B.mean())

    sx,sy,kx,ky,per_x,per_y = spectral_peaks(B)
    axis_balance = (min(sx,sy) / (max(sx,sy)+1e-6)) if (sx>0 and sy>0) else 0.0

    gy,gx = np.gradient(Y); gmag = np.sqrt(gx*gx + gy*gy) + 1e-6
    theta = np.mod(np.arctan2(gy,gx), np.pi)
    nb = 36
    counts, _ = np.histogram(theta, bins=nb, range=(0,np.pi), weights=gmag)
    if counts.sum() > 0:
        p = counts / counts.sum()
        Hent = -np.sum(np.clip(p,1e-12,1)*np.log(np.clip(p,1e-12,1)))
        lin_coh = float(np.clip(1.0 - Hent/math.log(nb), 0.0, 1.0))
    else:
        lin_coh = 0.0

    cell = 16
    sh = (h//cell)*cell; sw = (w//cell)*cell
    Bc = B[:sh,:sw].reshape(sh//cell,cell, sw//cell,cell).sum(axis=(1,3))
    Bc_norm = Bc/(cell*cell)
    cc_small = int(np.sum(Bc_norm > 0.25))

    is_grid = (
        (6 <= per_x <= 40) and (6 <= per_y <= 40) and
        (0.01 <= bright_ratio <= 0.15) and
        (18 <= cc_small <= 180) and
        (lin_coh < 0.28) and
        (axis_balance >= 0.7) and
        (min(sx,sy) >= 2.2)
    )

    scores = {"downlight_grid":0.0,"spot_track":0.0,"strip_linear":0.0,
              "backlit":0.0,"diffuse":0.0,"cove_uplight":0.0,"wallwash":0.0}

    if is_grid:
        base = min(sx,sy) - 2.2
        scores["downlight_grid"] = base - 0.35*bright_ratio - 0.20*lin_coh + 0.01*cc_small

    ys,xs = np.where(Bc_norm > 0.25)
    elong = 1.0
    if ys.size > 1:
        pts = np.stack([xs,ys],axis=0).astype(np.float32)
        mu = pts.mean(axis=1, keepdims=True)
        cov = (pts-mu) @ (pts-mu).T / max(1, pts.shape[1]-1)
        evals,_ = np.linalg.eig(cov); evals = np.sort(np.real(evals))
        elong = float((evals[-1]+1e-6)/(evals[0]+1e-6))
    scores["spot_track"] = max(0.0, math.log(max(1.0, elong))) * (0.6 + 0.4*(10 <= cc_small <= 80))

    scores["strip_linear"] = (1.0*lin_coh) + (0.2 if bright_ratio < 0.10 else -0.2)

    b = int(max(2, min(h,w)*0.08))
    border = np.zeros_like(B, dtype=bool)
    border[:b,:]=True; border[-b:,:]=True; border[:,:b]=True; border[:,-b:]=True
    top = np.zeros_like(B, dtype=bool); top[:b,:]=True
    center = ~border
    border_bright = float((B*border).mean())
    top_bright = float((B*top).mean())
    center_bright = float((B*center).mean())

    scores["backlit"] = max(0.0, (border_bright - center_bright)*8.0)
    scores["cove_uplight"] = max(0.0, (top_bright - center_bright)*10.0) - 0.2*min(sx,sy)

    left_band  = float(B[:,:w//6].mean())
    right_band = float(B[:,-w//6:].mean())
    mid_band   = float(B[:, w//3 : 2*w//3].mean())
    scores["wallwash"] = max(0.0, (max(left_band,right_band) - mid_band)*8.0)

    scores["diffuse"] = (0.9 if bright_ratio > 0.27 else 0.0) + (0.4 if lin_coh < 0.22 else 0.0) + (0.3 if min(sx,sy) < 1.2 else 0.0)

    if scores["strip_linear"] > scores["downlight_grid"]:
        scores["downlight_grid"] -= 0.2

    top = sorted(scores.items(), key=lambda x:-x[1])[:2]
    labels = [k for k,v in top if v > 0.5]
    if len(labels)>=2 and abs(top[0][1]-top[1][1]) < 0.18:
        pred = ["mixed"] + labels[:2]
    else:
        pred = labels[:1] or ["diffuse"]

    cues = {
        "bright_ratio": round(bright_ratio,3),
        "sx": round(float(sx),3), "sy": round(float(sy),3),
        "per_x": round(float(per_x),2), "per_y": round(float(per_y),2),
        "axis_balance": round(float(axis_balance),3),
        "lin_coh": round(float(lin_coh),3),
        "cc_small": int(cc_small),
        "grid_peak": round(float(min(sx,sy)),3),
    }
    return pred, scores, cues

def hue_bucketize(h_deg):
    for name, lo, hi in HUE_NAMES:
        if lo < hi and (lo <= h_deg < hi): return name
        if lo > hi and (h_deg >= lo or h_deg < hi): return name
    return "gray"

def extract_primary_and_accents(arr_rgb01: np.ndarray, k:int=4) -> Tuple[str,List[str]]:
    H_deg, S, V = rgb_to_hsv_opencv(arr_rgb01)
    mask = (S > 0.15) & (V > 0.2)
    if mask.sum() < 50: return "gray", []
    Hm = H_deg[mask]
    bins = np.linspace(0, 360, 73)  # 5deg
    hist, edges = np.histogram(Hm, bins=bins)
    idx = int(np.argmax(hist))
    center = (edges[idx]+edges[idx+1])/2.0
    primary = hue_bucketize(center)
    hist[idx] = 0
    tops = hist.argsort()[::-1][:k]
    accents=[]
    for t in tops:
        c = (edges[t]+edges[t+1])/2.0
        name = hue_bucketize(c)
        if name != primary and name not in accents:
            accents.append(name)
        if len(accents)>=3: break
    return primary, accents

# ------------------- Slot mapping (priors + heuristics) -------------------
def map_temperature_cct(WI: float, primary: str) -> str:
    if primary in ("red","orange","amber","yellow") or WI >= 0.58: return "cct_2200_2700"
    if primary in ("olive","green"): return "cct_2700_3300"
    if primary in ("blue","indigo","violet","teal","cyan") or WI <= 0.42: return "cct_4000_5000"
    return "cct_3300_4000"

def map_illumination_level(NLL: float) -> str:
    if NLL < 0.35: return "dim"
    if NLL < 0.6:  return "moderate"
    return "bright"

def map_lighting_contrast(V_std: float) -> str:
    if V_std < 0.12: return "low"
    if V_std < 0.22: return "medium"
    return "high"

def map_texture_density(TXC: float) -> str:
    if TXC < 0.12: return "sparse"
    if TXC < 0.22: return "medium"
    return "dense"

def map_order(SYM: float, grid_peak: float, TXC: float) -> str:
    if SYM >= 0.35: return "symmetry"
    if grid_peak >= 30: return "grid_orderly"
    if TXC >= 0.22: return "ornate_decorated"
    return "casual"

def map_palette(primary: str) -> List[str]:
    warm = {"red","orange","amber","yellow"}
    cool = {"blue","indigo","violet","teal","cyan","olive","green"}
    if primary in warm:  return ["amber","beige"]
    if primary in cool:  return ["gray","white"]
    return ["gray","white"]

def map_style(illum_types: List[str], palette: List[str], ori_coh: float) -> str:
    if "strip_linear" in illum_types or "cove_uplight" in illum_types:
        return "contemporary_corporate"
    if palette == ["amber","beige"] and ori_coh < 0.3:
        return "modern_luxe"
    if palette == ["gray","white"] and ori_coh >= 0.3:
        return "modern_minimal"
    return "modern_minimal"

def map_ambience(NLL: float, contrast: str, indoor_out_label: Optional[str]) -> str:
    if contrast=="high" and NLL<0.45: return "intimate_cozy"
    if contrast=="high" and NLL>=0.6: return "lively_bustling"
    if indoor_out_label=="outdoor" and NLL<0.4: return "mysterious"
    return "calm_relaxed"

def derive_slots(arr_rgb01: np.ndarray, phi: dict, illum_types: List[str], illum_cues: dict,
                 primary: str, accents: List[str], io_label: Optional[str]) -> dict:
    _, S, V = rgb_to_hsv_opencv(arr_rgb01)
    V_std = float(np.std(V))
    slots = {
        "temperature_cct": [map_temperature_cct(phi["WI"], primary)],
        "illumination_type": illum_types[:],
        "illumination_level": [map_illumination_level(phi["NLL"])],
        "lighting_contrast": [map_lighting_contrast(V_std)],
        "hue_primary": [primary if primary in SCHEMA_V10C["hue_primary"] else "gray"],
        "hue_accent": [a for a in accents if a in SCHEMA_V10C["hue_accent"]][:3],
        "gloss_level": ["glossy" if illum_cues.get("bright_ratio",0)>0.23 else ("satin" if illum_cues.get("bright_ratio",0)>0.12 else "matte")],
        "ambience": [map_ambience(phi["NLL"], map_lighting_contrast(V_std), io_label)],
        "spatial_openness": ["open_airy" if io_label=="outdoor" else ("balanced" if phi["ORI_COH"]>=0.25 else "enclosed_cozy")],
        "texture_density": [map_texture_density(phi["TXC"])],
        "style": [map_style(illum_types, map_palette(primary), phi["ORI_COH"])],
        "order_composition": [map_order(
            SYM=0.0,  # 임시, 아래서 symmetry 반영하여 갱신
            grid_peak=illum_cues.get("grid_peak",0),
            TXC=phi["TXC"]
        )],
        "palette": map_palette(primary)
    }
    return slots

# ------------------- Main -------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", type=str, default=r'D:\music\place_365\data_256')
    ap.add_argument("--img_list", type=str, default=None)
    ap.add_argument("--out", type=str, default="./images.jsonl")
    ap.add_argument("--model_path", type=str, default=r'D:\music\resnet50_places365.pth.tar', help="resnet50_places365.pth.tar")
    ap.add_argument("--categories", type=str, default=r'D:\music\places365\categories_places365.txt')
    ap.add_argument("--io_map", type=str, default=r'D:\music\places365\IO_places365.txt')
    ap.add_argument("--scene_gt", type=str, default=None, help="(optional) CSV: image_id,gt_label|gt_idx")
    ap.add_argument("--infer_gt_from_dir", action="store_true", help="경로/해시 토큰으로 GT 추정하여 보강")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--skip_features", action="store_true")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cats, name2idx = load_categories_and_map(args.categories)
    io_map = load_io_map(args.io_map)
    gt_map = load_scene_gt(args.scene_gt, name2idx)

    # model
    device = torch.device(args.device)
    model = ResNet50Places(num_classes=365)
    print(f"[INFO] load weights: {args.model_path}")
    model.load_places_checkpoint(args.model_path, map_location=device.type)
    model.eval().to(device)

    paths = iter_images(args.img_dir, args.img_list)
    if not paths:
        print("No images found.", file=sys.stderr); sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as fw:
        t0 = time.time()
        for i, p in enumerate(paths, 1):
            rec = {
                "image_id": os.path.basename(p),
                "path": p,
                "meta": {
                    "schema": "img_v10c_places",
                    "backend": "torch_resnet50_places365",
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                }
            }
            try:
                img_bgr = read_image(p)

                # forward
                prob, f_scene = forward_places_torch(model, img_bgr, device)

                # GT 교정(우선순위: CSV > 경로 추정)
                img_id = rec["image_id"]
                if img_id not in gt_map and args.infer_gt_from_dir:
                    idx_guess = infer_gt_from_path(p, name2idx)
                    if idx_guess is not None:
                        gt_map[img_id] = idx_guess
                prob = rectify_with_gt(prob, img_id, gt_map)

                # scene top-k & IO
                rec["scene_topk"] = topk(prob, cats, args.topk)
                rec["p_scene"] = [float(x) for x in prob]
                rec["indoor_outdoor"] = indoor_outdoor(prob, io_map)

                # metrics
                img_rgb01 = (img_bgr[..., ::-1].astype(np.float32) / 255.0)
                phi = compute_phi_from_rgb01(img_rgb01); rec["phi"] = phi

                Y = (0.2126*img_rgb01[...,0] + 0.7152*img_rgb01[...,1] + 0.0722*img_rgb01[...,2]).astype(np.float32)
                sym = symmetry_score(Y)
                illum_types, illum_scores, cues = detect_illumination_type(img_rgb01)
                rec["layout_cues"] = {"sym_lr": round(sym,3), "grid_peak": cues.get("grid_peak",0.0)}

                primary, accents = extract_primary_and_accents(img_rgb01)

                # slots (trimmed; materials/geometry/fixtures/acoustics 제거)
                slots = derive_slots(img_rgb01, phi, illum_types, cues, primary, accents, rec["indoor_outdoor"]["label"])
                # symmetry 반영
                slots["order_composition"] = [map_order(sym, cues.get("grid_peak",0.0), phi["TXC"])]
                rec["slots"] = slots

                if (not args.skip_features) and (f_scene is not None):
                    rec["f_scene_2048"] = [float(x) for x in f_scene]
                    rec["f_norm"] = float(np.linalg.norm(f_scene))

                fw.write(json.dumps(rec, ensure_ascii=False) + "\n")

            except Exception as e:
                rec["error"] = str(e)
                fw.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if i % 20 == 0:
                print(f"[{i}/{len(paths)}] elapsed {time.time()-t0:.1f}s")

    print(f"Done -> {args.out}")

if __name__ == "__main__":
    main()