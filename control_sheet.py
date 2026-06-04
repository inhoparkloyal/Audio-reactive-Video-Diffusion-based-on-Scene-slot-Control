# make_control_sheet.py
import os, json, argparse, math
from typing import Dict, Any, List

# v10c (trimmed)
V10C = {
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

def clamp(a, lo, hi): return max(lo, min(hi, a))

def pick(lst, key):
    return lst[0] if lst else key[0]

def derive_music_params(r: Dict[str, Any]) -> Dict[str, Any]:
    """images.jsonl의 phi/slots/indoor_outdoor로 음악 파라미터 산출"""
    phi = r.get("phi", {})
    slots = r.get("slots", {})
    io = (r.get("indoor_outdoor") or {}).get("label")

    ambience = pick(slots.get("ambience", []), V10C["ambience"])
    contrast = pick(slots.get("lighting_contrast", []), V10C["lighting_contrast"])
    illum = slots.get("illumination_type", [])
    cct = pick(slots.get("temperature_cct", []), V10C["temperature_cct"])
    primary = pick(slots.get("hue_primary", []), V10C["hue_primary"])
    style = pick(slots.get("style", []), V10C["style"])
    openness = pick(slots.get("spatial_openness", []), V10C["spatial_openness"])

    # ----- tempo (bpm) -----
    base_tempo = 84
    if ambience == "lively_bustling": base_tempo = 118
    elif ambience == "intimate_cozy": base_tempo = 72
    elif ambience == "mysterious": base_tempo = 64
    if contrast == "high": base_tempo += 6
    if openness == "open_airy": base_tempo += 4
    tempo_bpm = int(clamp(base_tempo, 56, 132))

    # ----- key / mode -----
    # 따뜻함: 낮은 CCT, 높은 WI → 장조; 차가움 → 단조
    wi = float(phi.get("WI", 0.5))
    mode = "major" if (cct in ("cct_2200_2700","cct_2700_3300") or wi >= 0.56) else "minor"
    # 간단 키 할당 (hue 기반)
    key_map = {
        "red":"A", "orange":"C", "amber":"D", "yellow":"G",
        "olive":"D", "green":"E", "teal":"F#", "cyan":"B",
        "blue":"D", "indigo":"A", "violet":"F", "magenta":"C#", "pink":"E",
        "white":"C", "gray":"D#"
    }
    key_root = key_map.get(primary, "C")

    # ----- energy (0..1) -----
    nll = float(phi.get("NLL", 0.5))            # 밝기
    txc = float(phi.get("TXC", 0.15))           # 텍스처 밀도
    ori = float(phi.get("ORI_COH", 0.2))        # 라인 코히런스
    energy = clamp(0.25 + 0.5*nll + 0.3*txc + (0.1 if contrast=="high" else 0.0), 0.0, 1.0)

    # ----- rhythm density (1..5) -----
    dens = 2
    if energy > 0.7: dens = 4
    if "strip_linear" in illum or "spot_track" in illum: dens += 1
    if ambience in ("intimate_cozy","mysterious"): dens -= 1
    rhythm_density = int(clamp(dens, 1, 5))

    # ----- brightness (timbre 0..1) -----
    brightness = clamp(0.55* nll + 0.25*(1.0 if primary in ("yellow","amber","orange") else 0.0), 0.0, 1.0)

    # ----- reverb/space -----
    reverb_room = "hall" if (io=="outdoor" or openness=="open_airy") else ("room" if nll>=0.5 else "studio")

    # ----- articulation -----
    articulation = "legato" if ambience in ("calm_relaxed","intimate_cozy","mysterious") else "accented"

    # ----- instruments -----
    if style in ("contemporary_corporate","modern_minimal"):
        instrument_family = ["pads","piano","light_synth"]
    elif ambience in ("intimate_cozy","calm_relaxed"):
        instrument_family = ["piano","strings","acoustic_guitar"]
    else:
        instrument_family = ["piano","strings","drums_light"]

    return {
        "tempo_bpm": tempo_bpm,
        "key": f"{key_root}-{mode}",
        "energy": round(energy,3),
        "rhythm_density": rhythm_density,
        "brightness": round(brightness,3),
        "reverb_room": reverb_room,
        "articulation": articulation,
        "instrument_family": instrument_family
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_jsonl", type=str, default="./images_demo.jsonl")
    ap.add_argument("--out", type=str, default="./control_sheet.jsonl")
    args = ap.parse_args()

    n=0
    with open(args.out, "w", encoding="utf-8") as fw:
        with open(args.images_jsonl, "r", encoding="utf-8") as fr:
            for line in fr:
                r = json.loads(line)
                slots = r.get("slots", {})
                music = derive_music_params(r)
                control = {
                    "image_id": r.get("image_id"),
                    "path": r.get("path"),
                    "scene_topk": r.get("scene_topk"),
                    "indoor_outdoor": r.get("indoor_outdoor"),
                    "phi": r.get("phi"),
                    "illumination_cues": r.get("layout_cues"),
                    "slots": slots,
                    "music": music
                }
                fw.write(json.dumps(control, ensure_ascii=False) + "\n")
                n += 1
    print(f"[OK] control_sheet -> {args.out} ({n} rows)")

if __name__ == "__main__":
    main()
