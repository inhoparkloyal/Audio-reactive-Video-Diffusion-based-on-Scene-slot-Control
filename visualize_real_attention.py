#%%
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import torch
import librosa
import librosa.display
import cv2
from transformers import AutoProcessor, MusicgenForConditionalGeneration, set_seed

# ------------------- 설정 -------------------
CONTROL_SHEET_PATH = os.path.join(os.path.dirname(__file__), "control_sheet.jsonl")
MODEL_ID = "facebook/musicgen-small"
SEED = 42

# ------------------- Prompt Builder (from music_render.py) -------------------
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

def prompt_from_record(rec):
    slots = rec.get("slots", {})
    music = rec.get("music", {})

    ambience = ", ".join(slots.get("ambience", [])) or "calm_relaxed"
    style_key = (slots.get("style") or ["modern_minimal"])[0]
    style_txt = STYLE_MAP.get(style_key, "minimal ambient")
    palette = ", ".join(slots.get("palette", [])) or "gray, white"
    hue_primary = (slots.get("hue_primary") or ["gray"])[0]
    openess = (slots.get("spatial_openness") or ["balanced"])[0]
    illum = ", ".join(slots.get("illumination_type", [])) or "diffuse lighting"
    contrast = (slots.get("lighting_contrast") or ["medium"])[0]

    tempo = int(music.get("tempo_bpm", 92))
    key = str(music.get("key", "C-minor"))
    energy = float(music.get("energy", 0.5))
    rhythm_density = int(music.get("rhythm_density", 2))
    brightness = float(music.get("brightness", 0.4))
    reverb_room = str(music.get("reverb_room", "room"))
    articulation = str(music.get("articulation", "legato"))
    instr = music.get("instrument_family", ["pads","piano"])

    mood = {
        "calm_relaxed":"calm, relaxed",
        "intimate_cozy":"intimate, cozy",
        "lively_bustling":"lively, bustling",
        "mysterious":"mysterious",
        "formal_elegant":"formal, elegant"
    }.get(ambience.split(",")[0], "calm_relaxed")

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
    return prompt

# ------------------- Main Logic -------------------
def visualize_real_attention(record, save_path):
    print("Loading MusicGen model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    # Force eager attention to get attention weights
    model = MusicgenForConditionalGeneration.from_pretrained(
        MODEL_ID, 
        attn_implementation="eager"
    ).to(device)

    prompt = prompt_from_record(record)
    print(f"Prompt: {prompt}")

    inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(device)
    
    # ------------------- Pass 1: Get Audio -------------------
    print("Pass 1: Generating Audio (5s)...")
    set_seed(SEED)
    audio_values = model.generate(
        **inputs, 
        max_new_tokens=250, 
        guidance_scale=3.0
    )
    # audio_values shape: (batch, channels, samples)
    # Sampling rate is usually 32000 for MusicGen
    sampling_rate = model.config.audio_encoder.sampling_rate
    audio_np = audio_values[0, 0].cpu().numpy()
    
    # ------------------- Pass 2: Get Attention -------------------
    print("Pass 2: Extracting Attention Maps...")
    set_seed(SEED)
    outputs = model.generate(
        **inputs, 
        max_new_tokens=250, 
        output_attentions=True, 
        return_dict_in_generate=True,
        guidance_scale=3.0
    )
    
    print("Processing attention weights...")
    cross_attentions = outputs.cross_attentions
    
    # Stack layers and average
    # We want a matrix: [Generated_Time, Encoder_Tokens]
    
    attn_maps = []
    for step_attns in cross_attentions:
        # step_attns is tuple of layers
        # Stack layers: (num_layers, batch, heads, 1, encoder_len)
        layers_stack = torch.stack(step_attns)
        
        # Handle CFG (Classifier Free Guidance) -> Batch size might be 2
        # layers_stack shape: (layers, batch, heads, 1, enc_len)
        # We want to average over layers and heads.
        # And select the conditional batch item.
        
        # Average over layers (dim 0) and heads (dim 2)
        # Result: (batch, 1, encoder_len)
        avg_attn = layers_stack.mean(dim=(0, 2))
        
        # If batch > 1 (CFG), usually one is conditional, one is unconditional.
        # We'll take the first one for now.
        # Shape: (1, encoder_len) -> (encoder_len,)
        single_attn = avg_attn[0].squeeze(0).cpu().numpy()
        
        attn_maps.append(single_attn)
        
    # Stack steps -> (Generated_Time, Encoder_Tokens)
    # Transpose to (Encoder_Tokens, Generated_Time) for alignment with Spectrogram (Time on X)
    attn_matrix = np.stack(attn_maps).T 
    print(f"Attention Matrix Shape: {attn_matrix.shape}")
    
    # Get Text Tokens
    input_ids = inputs.input_ids[0]
    tokens = processor.tokenizer.convert_ids_to_tokens(input_ids)
    # Clean up tokens (remove Ġ etc)
    tokens = [t.replace('Ġ', '').replace('Ċ', '') for t in tokens]
    
    # ------------------- Compute Mel-Spectrogram -------------------
    print("Computing Mel-Spectrogram...")
    # Compute Mel spectrogram
    S = librosa.feature.melspectrogram(y=audio_np, sr=sampling_rate, n_mels=128, fmax=8000)
    S_dB = librosa.power_to_db(S, ref=np.max)
    
    # ------------------- Visualization -------------------
    # Create Spectral Correlation Map (Word vs Frequency)
    plot_spectral_correlation(S, attn_matrix, tokens, sampling_rate, save_path)

def plot_spectral_correlation(S, attn_matrix, tokens, sr, save_path):
    """
    Visualizes the direct relationship between Words (Tokens) and Frequency Content.
    Calculates the weighted sum of spectral energy for each token based on attention.
    X-axis: Prompt Tokens
    Y-axis: Frequency
    Color: Spectral Energy (dB) attributed to that token.
    """
    # 1. Resize Attention to match Spectrogram Time
    # S shape: (n_mels, n_time_spec) (Linear Power)
    # attn_matrix shape: (n_tokens, n_time_attn)
    
    n_mels, n_time_spec = S.shape
    n_tokens, n_time_attn = attn_matrix.shape
    
    attn_resized = cv2.resize(attn_matrix, (n_time_spec, n_tokens), interpolation=cv2.INTER_LINEAR)
    
    # 2. Compute Correlation (Dot Product)
    # We want to know: For each token, what is the accumulated spectral energy?
    # Matrix Mult: (n_mels, n_time) @ (n_time, n_tokens) -> (n_mels, n_tokens)
    # This sums up the spectrum frames weighted by the attention at that frame.
    
    spectral_profile = np.dot(S, attn_resized.T)
    
    # 3. Convert to dB for visualization
    # Add epsilon to avoid log(0)
    spectral_profile_dB = librosa.power_to_db(spectral_profile, ref=np.max)
    
    # 4. Plot
    plt.figure(figsize=(20, 10))
    
    # Create Heatmap
    # X: Tokens, Y: Frequency (Mels)
    ax = sns.heatmap(spectral_profile_dB, cmap='magma', 
                     xticklabels=tokens, yticklabels=False)
    
    # 5. Beautify Axes
    plt.title("Spectral Attention Map: Which words triggered which frequencies?", fontsize=18, weight='bold')
    plt.xlabel("Prompt Tokens", fontsize=14)
    plt.ylabel("Frequency (Hz)", fontsize=14)
    
    # X-Ticks: Rotate for readability
    plt.xticks(rotation=90, fontsize=8)
    
    # Y-Ticks: Map Mel bins to Frequencies
    # We have n_mels bins (0 to n_mels-1) mapping to 0 to 8000 Hz (mel scale)
    # Let's put some frequency markers
    freq_ticks = [0, 500, 1000, 2000, 4000, 8000]
    mel_ticks = librosa.hz_to_mel(freq_ticks)
    # We need to convert mel values to bin indices
    # librosa.mel_frequencies gives center freqs of bins
    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmax=8000)
    
    # Find closest bin for each target freq
    tick_locs = []
    tick_labels = []
    for f in freq_ticks:
        # argmin abs diff
        idx = np.argmin(np.abs(mel_freqs - f))
        tick_locs.append(idx)
        tick_labels.append(f"{f} Hz")
        
    plt.yticks(tick_locs, tick_labels, rotation=0, fontsize=10)
    
    # Add a colorbar label
    cbar = ax.collections[0].colorbar
    cbar.set_label("Attributed Spectral Energy (dB)", fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved Spectral Correlation: {save_path}")
    plt.close()

def load_data(jsonl_path):
    data = []
    if not os.path.exists(jsonl_path): return []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3: break # Process 3 records
            data.append(json.loads(line))
    return data

def load_data_target(jsonl_path, target_name):
    """
    jsonl 파일에서 target_name이 'path'에 포함된 레코드 1개를 찾아서 반환합니다.
    """
    if not os.path.exists(jsonl_path):
        print(f"Error: {jsonl_path} not found.")
        return []

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                rec = json.loads(line)
                # 'path' 키가 있고, 그 안에 우리가 찾는 이름이 포함되어 있는지 확인
                if target_name in rec.get('path', ''):
                    print(f"Target found: {rec.get('path')}")
                    return [rec]  # 메인 루프 호환성을 위해 리스트로 반환
            except json.JSONDecodeError:
                continue
    
    return [] # 못 찾으면 빈 리스트

if __name__ == "__main__":
    records = load_data_target(CONTROL_SHEET_PATH, r"D:\music\place_365\data_256\a\airfield\00000054.jpg")
    #records = load_data(CONTROL_SHEET_PATH)
    if records:
        for i, rec in enumerate(records):
            print(f"\n--- Processing Record {i+1}/{len(records)} ---")
            visualize_real_attention(rec, f"viz_combined_{i+1}.png")
    else:
        print("No records found.")
