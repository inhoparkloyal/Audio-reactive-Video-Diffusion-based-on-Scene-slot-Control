import json
import matplotlib.pyplot as plt
import numpy as np
import os
import seaborn as sns
import pandas as pd

# ------------------- 설정 -------------------
CONTROL_SHEET_PATH = os.path.join(os.path.dirname(__file__), "control_sheet.jsonl")

# ------------------- 헬퍼 함수 -------------------
def load_data(jsonl_path):
    data = []
    if not os.path.exists(jsonl_path): return []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 10: break
            data.append(json.loads(line))
    return data

# ------------------- Attention Logic (Rule-based) -------------------
def calculate_attention_matrix(record):
    phi = record.get('phi', {})
    slots = record.get('slots', {})
    music = record.get('music', {})
    scene_topk = record.get('scene_topk', [])
    top_label = scene_topk[0]['label'] if scene_topk else "unknown"

    # 1. Define Source Features (Visual)
    # Rows of the matrix
    sources = [
        f"Scene: {top_label}",
        f"Brightness (NLL: {phi.get('NLL', 0)})",
        f"Warmth (WI: {phi.get('WI', 0)})",
        f"Complexity (TXC: {phi.get('TXC', 0)})",
        f"Orientation (ORI: {phi.get('ORI_COH', 0)})",
        f"Color: {slots.get('hue_primary', ['-'])[0]}",
        f"Style: {slots.get('style', ['-'])[0]}"
    ]

    # 2. Define Target Tokens (Music Generation Prompts/Params)
    # Columns of the matrix
    targets = [
        f"Ambience: {slots.get('ambience', ['-'])[0]}",
        f"Tempo: {music.get('tempo_bpm', 0)} BPM",
        f"Key: {music.get('key', '-')}",
        f"Energy: {int(music.get('energy', 0)*100)}%",
        f"Inst: {music.get('instrument_family', ['-'])[0]}",
        "Rhythm Density"
    ]

    # 3. Initialize Matrix (Sources x Targets)
    matrix = np.zeros((len(sources), len(targets)))

    # 4. Fill Matrix based on Logic (Simulated Attention Weights)
    # Row indices: 0:Scene, 1:NLL, 2:WI, 3:TXC, 4:ORI, 5:Color, 6:Style
    # Col indices: 0:Ambience, 1:Tempo, 2:Key, 3:Energy, 4:Inst, 5:Rhythm

    # Logic for Ambience (Target 0)
    # Ambience is heavily derived from Scene and Lighting(NLL)
    matrix[0, 0] = 0.7  # Scene -> Ambience
    matrix[1, 0] = 0.2  # NLL -> Ambience
    matrix[6, 0] = 0.1  # Style -> Ambience

    # Logic for Tempo (Target 1)
    # Tempo is derived from Scene openness and Brightness(NLL)
    matrix[0, 1] = 0.3  # Scene -> Tempo
    matrix[1, 1] = 0.5  # NLL -> Tempo (Bright = Fast)
    matrix[3, 1] = 0.2  # TXC -> Tempo (Complex = Fast)

    # Logic for Key (Target 2)
    # Key is derived from Warmth(WI) and Color
    matrix[2, 2] = 0.6  # WI -> Key
    matrix[5, 2] = 0.4  # Color -> Key

    # Logic for Energy (Target 3)
    # Energy is derived from NLL, TXC, ORI
    matrix[1, 3] = 0.3  # NLL -> Energy
    matrix[3, 3] = 0.5  # TXC -> Energy (Complex = High Energy)
    matrix[4, 3] = 0.2  # ORI -> Energy

    # Logic for Instruments (Target 4)
    # Instruments are derived from Style and Scene
    matrix[0, 4] = 0.3  # Scene -> Inst
    matrix[6, 4] = 0.6  # Style -> Inst
    matrix[2, 4] = 0.1  # WI -> Inst

    # Logic for Rhythm Density (Target 5)
    # Rhythm is derived from Complexity(TXC) and Orientation(ORI)
    matrix[3, 5] = 0.7  # TXC -> Rhythm
    matrix[4, 5] = 0.3  # ORI -> Rhythm

    return sources, targets, matrix

# ------------------- 메인 시각화 함수 -------------------
def visualize_attention(record, save_path=None):
    sources, targets, matrix = calculate_attention_matrix(record)
    
    # Setup Plot
    plt.figure(figsize=(12, 8))
    sns.set(font_scale=1.1)
    sns.set_style("whitegrid")
    
    # Create Heatmap
    ax = sns.heatmap(matrix, annot=True, fmt=".2f", cmap="viridis", 
                     xticklabels=targets, yticklabels=sources,
                     cbar_kws={'label': 'Attention Weight (Influence)'},
                     linewidths=.5, linecolor='black')
    
    # Styling
    plt.title(f"Cross-Modal Attention Matrix: {sources[0].split(': ')[1].upper()}", fontsize=16, weight='bold', pad=20)
    plt.xlabel("Target Audio Parameters (Generated)", fontsize=12, weight='bold', labelpad=10)
    plt.ylabel("Source Visual Features (Extracted)", fontsize=12, weight='bold', labelpad=10)
    
    # Rotate labels
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()

# ------------------- 실행 -------------------
if __name__ == "__main__":
    records = load_data(CONTROL_SHEET_PATH)
    print(f"Loaded {len(records)} records.")
    
    for i, rec in enumerate(records[:3]):
        out_name = f"viz_matrix_{i:02d}.png"
        visualize_attention(rec, save_path=out_name)
