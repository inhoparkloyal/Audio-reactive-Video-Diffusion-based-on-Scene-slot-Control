import json
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np
from PIL import Image
import os
import cv2

# ------------------- 설정 -------------------
CONTROL_SHEET_PATH = os.path.join(os.path.dirname(__file__), "control_sheet.jsonl")

# ------------------- Feature Map Generators (Reused) -------------------
def get_nll_map(img_np):
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    return gray, "Brightness (NLL)"

def get_wi_map(img_np):
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    warmth = (a.astype(float) - 128) + (b.astype(float) - 128)
    warmth_norm = cv2.normalize(warmth, None, 0, 255, cv2.NORM_MINMAX)
    return warmth_norm.astype(np.uint8), "Warmth (WI)"

def get_txc_map(img_np):
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag_norm.astype(np.uint8), "Complexity (TXC)"

def get_ori_map(img_np):
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    hsv = np.zeros_like(img_np)
    hsv[..., 0] = ang / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return bgr, "Orientation (ORI)"

# ------------------- 헬퍼 함수 -------------------
def load_data(jsonl_path):
    data = []
    if not os.path.exists(jsonl_path): return []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 10: break
            data.append(json.loads(line))
    return data

def draw_panel_box(ax, text, subtext=None, color='#333333', text_color='white'):
    # 꽉 찬 박스 그리기
    ax.add_patch(FancyBboxPatch((0.05, 0.05), 0.9, 0.9, boxstyle="round,pad=0.05", 
                                fc=color, ec='none', transform=ax.transAxes))
    ax.text(0.5, 0.6, text, transform=ax.transAxes, ha='center', va='center', 
            fontsize=14, weight='bold', color=text_color)
    if subtext:
        ax.text(0.5, 0.3, subtext, transform=ax.transAxes, ha='center', va='center', 
                fontsize=10, color='#cccccc')
    ax.axis('off')

def draw_arrow_between(fig, ax1, ax2, text=None):
    # ax1 오른쪽에서 ax2 왼쪽으로 화살표
    xyA = (1.0, 0.5) # ax1 right
    xyB = (0.0, 0.5) # ax2 left
    con = ConnectionPatch(xyA=xyA, xyB=xyB, coordsA="axes fraction", coordsB="axes fraction",
                          axesA=ax1, axesB=ax2, arrowstyle="-|>", color="white", lw=2, mutation_scale=20)
    fig.add_artist(con)
    
    if text:
        # 텍스트 위치 계산 (중간)
        # Note: This is tricky with different axes. Simplified approach:
        # Just put text on the right side of ax1
        ax1.text(1.15, 0.5, text, transform=ax1.transAxes, ha='center', va='center', 
                 color='#00ffff', fontsize=9, weight='bold', 
                 bbox=dict(facecolor='#111111', edgecolor='none', alpha=0.7))

# ------------------- 메인 시각화 함수 -------------------
def visualize_full_flow(record, save_path=None):
    img_path = record.get('path')
    if not os.path.exists(img_path): return
    
    phi = record.get('phi', {})
    slots = record.get('slots', {})
    music = record.get('music', {})
    scene_topk = record.get('scene_topk', [])
    top_label = scene_topk[0]['label'] if scene_topk else "unknown"
    
    try:
        img = Image.open(img_path).convert('RGB')
        img_np = np.array(img)
    except: return

    # Generate Maps
    map_nll, _ = get_nll_map(img_np)
    map_wi, _ = get_wi_map(img_np)
    map_txc, _ = get_txc_map(img_np)
    map_ori, _ = get_ori_map(img_np)

    # Layout: 5 Rows x 3 Columns
    # Col 1: Visual Map (Image)
    # Col 2: Logic Description (Arrow area) -> We will use spacing for this
    # Col 3: Audio Parameter (Box)
    
    fig = plt.figure(figsize=(14, 12), facecolor='#111111')
    
    # Grid: 5 rows, 3 columns (Image, Arrow/Logic, Audio)
    # Width ratios: Image(3), Logic(1), Audio(2)
    gs = gridspec.GridSpec(5, 3, width_ratios=[3, 1, 2], hspace=0.3, wspace=0.1)
    
    # Title
    fig.text(0.05, 0.96, f"END-TO-END GENERATION FLOW: {top_label.upper()}", 
             color='white', fontsize=20, weight='bold')

    # --- Row 1: Scene -> Ambience ---
    ax_img1 = plt.subplot(gs[0, 0])
    ax_img1.imshow(img_np)
    ax_img1.set_title("INPUT: SCENE IMAGE", color='white', fontsize=10, loc='left')
    ax_img1.axis('off')
    
    ax_res1 = plt.subplot(gs[0, 2])
    ambience = slots.get('ambience', ['-'])[0].replace('_', ' ').upper()
    draw_panel_box(ax_res1, ambience, "AMBIENCE / MOOD", color='#8e44ad')
    
    draw_arrow_between(fig, ax_img1, ax_res1, f"Scene: {top_label}\n-> Context Mapping")

    # --- Row 2: NLL -> BPM ---
    ax_img2 = plt.subplot(gs[1, 0])
    ax_img2.imshow(map_nll, cmap='gray')
    ax_img2.set_title(f"FEATURE: BRIGHTNESS (NLL={phi.get('NLL')})", color='#aaaaaa', fontsize=10, loc='left')
    ax_img2.axis('off')
    
    ax_res2 = plt.subplot(gs[1, 2])
    bpm = music.get('tempo_bpm', 0)
    draw_panel_box(ax_res2, f"{bpm} BPM", "TEMPO", color='#e74c3c')
    
    nll_val = float(phi.get('NLL', 0))
    logic_text = "Bright -> Fast" if nll_val > 0.5 else "Dim -> Slow"
    draw_arrow_between(fig, ax_img2, ax_res2, logic_text)

    # --- Row 3: WI -> Key ---
    ax_img3 = plt.subplot(gs[2, 0])
    ax_img3.imshow(map_wi, cmap='inferno')
    ax_img3.set_title(f"FEATURE: WARMTH (WI={phi.get('WI')})", color='#aaaaaa', fontsize=10, loc='left')
    ax_img3.axis('off')
    
    ax_res3 = plt.subplot(gs[2, 2])
    key = music.get('key', '-')
    draw_panel_box(ax_res3, key, "KEY / MODE", color='#f39c12')
    
    wi_val = float(phi.get('WI', 0))
    logic_text = "Warm -> Major" if wi_val > 0.5 else "Cool -> Minor"
    draw_arrow_between(fig, ax_img3, ax_res3, logic_text)

    # --- Row 4: TXC -> Energy ---
    ax_img4 = plt.subplot(gs[3, 0])
    ax_img4.imshow(map_txc, cmap='magma')
    ax_img4.set_title(f"FEATURE: COMPLEXITY (TXC={phi.get('TXC')})", color='#aaaaaa', fontsize=10, loc='left')
    ax_img4.axis('off')
    
    ax_res4 = plt.subplot(gs[3, 2])
    energy = int(music.get('energy', 0)*100)
    draw_panel_box(ax_res4, f"{energy}%", "ENERGY LEVEL", color='#d35400')
    
    txc_val = float(phi.get('TXC', 0))
    logic_text = "Complex -> High" if txc_val > 0.2 else "Simple -> Low"
    draw_arrow_between(fig, ax_img4, ax_res4, logic_text)

    # --- Row 5: ORI/Color -> Instruments ---
    ax_img5 = plt.subplot(gs[4, 0])
    ax_img5.imshow(map_ori) # ORI map is colorful
    hue = slots.get('hue_primary', ['-'])[0]
    ax_img5.set_title(f"FEATURE: COLOR/ORI ({hue.upper()})", color='#aaaaaa', fontsize=10, loc='left')
    ax_img5.axis('off')
    
    ax_res5 = plt.subplot(gs[4, 2])
    instrs = "\n".join(music.get('instrument_family', [])[:2])
    draw_panel_box(ax_res5, instrs, "INSTRUMENTS", color='#27ae60')
    
    draw_arrow_between(fig, ax_img5, ax_res5, f"{hue.title()} Vibe")

    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight', facecolor='#111111')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()

# ------------------- 실행 -------------------
if __name__ == "__main__":
    records = load_data(CONTROL_SHEET_PATH)
    print(f"Loaded {len(records)} records.")
    
    for i, rec in enumerate(records[:3]):
        out_name = f"viz_flow_{i:02d}.png"
        visualize_full_flow(rec, save_path=out_name)
