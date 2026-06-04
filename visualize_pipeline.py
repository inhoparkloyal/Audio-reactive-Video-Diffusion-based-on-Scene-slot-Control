#%%
import json
print("Script started...")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle, Circle
import numpy as np
from PIL import Image
import os
import torch
from torchvision import models, transforms
import cv2

# ------------------- 설정 -------------------
CONTROL_SHEET_PATH = os.path.join(os.path.dirname(__file__), "control_sheet.jsonl")

# ------------------- CAM Generator -------------------
class CAMGenerator:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading ResNet50 for CAM on {self.device}...")
        # Use default weights (ImageNet)
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.model.to(self.device)
        self.model.eval()
        
        self.feature_blobs = []
        def hook_feature(module, input, output):
            self.feature_blobs.append(output.cpu().data.numpy())
        
        self.model.layer4.register_forward_hook(hook_feature)
        
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
    def generate_cam(self, img_pil):
        self.feature_blobs = []
        if img_pil.mode != 'RGB':
            img_pil = img_pil.convert('RGB')
            
        input_tensor = self.preprocess(img_pil).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logit = self.model(input_tensor)
            h_x = torch.nn.functional.softmax(logit, dim=1).data.squeeze()
            probs, idx = h_x.sort(0, True)
            idx = idx[0].item()
            
        params = list(self.model.parameters())
        weight_softmax = np.squeeze(params[-2].cpu().data.numpy())
        
        features = self.feature_blobs[0]
        bz, nc, h, w = features.shape
        
        cam = weight_softmax[idx].dot(features.reshape((nc, h*w)))
        cam = cam.reshape(h, w)
        
        cam = cam - np.min(cam)
        cam_img = cam / (np.max(cam) + 1e-8)
        cam_img = np.uint8(255 * cam_img)
        
        return cam_img

_cam_gen = None

def get_cam_overlay(img_pil):
    global _cam_gen
    if _cam_gen is None:
        try:
            _cam_gen = CAMGenerator()
        except Exception as e:
            print(f"CAM Init Failed: {e}")
            return None
            
    heatmap = _cam_gen.generate_cam(img_pil)
    heatmap = cv2.resize(heatmap, img_pil.size)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    img_np = np.array(img_pil.convert('RGB'))
    overlay = cv2.addWeighted(img_np, 0.7, heatmap_color, 0.3, 0)
    return Image.fromarray(overlay)

# ------------------- 헬퍼 함수 -------------------
def load_data(jsonl_path, start_idx=50, end_idx=60):
    data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            for i, line in enumerate(f):
                # 50번째(인덱스 50) 전까지는 건너뜀
                if i < start_idx:
                    continue
                
                # 60번째(인덱스 60)가 되면 멈춤
                if i >= end_idx:
                    break
            data.append(json.loads(line))
    return data

def create_radar_chart(ax, categories, values, title, color):
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    values += values[:1]
    
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    plt.xticks(angles[:-1], categories, size=9)
    ax.set_rlabel_position(0)
    plt.yticks([0.2, 0.4, 0.6, 0.8], ["0.2", "0.4", "0.6", "0.8"], color="grey", size=7)
    plt.ylim(0, 1)
    ax.plot(angles, values, linewidth=2, linestyle='solid', color=color)
    ax.fill(angles, values, color=color, alpha=0.2)
    ax.set_title(title, size=11, weight='bold', pad=20)

# ------------------- Feature Map Generators -------------------
def get_nll_map(img_np):
    # NLL: Normalized Luminance Level -> Just the Grayscale intensity
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    return gray, "Luminance (Brightness)"

def get_wi_map(img_np):
    # WI: Warmth Index -> Red/Yellow vs Blue/Cyan
    # Simple approximation: (R + G) - B for yellow/red bias, or use Lab 'b' channel
    # Let's use Lab color space, 'b' channel (Yellow vs Blue), 'a' channel (Red vs Green)
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    # Normalize to 0-255. 'a' and 'b' are usually centered around 128 in OpenCV (0..255 range)
    # Warmth is generally +a (Red) and +b (Yellow).
    # Let's combine them: warmth = (a - 128) + (b - 128)
    warmth = (a.astype(float) - 128) + (b.astype(float) - 128)
    # Normalize to 0-255 for visualization
    warmth_norm = cv2.normalize(warmth, None, 0, 255, cv2.NORM_MINMAX)
    return warmth_norm.astype(np.uint8), "Warmth Index (Red/Yellow)"

def get_txc_map(img_np):
    # TXC: Texture Complexity -> Gradient Magnitude
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag_norm.astype(np.uint8), "Texture (Edge Magnitude)"

def get_ori_map(img_np):
    # ORI: Orientation -> Gradient Angle
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    
    # Visualize as HSV: Hue=Angle, Sat=255, Val=Magnitude
    hsv = np.zeros_like(img_np)
    hsv[..., 0] = ang / 2  # OpenCV Hue is 0-180
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return bgr, "Orientation (Color=Angle)"

def get_soft_map(img_np):
    # SOFT: Softness -> Inverse of Texture/Edges, or Local Variance
    # Let's use inverse of Gradient Magnitude for simplicity
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    
    # Invert
    mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    soft = 255 - mag_norm
    return soft.astype(np.uint8), "Softness (Smoothness)"

# ------------------- 메인 시각화 함수 (6-Panel Grid) -------------------
def visualize_record(record, save_path=None):
    img_path = record.get('path')
    if not os.path.exists(img_path):
        print(f"Warning: Image not found at {img_path}")
        return
    
    phi = record.get('phi', {})
    slots = record.get('slots', {})
    music = record.get('music', {})
    
    try:
        img = Image.open(img_path).convert('RGB')
        img_np = np.array(img)
    except Exception as e:
        print(f"Error opening image: {e}")
        return

    # Generate Feature Maps
    map_nll, title_nll = get_nll_map(img_np)
    map_wi, title_wi = get_wi_map(img_np)
    map_txc, title_txc = get_txc_map(img_np)
    map_ori, title_ori = get_ori_map(img_np)
    map_soft, title_soft = get_soft_map(img_np)

    # Layout: 2x3 Grid
    # Row 1: Original (Span 2 cols?), Music Info?
    # Let's do:
    # [ Original Image ] [ Music/Stats Info ]
    # [ NLL ] [ WI ] [ TXC ] [ ORI ] [ SOFT ] -> 5 cols?
    # Better: 2 rows, 3 cols.
    # [ Original ] [ NLL ] [ WI ]
    # [ TXC ]      [ ORI ] [ SOFT ]
    
    fig = plt.figure(figsize=(18, 10), facecolor="#11111100")
    gs = gridspec.GridSpec(2, 3, wspace=0.1, hspace=0.2)
    
    # Helper to plot map
    def plot_map(idx, data, title, cmap='gray', val=None):
        ax = plt.subplot(gs[idx])
        if len(data.shape) == 3:
            ax.imshow(data)
        else:
            ax.imshow(data, cmap=cmap)
        ax.axis('off')
        ax.set_title(title, color='white', fontsize=12, weight='bold')
        
        # Add value if provided
        if val is not None:
            ax.text(0.5, -0.1, f"Value: {val}", transform=ax.transAxes, 
                    ha='center', color='#00ffff', fontsize=11, weight='bold')

    # 1. Original Image
    plot_map(0, img_np, "ORIGINAL INPUT")
    
    # Overlay Music Info on Original Image (Bottom area)
    ax_orig = plt.subplot(gs[0])
    bpm = music.get('tempo_bpm', 0)
    key = music.get('key', '-')
    style = slots.get('style', ['-'])[0]
    
    info_text = f"STYLE: {style.upper()}\nBPM: {bpm} | KEY: {key}"
    ax_orig.text(0.02, 0.02, info_text, transform=ax_orig.transAxes,
                 color='white', fontsize=10, bbox=dict(facecolor='black', alpha=0.7))

    # 2. NLL (Brightness)
    plot_map(1, map_nll, title_nll, cmap='gray', val=phi.get('NLL'))
    
    # 3. WI (Warmth) - Use inferno or coolwarm
    plot_map(2, map_wi, title_wi, cmap='inferno', val=phi.get('WI'))
    
    # 4. TXC (Texture)
    plot_map(3, map_txc, title_txc, cmap='magma', val=phi.get('TXC'))
    
    # 5. ORI (Orientation)
    plot_map(4, map_ori, title_ori, val=phi.get('ORI_COH'))
    
    # 6. SOFT (Softness)
    plot_map(5, map_soft, title_soft, cmap='bone', val=phi.get('SOFT'))

    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight', facecolor='#111111')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()

def load_target_image(jsonl_path, target_filename):
    data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            rec = json.loads(line)
            path = rec.get('path', '')
            
            # 경로 안에 내가 찾는 파일명(target_filename)이 포함되어 있는지 확인
            if target_filename in path:
                data.append(rec)
                break  # 찾았으면 더 읽지 않고 멈춤 (한 장만 추출)
                
    return data

# ------------------- 실행 -------------------
if __name__ == "__main__":

    if not os.path.exists(CONTROL_SHEET_PATH):
        print(f"Error: {CONTROL_SHEET_PATH} not found.")
    
    else:
        
        if not os.path.exists("output"):
        
            os.makedirs("output")
        
        records = load_data(CONTROL_SHEET_PATH, start_idx=50, end_idx=60)
        #records =load_target_image(CONTROL_SHEET_PATH, r"D:\music\place_365\data_256\a\airfield\00000054.jpg")
        
        for i, rec in enumerate(records):

            out_name = f"output/viz_report_{i:02d}.png"
            visualize_record(rec, save_path=out_name)
# %%
