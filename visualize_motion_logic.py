import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import librosa
import librosa.display
import torch
import soundfile as sf
import cv2
from PIL import Image
from transformers import AutoProcessor, MusicgenForConditionalGeneration, set_seed

# Import video_render logic
import video_render

# ------------------- Configuration -------------------
MODEL_ID = "facebook/musicgen-small"
SVD_MODEL_ID = "stabilityai/stable-video-diffusion-img2vid-xt"
SEED = 42
TEMP_AUDIO_PATH = "temp_motion_viz.wav"
CONTROL_SHEET_PATH = os.path.join(os.path.dirname(__file__), "control_sheet.jsonl")
# Use a specific image for demo
DEMO_IMAGE_PATH = r"d:\music\place_365\val_256\val_256\Places365_val_00000352.jpg"

# ------------------- 1. Generate Audio (MusicGen) -------------------
def generate_audio_sample(record):
    print("Loading MusicGen model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = MusicgenForConditionalGeneration.from_pretrained(MODEL_ID).to(device)

    # Build prompt
    music = record.get("music", {})
    style = (record.get("slots", {}).get("style") or ["cinematic"])[0]
    prompt = f"{style} ambient, {music.get('tempo_bpm', 90)} bpm, {music.get('instrument_family', ['piano'])[0]}"
    print(f"Prompt: {prompt}")

    inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(device)
    
    print("Generating 5s audio...")
    set_seed(SEED)
    audio_values = model.generate(**inputs, max_new_tokens=250, guidance_scale=3.0)
    
    sampling_rate = model.config.audio_encoder.sampling_rate
    audio_np = audio_values[0, 0].cpu().numpy()
    
    # Save to temp file for video_render to read
    sf.write(TEMP_AUDIO_PATH, audio_np, sampling_rate)
    return TEMP_AUDIO_PATH, audio_np, sampling_rate, prompt

# ------------------- 2. Calculate Motion & Generate Frames (SVD) -------------------
def generate_video_frames(audio_path, image_path, fps=8): # Low FPS for demo speed
    print("Calculating motion dynamics & Generating Frames...")
    
    # Mock configuration
    audio_cfg = {
        "w_h": 0.4, "w_p": 0.6, 
        "onset_boost": 0.5,
        "tempo_hint": None,
        "beat_eps_scale": 0.1,
        "smooth_mul": 1.0,
        "aev_gamma": 1.0,
        "energy": 0.8, "rhythm": 3,
        "brightness": 0.5, "reverb": "room",
        "mode": "major", "hue_primary": "orange"
    }
    
    # 1. Make Schedule
    sched = video_render.make_schedule(audio_path, fps=fps, audio_cfg=audio_cfg)
    
    # 2. Build Trajectory
    traj = video_render.build_motion_traj(
        schedule=sched, fps=fps,
        aev_gain=1.5, g_tx=5.0, g_ty=5.0, g_scale=2.0, # Exaggerated for visibility
        beat_sigma=0.05,
        svd_motion_min=100, svd_motion_max=180, # High motion bucket
        svd_noise_min=0.1, svd_noise_max=0.2
    )
    
    # 3. SVD Inference (Generate Frames) -> MOCK VERSION due to Memory Constraints
    print("Generating Frames (Mock SVD + Real Warping)...")
    
    # Load Init Image
    init_im = Image.open(image_path).convert("RGB")
    init_im = init_im.resize((512, 512)) # Resize for demo
    base_np = np.array(init_im)
    
    num_frames = len(sched["items"])
    print(f"Generating {num_frames} frames...")
    
    # 4. Apply Warping (Post-Processing)
    processed_frames = []
    
    # We simulate SVD "drift" or "dreaming" by just using the base image
    # In a real run, SVD would change the content slightly.
    # Here we focus on the CAMERA MOTION which is the key logic.
    
    for i in range(num_frames):
        # Get trajectory values
        tx = traj["tx"][i]
        ty = traj["ty"][i]
        th = traj["theta"][i]
        sc = traj["scale"][i]
        
        # Apply Warp
        # video_render.warp_abs uses cv2.warpAffine
        # We need to ensure tx, ty are scaled if needed, but here 512x512 is standard.
        
        warped = video_render.warp_abs(base_np, tx, ty, th, sc)
        
        # Add a visual indicator of "Beat" on the frame itself?
        # If on beat, flash white slightly
        if sched["items"][i]["on_beat"]:
            warped = cv2.addWeighted(warped, 0.7, np.ones_like(warped)*255, 0.3, 0)
            
        processed_frames.append(warped)
        
    return sched, traj, processed_frames

# ------------------- 3. Visualize -------------------
def visualize_motion_logic(audio_np, sr, sched, traj, frames, prompt, save_path):
    print("Rendering visualization...")
    
    # Extract Data
    items = sched["items"]
    t = np.array([it["t"] for it in items])
    # Limit data to frames length
    n_frames = len(frames)
    t = t[:n_frames]
    
    tx = np.array(traj["tx"])[:n_frames]
    ty = np.array(traj["ty"])[:n_frames]
    scale = np.array(traj["scale"])[:n_frames]
    
    # Beat times
    on_beat = np.array([it["on_beat"] for it in items])[:n_frames]
    beat_times = t[on_beat == 1]
    
    # Setup Figure
    fig = plt.figure(figsize=(20, 14))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1, 1], hspace=0.3)
    
    # --- Panel 1: Video Filmstrip (Top) ---
    ax_strip = fig.add_subplot(gs[0])
    ax_strip.axis('off')
    
    # Select 5 representative frames
    indices = np.linspace(0, n_frames-1, 5, dtype=int)
    
    # Create a composite image
    strip_imgs = []
    for idx in indices:
        img = frames[idx]
        # Add border if beat?
        # Add timestamp text
        img_cv = img.copy()
        cv2.putText(img_cv, f"{t[idx]:.1f}s", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        strip_imgs.append(img_cv)
        
    # Concatenate horizontally
    full_strip = np.hstack(strip_imgs)
    ax_strip.imshow(full_strip)
    ax_strip.set_title("1. Generated Video Frames (SVD + Motion Warp)", fontsize=16, weight='bold')
    
    # Draw lines connecting frames to timeline?
    # It's hard to draw lines across subplots easily in matplotlib without transforms.
    # We will just align X-axis visually.
    
# ------------------- 3. Visualize (Revised: Video + AEV + Motion) -------------------
def visualize_motion_heatmaps(audio_np, sr, sched, traj, frames, prompt, save_path, video_path=None):
    print("Rendering revised visualization (Video + AEV + Motion)...")
    
    # Use dark background for "Cyberpunk/Tech" look
    with plt.style.context('dark_background'):
        
        # Extract Data
        items = sched["items"]
        t = np.array([it["t"] for it in items])
        aev = np.array([it["aev"] for it in items]) # Audio Energy Vector
        
        n_frames = len(frames)
        t = t[:n_frames]
        aev = aev[:n_frames]
        
        # 1. Audio Spectrogram
        S = librosa.feature.melspectrogram(y=audio_np, sr=sr, n_mels=128, fmax=8000)
        S_dB = librosa.power_to_db(S, ref=np.max)
        duration = t[-1]
        S_dB = S_dB[:, :int(duration * sr / 512)]
        
        # 2. Camera Warp (Tx, Ty, Theta, Scale)
        tx = np.array(traj["tx"])[:n_frames]
        ty = np.array(traj["ty"])[:n_frames]
        th = np.array(traj["theta"])[:n_frames]
        sc = (np.array(traj["scale"])[:n_frames] - 1.0) * 100 
        
        warp_data = np.vstack([tx, ty, th, sc])
        warp_labels = ["Pan X", "Pan Y", "Rotate", "Zoom"]
        
        # Beat times
        on_beat = np.array([it["on_beat"] for it in items])[:n_frames]
        beat_times = t[on_beat == 1]
        
        # --- Plotting ---
        fig = plt.figure(figsize=(20, 15))
        gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1.5, 1.5], hspace=0.3)
        
        # Ax1: Original Video Filmstrip
        ax_video = fig.add_subplot(gs[0])
        ax_video.axis('off')
        ax_video.set_title("1. Generated Video Preview (Real Output)", fontsize=16, weight='bold', loc='left', color='#E0E0E0')
        
        video_frames = []
        if video_path and os.path.exists(video_path):
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Pick 6 evenly spaced frames
            frame_indices = np.linspace(0, total_frames-1, 6, dtype=int)
            
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # Resize for strip
                    h, w = frame.shape[:2]
                    new_h = 250
                    new_w = int(w * (new_h / h))
                    frame = cv2.resize(frame, (new_w, new_h))
                    video_frames.append(frame)
            cap.release()
        else:
            # Fallback to generated frames if video not found
            print("Video not found, using generated frames for preview.")
            indices = np.linspace(0, len(frames)-1, 6, dtype=int)
            for idx in indices:
                video_frames.append(frames[idx])

        if video_frames:
            # Add borders and timestamps
            display_frames = []
            for i, vf in enumerate(video_frames):
                # Add timestamp text
                vf_copy = vf.copy()
                # Add a subtle border
                vf_copy = cv2.copyMakeBorder(vf_copy, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(50, 50, 50))
                display_frames.append(vf_copy)
                
            full_strip = np.hstack(display_frames)
            ax_video.imshow(full_strip)
        else:
            ax_video.text(0.5, 0.5, "No Video Available", ha='center', va='center', color='white')

        # Ax2: Mel Spectrogram + AEV Overlay
        ax_spec = fig.add_subplot(gs[1])
        # Use 'inferno' for a more vibrant look
        librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, fmax=8000, ax=ax_spec, cmap='inferno')
        ax_spec.set_title("2. Audio Energy (AEV) vs. Spectrogram Correlation", fontsize=16, weight='bold', loc='left', color='#E0E0E0')
        ax_spec.set_xlabel("")
        ax_spec.set_xticklabels([])
        ax_spec.tick_params(axis='y', colors='#AAAAAA')
        ax_spec.set_ylabel("Frequency (Hz)", color='#AAAAAA', fontsize=12)
        
        # Overlay AEV
        ax_aev = ax_spec.twinx()
        # Use a bright Cyan/Turquoise for the AEV line to pop against the dark/inferno background
        aev_color = '#00FFFF' 
        ax_aev.plot(t, aev, color=aev_color, linewidth=3, label='AEV (Energy Flow)', alpha=0.9)
        # Add a glow effect by plotting thicker lines with lower alpha underneath
        ax_aev.plot(t, aev, color=aev_color, linewidth=6, alpha=0.3)
        ax_aev.plot(t, aev, color=aev_color, linewidth=10, alpha=0.1)
        
        ax_aev.fill_between(t, aev, color=aev_color, alpha=0.05)
        ax_aev.set_ylabel("AEV Magnitude", color=aev_color, fontsize=12, weight='bold')
        ax_aev.tick_params(axis='y', colors=aev_color)
        ax_aev.set_ylim(0, 1.1)
        
        # Legend with dark background
        leg = ax_aev.legend(loc='upper right', facecolor='#202020', framealpha=0.8, labelcolor='white', edgecolor='none')

        # Ax3: Camera Warp Heatmap
        ax_warp = fig.add_subplot(gs[2], sharex=ax_spec)
        max_val = np.max(np.abs(warp_data)) + 1e-9
        # Use 'RdBu_r' (Red-Blue reversed) so Red is positive (Zoom In) and Blue is negative (Zoom Out)
        im_warp = ax_warp.imshow(warp_data, aspect='auto', cmap='RdBu_r', interpolation='nearest', vmin=-max_val, vmax=max_val)
        
        ax_warp.set_yticks(np.arange(len(warp_labels)))
        ax_warp.set_yticklabels(warp_labels, fontsize=11, fontweight='bold', color='#DDDDDD')
        ax_warp.set_title("3. Resulting Camera Motion (Driven by AEV)", fontsize=16, weight='bold', loc='left', color='#E0E0E0')
        ax_warp.set_xlabel("Time (seconds)", fontsize=12, color='#AAAAAA')
        ax_warp.tick_params(axis='x', colors='#AAAAAA')
        
        # Overlay Beats on all
        for ax in [ax_spec, ax_warp]:
            for bt in beat_times:
                if bt <= duration:
                    # White dashed line for beats
                    ax.axvline(x=bt, color='white', linestyle='--', alpha=0.4, linewidth=1)
                    if ax == ax_spec:
                        ax.text(bt, 7500, "BEAT", color='white', fontsize=9, rotation=90, verticalalignment='top', alpha=0.8)

        # Fix extent for warp heatmap
        im_warp.set_extent([0, duration, -0.5, 3.5])
        
        plt.suptitle(f"Audio-Driven Video Logic: AEV & Motion Correlation\nPrompt: {prompt}", fontsize=20, weight='bold', color='white')
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#121212') # Dark background for the saved file
        print(f"Saved: {save_path}")
        plt.close()

# ------------------- Main -------------------
def load_existing_samples(limit=10):
    """
    Scans control_sheet3.jsonl and finds entries that have corresponding
    audio files in D:\\music\\place_365\\audio_5s.
    Also looks for video files in D:\\music\\place_365\\music_video.
    
    Groups by CATEGORY to ensure diversity.
    """
    jsonl_path = r"D:\music\control_sheet3.jsonl"
    audio_base = r"D:\music\place_365\audio_5s"
    video_base = r"D:\music\place_365\music_video"
    
    samples = []
    seen_categories = set()
    
    if not os.path.exists(jsonl_path):
        print(f"Control sheet not found: {jsonl_path}")
        return []
        
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if len(samples) >= limit: break
            try:
                rec = json.loads(line)
                full_img_path = rec.get("path", "")
                if "data_256" not in full_img_path: continue
                
                # Extract category from path
                # e.g. .../data_256/a/airfield/00000001.jpg -> category: airfield
                parts = full_img_path.split(os.sep)
                # Find 'data_256' index
                try:
                    idx = parts.index("data_256")
                    # Structure: data_256 / letter / category / file
                    if len(parts) > idx + 2:
                        category = parts[idx + 2]
                    else:
                        category = "unknown"
                except ValueError:
                    category = "unknown"
                
                # Skip if we already have this category
                if category in seen_categories:
                    continue
                
                rel_path = full_img_path.split("data_256")[-1].strip(os.sep)
                rel_dir = os.path.dirname(rel_path)
                fname = os.path.basename(rel_path)
                base_name = os.path.splitext(fname)[0]
                
                # Check if audio exists
                audio_path = os.path.join(audio_base, rel_dir, f"{base_name}.wav")
                # Check if video exists
                video_path = os.path.join(video_base, rel_dir, f"{base_name}.mp4")
                
                if os.path.exists(audio_path) and os.path.exists(full_img_path):
                    samples.append({
                        "record": rec,
                        "image_path": full_img_path,
                        "audio_path": audio_path,
                        "video_path": video_path,
                        "id": base_name,
                        "category": category
                    })
                    seen_categories.add(category)
                    
            except Exception as e:
                continue
                
    return samples

if __name__ == "__main__":
    # Use existing samples from control_sheet3.jsonl
    print("Scanning for existing samples (One per Category)...")
    samples = load_existing_samples(10)
    
    if samples:
        print(f"Found {len(samples)} unique category samples. Processing...")
        for i, s in enumerate(samples):
            print(f"\n--- Processing Sample {i+1}/{len(samples)} ---")
            print(f"Category: {s['category']}")
            print(f"ID: {s['id']}")
            
            # 1. Load Audio
            try:
                audio_np, sr = librosa.load(s['audio_path'], sr=None)
            except Exception as e:
                print(f"Error loading audio: {e}")
                continue
                
            # Get prompt
            prompt = "Unknown"
            if "music" in s["record"]:
                m = s["record"]["music"]
                prompt = f"[{s['category']}] {m.get('style', [''])[0]} {m.get('ambience', [''])[0]}, {m.get('tempo_bpm')} bpm"
            
            # 2. Generate Video Frames (Logic Only)
            try:
                sched, traj, frames = generate_video_frames(s['audio_path'], s['image_path'])
                
                # 3. Visualize
                save_name = f"viz_category_{s['category']}_{s['id']}.png"
                visualize_motion_heatmaps(audio_np, sr, sched, traj, frames, prompt, save_name, video_path=s['video_path'])
            except Exception as e:
                print(f"Error processing sample {s['id']}: {e}")
                import traceback
                traceback.print_exc()
                
    else:
        print("No matching existing samples found.")
