# Audio-Reactive Video Diffusion based on Scene-Slot Control

Scene-aware, audio-reactive video generation pipeline for turning still scene images into short music videos. The code extracts semantic and visual scene slots from images, maps those slots to music-generation controls, generates or consumes matching audio, builds beat-aware motion schedules, and renders video with diffusion-based animation models.

## What This Repository Does

The project is organized around a scene-slot control sheet. Each image is analyzed into structured visual descriptors such as scene category, indoor/outdoor probability, brightness, warmth, texture density, lighting type, color palette, style, ambience, and spatial openness. Those scene slots are then converted into music controls such as tempo, key, energy, rhythm density, brightness, reverb space, articulation, and instrument family.

The generated audio is analyzed again to derive frame-level motion controls. The renderer uses those controls to synchronize camera movement, scale, rotation, diffusion motion settings, and color/tone changes with beats and audio energy.

Typical flow:

```text
images
  -> Places365 scene/slot extraction
  -> control_sheet.jsonl
  -> scene-conditioned music controls
  -> MusicGen audio
  -> audio emotion + beat schedule
  -> motion trajectory
  -> Stable Video Diffusion or AnimateDiff video
  -> metric/GPT evaluation
```

## Repository Layout

```text
.
├── feat_places.py / feat_places_train.py   # Places365 scene classification and slot extraction
├── control_sheet.py                        # image records -> music control records
├── swap.py                                 # indoor/outdoor correction from Places365 IO map
├── utils.py                                # scene-prior correction for energy, rhythm, ambience, reverb
├── music_render.py                         # MusicGen prompt building and WAV generation
├── planner.py                              # audio schedule and motion trajectory JSON generation
├── video_render.py                         # Stable Video Diffusion renderer path
├── video_render_ani.py                     # AnimateDiff renderer with optional YOLO foreground masks
├── eval_scene_audio.py                     # schedule/trajectory beat-sync evaluation
├── eval_tot.py                             # rendered video evaluation with optical flow metrics
├── gpt_eval_prepare.py / gpt_eval.py       # GPT-based AV-sync/flicker scoring workflow
├── visualize_*.py                          # diagnostic figures for slots, motion, attention, pipeline
└── places365/                              # Places365 labels, IO map, prototxts, demos, helper scripts
```

Large datasets, generated JSONL files, model weights, rendered videos, and evaluation outputs are intentionally ignored by Git. See [.gitignore](.gitignore).

## Main Data Files

Generated files are JSONL unless noted otherwise.

`images.jsonl` or `images_demo.jsonl` contains one record per image:

```json
{
  "image_id": "00000054.jpg",
  "path": "D:/music/place_365/data_256/a/airfield/00000054.jpg",
  "scene_topk": [{"idx": 0, "label": "/a/airfield", "prob": 0.83}],
  "indoor_outdoor": {"label": "outdoor", "indoor_prob": 0.1, "outdoor_prob": 0.9},
  "phi": {"NLL": 0.62, "WI": 0.55, "TXC": 0.21, "ORI_COH": 0.18},
  "slots": {
    "ambience": ["calm_relaxed"],
    "style": ["modern_minimal"],
    "hue_primary": ["gray"]
  }
}
```

`control_sheet*.jsonl` adds music controls:

```json
{
  "image_id": "00000054.jpg",
  "path": "...",
  "slots": {"ambience": ["calm_relaxed"]},
  "music": {
    "tempo_bpm": 84,
    "key": "C-major",
    "energy": 0.53,
    "rhythm_density": 2,
    "brightness": 0.42,
    "reverb_room": "hall",
    "instrument_family": ["pads", "piano", "light_synth"]
  }
}
```

Renderer planning writes per-sample metadata under an output frame directory:

```text
_<image_stem>_frames/
├── _schedule.json   # frame-level audio energy, beats, arousal, valence, tension, phrase
├── _traj.json       # tx, ty, theta, scale, SVD motion bucket, noise
└── _plan.json       # AnimateDiff render plan, when using video_render_ani.py
```

## Setup

Use a Python environment with PyTorch, TorchVision, OpenCV, Librosa, Diffusers, Transformers, and plotting utilities. CUDA is strongly recommended for diffusion rendering.

Example baseline install:

```powershell
pip install numpy pillow opencv-python librosa scipy matplotlib pandas soundfile requests seaborn
pip install torch torchvision
pip install transformers diffusers accelerate safetensors moviepy
pip install ultralytics
```

Additional optional dependencies:

```powershell
pip install openai
```

Caffe/protobuf dependencies are only needed for the Caffe conversion/helper scripts such as `make_layer.py`, `make_places_resnet152_deploy.py`, and some scripts inside `places365/`.

## External Assets

The repo does not store large model weights or datasets. Put them locally and pass paths through CLI flags.

Common assets used by the code:

- Places365 ResNet50 weights: `resnet50_places365.pth.tar`
- Places365 category labels: `places365/categories_places365.txt`
- Places365 indoor/outdoor map: `places365/IO_places365.txt`
- MusicGen model: defaults to `facebook/musicgen-small`
- Stable Video Diffusion model: defaults to `stabilityai/stable-video-diffusion-img2vid`
- AnimateDiff adapter: defaults to `guoyww/animatediff-motion-adapter-v1-5-2`
- YOLO segmentation weights for AnimateDiff foreground masks: default `yolo11m-seg.pt`

Many scripts currently default to local Windows paths under `D:\music`. If your data lives elsewhere, pass explicit CLI arguments instead of relying on defaults.

## Pipeline

### 1. Extract Scene Slots

Use the Places365 image pipeline to classify scenes and derive low-level visual features.

```powershell
python feat_places_train.py --img_dir D:\music\place_365\data_256 --out images.jsonl --model_path D:\music\resnet50_places365.pth.tar --categories places365\categories_places365.txt --io_map places365\IO_places365.txt --infer_gt_from_dir --device cuda
```

`feat_places.py` is a related Places365 extraction path. `data_gen.py` is an older hotel-directory pipeline that can combine image heuristics, optional YOLO World cues, keyword files, and optional OpenAI LLM slot cleanup.

### 2. Build Control Sheets

Convert visual slots into music controls.

```powershell
python control_sheet.py --images_jsonl images.jsonl --out control_sheet.jsonl
```

Apply indoor/outdoor correction and reverb fixes:

```powershell
python swap.py --inp control_sheet.jsonl --out control_sheet2.jsonl --categories places365\categories_places365.txt --io places365\IO_places365.txt --fix-reverb
```

Apply scene-prior corrections to energy, rhythm density, ambience, and reverb:

```powershell
python utils.py --images images.jsonl --control control_sheet2.jsonl --out control_sheet3.jsonl --io_map places365\IO_places365.txt
```

### 3. Generate Scene-Conditioned Audio

Generate short WAV files from each control-sheet record with MusicGen.

```powershell
python music_render.py --control_sheet control_sheet3.jsonl --model_id facebook/musicgen-small --device auto --mirror_from D:\music\place_365\data_256 --mirror_to D:\music\place_365\audio_5s --save_prompt_sidecar --per_class 10
```

The output path mirrors the image path. For example:

```text
D:\music\place_365\data_256\a\airfield\00000054.jpg
-> D:\music\place_365\audio_5s\a\airfield\00000054.wav
```

If the MusicGen pipeline cannot load or generate audio, `music_render.py` can still save the prompt sidecar when `--save_prompt_sidecar` is set.

### 4. Build Audio-Reactive Motion Plans

Generate frame-level `_schedule.json` and `_traj.json` without rendering video.

```powershell
python planner.py --control control_sheet3.jsonl --mirror_from D:\music\place_365\data_256 --mirror_to D:\music\place_365\audio_5s --mirror_out_from D:\music\place_365\data_256 --mirror_out_to D:\music\place_365\music_video --fps 12 --save_plots
```

The schedule includes audio energy, beats, arousal, valence, tension, smoothness, and phrase curves. The trajectory turns those curves into translation, rotation, scale, Stable Video Diffusion motion buckets, and noise levels.

### 5. Render Video

AnimateDiff path:

```powershell
python video_render_ani.py --control control_sheet3.jsonl --mirror_from D:\music\place_365\data_256 --mirror_to D:\music\place_365\audio_5s --mirror_out_from D:\music\place_365\data_256 --mirror_out_to D:\music\place_365\music_video --fps 24 --size 512x512 --stream_ffmpeg
```

Useful options:

- `--record_index N` renders one control-sheet row.
- `--path_substr text` renders the first record whose image path contains `text`.
- `--object_mode dynamic|all|custom` controls which YOLO masks can receive stronger foreground motion.
- `--save_frames all` and `--save_base all` dump intermediate frames.

Stable Video Diffusion path:

```powershell
python video_render.py --control control_sheet3.jsonl --mirror_from D:\music\place_365\data_256 --mirror_to D:\music\place_365\audio_5s --mirror_out_from D:\music\place_365\data_256 --mirror_out_to D:\music\place_365\music_video --fps 12 --size 256x256 --stream_ffmpeg
```

Note: the current `video_render.py` file contains a malformed encoded help string around `--drift_hp_sec`. Fix that line before running the SVD renderer. The AnimateDiff renderer and `planner.py` are separate code paths.

## Evaluation

Plan-level audio-motion evaluation:

```powershell
python eval_scene_audio.py --control control_sheet3.jsonl --mirror_from D:\music\place_365\data_256 --mirror_to D:\music\place_365\audio_5s --mirror_out_from D:\music\place_365\data_256 --mirror_out_to D:\music\place_365\music_video --csv_out eval_plots\metrics_plan.csv --plot_dir eval_plots
```

Rendered-video evaluation:

```powershell
python eval_tot.py --list clips.jsonl --out eval_results.json --plot_topk
```

`eval_tot.py` expects records with:

```json
{"video": "path/to/video.mp4", "audio": "path/to/audio.wav", "category": "airfield"}
```

GPT-based scoring workflow:

```powershell
python gpt_eval_prepare.py manifest --videos_root D:\music\place_365\music_video --audio_root D:\music\place_365\audio_5s --n 100 --out gpt_random100_manifest.csv
python gpt_eval_prepare.py bundles --manifest_csv gpt_random100_manifest.csv --out_root gpt_bundles_random100
python gpt_eval.py --bundle_index_csv gpt_bundles_random100\bundle_index.csv --out_dir gpt_scores
```

`gpt_eval.py` uses `OPENAI_API_KEY` or `--api_key`.

## Metrics

- `MBS_F1`: beat-to-motion synchronization F1. Higher is better.
- `AMC_rho`: Spearman correlation between audio-energy/affect curve and motion energy. Higher is better.
- `FLK`: flicker proxy from high-frequency motion energy. Lower is better.
- `GPT AV Sync`: GPT visual/audio bundle score from mel spectrogram and sampled frames. Higher is better.
- `GPT Flicker Quality`: reported as `100 - flicker_likelihood` in summaries. Higher is better.

## Visualization Scripts

- `visualize_attention_matrix.py`: relation matrix among visual features, music controls, and scene top-k.
- `visualize_full_flow.py`: end-to-end figure from image features to music controls.
- `visualize_pipeline.py`: feature maps and radar-style diagnostic plots.
- `visualize_motion_logic.py`: audio/motion heatmaps and trajectory diagnostics.
- `visualize_real_attention.py`: MusicGen attention/spectral diagnostic experiment.

Most visualization scripts assume local `control_sheet.jsonl` or `control_sheet3.jsonl` paths. Update constants or pass data manually before use.

## Version-Control Notes

This GitHub repository is source-focused. The following are ignored because they are too large or generated:

- Places365 image archives and extracted datasets
- JSONL datasets and control sheets
- model weights such as `.pt`, `.pth.tar`, `.t7`, `.caffemodel`, `.safetensors`
- generated WAV/MP4 files
- evaluation plots and GPT bundles

Use external storage such as Git LFS, Hugging Face, S3, Google Drive, or a lab file server for reproducible datasets and trained weights.

## Current Caveats

- Many scripts contain hard-coded Windows defaults from the original local workspace. Prefer explicit CLI arguments.
- Some legacy comments are mojibake/encoding-damaged, but the executable field names and CLI flags are readable.
- `video_render.py` needs the `--drift_hp_sec` help-string line repaired before it can be used directly.
- Diffusion rendering requires substantial VRAM and can take a long time per clip.
- `places365/` includes upstream Places365 demo/training assets and has its own license file. The root project license has not been declared yet.
