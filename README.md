<p align="center">
  <img src="icon.svg" alt="Anime Gesture Aura" width="110" />
</p>

<h1 align="center">Anime Gesture Aura</h1>

Real-time webcam anime aura, energy sphere, and transformation VFX driven by **MediaPipe HandLandmarker** and **OpenCV**.  
Hold up different 1-hand or 2-hand gestures in front of your webcam to automatically trigger **Jujutsu Kaisen**, **Dragon Ball**, **Naruto**, **Bleach**, **Attack on Titan**, **Demon Slayer**, and **Pokémon** powers anchored to your palm.

---

## Download Application for PC (Windows & Linux)

You do **not** need to install Python to run the app on your PC—prebuilt executables are generated automatically via GitHub Actions:

1. Go to the **Actions** tab at the top of this GitHub repository.
2. Click the latest **`Build Anime Gesture Aura App`** workflow run.
3. Scroll down to the **Artifacts** section and download the build for your OS:
   - **Windows:** Download **`AnimeGestureAura-Windows-EXE`**, extract the `.zip`, and double-click `AnimeGestureAura.exe`.
   - **Linux:** Download **`AnimeGestureAura-Linux`**, extract the `.zip`, make it executable (`chmod +x AnimeGestureAura`), and run `./AnimeGestureAura`.

> **Note:** GitHub requires you to be signed in to download workflow artifacts. Make sure your PC has a connected webcam.

---

## Project Structure

```text
anime_aura/
├── main.py                 # Main application, gesture classifier, particle system, and 21 power renderers
├── hand_landmarker.task    # MediaPipe HandLandmarker float16 model (7.5 MB)
├── README.md               # Project documentation
├── pyrightconfig.json      # Pyright/Pylance virtual environment configuration
├── .vscode/
│   └── settings.json       # VS Code / editor default Python interpreter (./venv/bin/python)
└── venv/                   # Python 3.12 virtual environment
```

---

## Requirements & Setup

### Dependencies
- **Python 3.12**
- **`opencv-python`** (`cv2`) — webcam capture, drawing primitives, Gaussian glow, compositing, and window/keyboard UI
- **`mediapipe`** (`mediapipe.tasks.python.vision.HandLandmarker`) — 21-point 3D/2D hand landmark tracking
- **`numpy`** — frame buffers, gamma LUT, and polygon vertex arrays

### Model File
`main.py` expects `hand_landmarker.task` in the same directory as `main.py`. If it is missing, download it with:

```bash
wget -O hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

### Run the Application
```bash
./venv/bin/python main.py
```

---

## How It Works

### 1. Low-Light & Close-Range Detection Pipeline
- Captures mirrored webcam frames (`cv2.flip(frame, 1)`) at up to `1280x720`.
- **Detection Downscaling:** Resizes the detection copy to `480px` wide (when `w > 480`) so close-up palms fit MediaPipe's palm-detector anchor boxes and inference runs faster, while rendering VFX at full camera resolution.
- **Auto Gamma Boost:** When `det_frame.mean() < 150` (e.g., dim rooms or backlit windows), applies a precomputed `gamma = 0.55` lookup table (`cv2.LUT`) to the detection image only, leaving the displayed webcam feed natural.
- **Tracking Settings:** Uses `RunningMode.VIDEO` with `num_hands=2` and `0.2` confidence thresholds (`min_hand_detection_confidence`, `min_hand_presence_confidence`, `min_tracking_confidence`) for responsive tracking.

### 2. Scale- & Rotation-Invariant Gesture Recognition
Instead of brittle screen-space `x`/`y` thresholds, `get_finger_states(landmarks)` uses Euclidean distances (`_dist`) relative to the wrist and palm joints:
- **Thumb:** Compares `dist(tip=4, pinky_mcp=17) > dist(ip=3, pinky_mcp=17) * 1.15`, `dist(4, index_mcp=5) > palm_width * 0.60`, and `dist(4, middle_mcp=9) > palm_width * 0.50` so a closed fist does not falsely trigger `Thumbs Up`.
- **Index, Middle, Ring, Pinky:** Checks `dist(wrist, tip) > dist(wrist, pip) * 1.06` and `dist(wrist, pip) > dist(wrist, mcp)`, working regardless of hand distance or tilt angle.
- **Palm Anchor:** Centers each aura on the 5-point palm centroid (`landmarks[0, 5, 9, 13, 17]`).

### 3. VFX & Particle Compositing
- **Custom Drawers (`EFFECT_DRAWERS`):** Dedicated procedural renderers (`draw_rasengan`, `draw_chidori`, `draw_kamehameha`, `draw_hollow_purple`, `draw_bankai_slash`, `draw_black_flash`, `draw_reversal_red`, `draw_unlimited_void`, `draw_malevolent_shrine`, `draw_spirit_bomb`, `draw_ultra_instinct`, `draw_ssj_blue`, `draw_final_flash`, `draw_kurama_tails`, `draw_titan_lightning`, `draw_thunderbolt`, `draw_sun_dragon`, and `draw_energy_ring`).
- **Particle System (`Particle`):** Spawns particles inside the aura radius and from active fingertips (`4, 8, 12, 16, 20`) with either inward **swirl** physics (for orbs/vortexes) or outward rising sparks.
- **Glow Compositing:** Blurs `aura_layer` with a `31x31` Gaussian kernel and blends `frame`, `glow`, `aura_layer`, and `particle_layer` via `cv2.addWeighted`.

---

## Controls

### Modes
- **`[AUTO]` Gesture Mode (Default):** `classify_gesture_power()` automatically picks the power, radius, and intensity from your 1-hand or 2-hand gesture.
- **`[MANUAL]` Lock Mode:** Pressing any power key locks that power so you can test any of the 21 effects while controlling its size with your fingers:
  - **0–1 fingers (Fist):** Condensed Core (`radius = 48`, `intensity = 0.8`)
  - **2–3 fingers:** Channeling (`radius = 70`, `intensity = 1.15`)
  - **4–5 fingers (Open Palm):** Full Surge (`radius = 95`, `intensity = 1.6`)
- Press **`A`** or **`Space`** at any time to return to **`[AUTO]`** mode. Press **`Q`** to quit.

---

### Auto Gesture Controls (`[AUTO]` Mode)

#### 1-Hand Gestures
| Hand Gesture | Finger Pattern | Power |
| :--- | :--- | :--- |
| **Closed Fist** | 0 fingers | **JJK: Black Flash** |
| **1 Finger** | Index pointing | **JJK: Reversal Red** |
| **Peace Sign** | Index + Middle | **JJK: Unlimited Void** |
| **3 Fingers** | Index + Middle + Ring | **JJK: Malevolent Shrine** |
| **Rock / Horns** | Index + Pinky | **Chidori** |
| **Thumbs Up** | Thumb only | **Super Saiyan Gold** |
| **Shaka Sign** | Thumb + Pinky | **DB: Ultra Instinct** |
| **4 Fingers** | Index + Middle + Ring + Pinky (no thumb) | **DB: Final Flash** |
| **Open Palm** | 5 fingers (or 4+ with thumb) | **Kamehameha** |

#### 2-Hand Gestures
| Both Hands Gesture | Power |
| :--- | :--- |
| **Both Closed Fists** (0 fingers) | **Kurama: Nine-Tails** |
| **Both Pointing** (1 finger) | **Pikachu: Thunderbolt** |
| **Both Peace Signs** (2 fingers) | **Titan: Transformation** |
| **Both 3 Fingers** | **Hinokami: Sun Dragon** |
| **Both Open Palms** (4+ fingers) | **DBZ: Spirit Bomb** |

---

### Complete Power & Keyboard Reference (`[MANUAL]` Mode)

| Key | Power Name | Category | Visual Effect |
| :---: | :--- | :--- | :--- |
| `1` | **Infinity Blue** | Jujutsu Kaisen | Blue/white oscillating energy rings |
| `2` | **Super Saiyan Gold** | Dragon Ball | Golden ki energy rings |
| `3` | **Flame Aura** | Anime Classic | Fiery orange-red energy rings |
| `4` | **Cursed Violet** | Jujutsu Kaisen | Violet cursed energy rings |
| `5` | **Rasengan** | Naruto | Spinning 5-arm chakra orb + counter-rotating ring |
| `6` | **Chidori** | Naruto | Electric core + jagged lightning bolts |
| `7` | **Kamehameha** | Dragon Ball | Pulsing plasma sphere + converging energy beams |
| `8` | **Hollow Purple** | Jujutsu Kaisen | Orbiting Red & Blue singularities + violet core |
| `9` | **Bankai Getsuga** | Bleach | Dark crimson reiatsu + rotating crescent slashes |
| `0` | **JJK: Black Flash** | Jujutsu Kaisen | Pitch-black core + crimson-black spatial lightning |
| `R` | **JJK: Reversal Red** | Jujutsu Kaisen | Crimson repulsive orb + expanding shockwaves |
| `D` | **JJK: Unlimited Void** | Jujutsu Kaisen | Cosmic cyan/indigo domain rings & horizon seals |
| `M` | **JJK: Malevolent Shrine** | Jujutsu Kaisen | Crimson aura + rapid Cleave & Dismantle slashes |
| `G` | **DBZ: Spirit Bomb** | Dragon Ball | Giant sky-blue sphere + inward-spiraling ki orbs |
| `U` | **DB: Ultra Instinct** | Dragon Ball | Counter-rotating silver-white & icy-blue ki rings |
| `S` | **DB: Super Saiyan Blue** | Dragon Ball | Blazing cyan ki aura + crackling blue lightning |
| `F` | **DB: Final Flash** | Dragon Ball | Golden charging sphere + twin converging ki flares |
| `K` | **Kurama: Nine-Tails** | Naruto | Orange-red chakra ring + 9 swaying fox tails |
| `T` | **Titan: Transformation** | Attack on Titan | Golden bio-electric lightning + shockwave ring |
| `P` | **Pikachu: Thunderbolt** | Pokémon | Bright yellow electric orb + crackling bolts |
| `C` | **Hinokami: Sun Dragon** | Demon Slayer | Swirling crimson-orange flame dragon vortex |

---

## Troubleshooting

- **"No Hand Detected" in dim or backlit rooms:** Face a light source or avoid having a bright window directly behind your hand. The app automatically boosts dark frames (`mean < 150`), and lowering `min_hand_detection_confidence` further is supported in `main.py`.
- **Keyboard shortcuts not responding:** Click inside the `Anime Gesture Aura` OpenCV window so it has focus before pressing keys.
- **Editor shows `Cannot find module 'cv2' / 'mediapipe'`:** Select `./venv/bin/python` as your interpreter in your IDE (configured in `.vscode/settings.json` and `pyrightconfig.json`).
- **Missing `hand_landmarker.task`:** Run the `wget` command in the **Setup & Run** section above.
