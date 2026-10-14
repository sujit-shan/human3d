# 🧬 Human3D: Precision 3D Human Body Measurement & Interactive Viewer Engine

A state-of-the-art 3D human body mesh reconstruction and anthropometric measurement system powered by **Meta SAM 3D Body (DINOv3)**, **MHR (Momentum Human Rig)**, **SMPL-X**, **Microsoft MoGe**, **YOLOv8**, and **Three.js**.

---

## ✨ Features

- **Dense 3D Human Mesh Recovery**: Reconstructs dense 3D vertices and full-body topology from unconstrained 2D photos or video sequences using SAM 3D Body & MHR.
- **Full Anthropometric Sizing (10 Measurements in cm)**:
  - Total Height (cm)
  - Chest Circumference (cm)
  - Waist Circumference (cm)
  - Hip Circumference (cm)
  - Shoulder Width (cm)
  - Inseam Length (cm)
  - Arm Length (cm)
  - Ankle Circumference (cm)
  - Foot Length (cm)
  - Foot Width (cm)
- **Interactive 3D WebGL Mesh Viewer**:
  - 🔄 **360° Mouse/Touch Rotation**
  - 🔍 **Zoom In & Zoom Out** (Scroll, Pinch, or Toolbar Buttons)
  - 🌐 **Wireframe Mode & Reset View**
- **Fast Person Detection**: Uses YOLOv8 to automatically localize and crop human subjects.
- **Temporal Video Filtering**: Applies PyKalman state-space smoothing and median filtering across video frames.

---

## 🛠️ Installation & Setup

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the Web Application Server**:
   ```bash
   python server.py
   ```
   Open `http://localhost:8000` in your web browser.

---

## 🚀 CLI Usage

### Run SAM 3D Body Measurements on a Photo:
```powershell
python measure_body.py --input path/to/photo.jpg --model mhr --device cpu
```

### Run Measurements on a Video:
```powershell
python measure_body.py --input path/to/video.mp4 --model mhr --device cpu
```

---

## 📄 License
This project is licensed under the Apache 2.0 / MIT License.

