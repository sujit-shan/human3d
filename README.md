# 🧬 Human3D: Precision 3D Human Body Measurement & Interactive Viewer Engine

A state-of-the-art 3D human body mesh reconstruction and anthropometric measurement system powered by **Meta Sapiens Foundation Suite (Pose 308, Depth, Normals, 28-Part Seg)**, **Meta SAM 3D Body (DINOv3)**, **MHR (Momentum Human Rig)**, **SMPL-X**, and **Three.js**.

---

## ✨ Features

- **Meta Sapiens Foundation AI**:
  - **Sapiens-Pose**: Whole-body 308 keypoints (Goliath format) covering joints, face, hands, and feet.
  - **Sapiens-Depth & Normal**: High-resolution $1024 \times 1024$ human depth maps and 3D surface orientations.
  - **Sapiens-Seg**: 28-class human body part semantic segmentation for precise anatomical region isolation.
- **Dense 3D Human Mesh Recovery**: Reconstructs 10,475 exact 3D vertices from unconstrained 2D photos or video sequences.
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
- **Temporal Video Filtering**: Applies PyKalman state-space smoothing and median filtering across video frames.

---

## 🛠️ Installation & Setup

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Official Meta Sapiens Checkpoints**:
   ```bash
   python download_sapiens_curl.py
   ```

3. **Start the Web Application Server**:
   ```bash
   python server.py
   ```
   Open `http://localhost:8000` in your web browser.

---

## 🚀 CLI Usage

### Run Meta Sapiens Measurements on a Photo:
```powershell
python measure_body.py --input path/to/photo.jpg --model sapiens --device cpu
```

### Run SAM 3D Body Measurements on a Photo:
```powershell
python measure_body.py --input path/to/photo.jpg --model mhr --device cpu
```

### Run Measurements on a Video:
```powershell
python measure_body.py --input path/to/video.mp4 --model sapiens --device cpu
```

---

## 📄 License
This project is licensed under the Apache 2.0 / MIT License.

