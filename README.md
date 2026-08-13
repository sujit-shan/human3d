# 🧬 Human3D: Precision 3D Human Body Measurement & Interactive Viewer Engine

# human3d

A state-of-the-art 3D human body mesh reconstruction and anthropometric measurement system powered by **Meta SAM 3D Body (DINOv3)**, **MHR (Momentum Human Rig)**, **SMPL-X**, and **Three.js**.

---

## ✨ Features

- **Dense 3D Human Mesh Recovery**: Reconstructs 10,475 exact 3D vertices from unconstrained 2D photos or video frames.
- **Full Anthropometric Sizing (10 Measurements)**:
  - Total Height (cm)
  - Chest Circumference (cm)
  - Waist Circumference (cm)
  - Hip Circumference (cm)
  - Shoulder Width (cm)
  - Inseam Length (cm)
  - Arm Length (cm)
  - **Ankle Circumference (cm)**
  - **Foot Length (cm)**
  - **Foot Width (cm)**
- **Interactive 3D WebGL Mesh Viewer**:
  - 🔄 **360° Mouse/Touch Rotation**
  - 🔍 **Zoom In & Zoom Out** (Scroll, Pinch, or Toolbar Buttons)
  - 🌐 **Wireframe Mode & Reset View**
- **Temporal Video Filtering**: Applies PyKalman video frame smoothing across sequence inputs.

---

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/sujit-shan/human3d.git
   cd human3d
   ```

2. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the Web Application Server**:
   ```bash
   python server.py
   ```
   Open `http://localhost:8000` in your web browser.

---

## 🚀 CLI Usage

### Run 3D Measurements on a Photo:
```powershell
python measure_body.py --input path/to/photo.jpg --device cpu
```

### Run 3D Measurements on a Video:
```powershell
python measure_body.py --input path/to/video.mp4 --device cpu
```

---

## 📄 License
This project is licensed under the Apache 2.0 / MIT License.
