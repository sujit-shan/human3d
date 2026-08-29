"""
3D Body Measurement Web Application - FastAPI Backend Server
Integrates SAM 3D Body, MoGe, MHR, YOLOv8, and PyKalman for Photo & Video Measurements
"""

import os
import sys
import uuid
import shutil
import time
import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse

# === CPU Performance Optimizations ===
torch.set_float32_matmul_precision('medium')  # Faster matmul on CPU
if hasattr(torch, 'set_num_threads'):
    torch.set_num_threads(max(os.cpu_count() or 4, 4))

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam-3d-body"))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from tools.vis_utils import visualize_sample_together
from measure_body import extract_body_measurements, detect_human_bbox_yolo, process_video_measurements
from sapiens import load_sapiens_estimator, extract_sapiens_body_measurements, process_sapiens_video_measurements

app = FastAPI(title="Human3D Body Measurement API (SAM 3D Body & Meta Sapiens)", version="1.0.0")

# Enable CORS for web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
OUTPUT_DIR = os.path.join(STATIC_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

import threading

# Global Estimator Instance
estimator = None
estimator_loading = False
device = "cuda" if torch.cuda.is_available() else "cpu"
model_type = "sapiens"  # Meta Sapiens by default

def _load_model_in_background():
    global estimator, estimator_loading, model_type
    if estimator is not None or estimator_loading:
        return
    estimator_loading = True
    print(f"Loading Human3D Estimator on device: {device} (model_type: {model_type})...")
    
    try:
        if model_type == "sapiens":
            estimator = load_sapiens_estimator(device=device)
            print("Meta Sapiens Foundation Estimator Ready!")
        else:
            ckpt_path = os.path.join(BASE_DIR, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "model.ckpt")
            mhr_path = os.path.join(BASE_DIR, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "assets", "mhr_model.pt")
            if not os.path.exists(ckpt_path):
                ckpt_path = "./sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt"
                mhr_path = "./sam-3d-body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
            model, model_cfg = load_sam_3d_body(checkpoint_path=ckpt_path, mhr_path=mhr_path, device=device, model_type=model_type)
            model_cfg.defrost()
            model_cfg.MODEL.IMAGE_SIZE = [256, 256]
            model_cfg.freeze()
            estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg)
            print("SAM 3D Body Estimator Ready!")
    except Exception as e:
        print(f"Error loading {model_type} Estimator:", e)
    finally:
        estimator_loading = False

@app.on_event("startup")
def startup_event():
    # Load model asynchronously so port 8000 opens instantly in <1 second
    threading.Thread(target=_load_model_in_background, daemon=True).start()

def get_estimator():
    global estimator
    if estimator is None:
        _load_model_in_background()
        while estimator is None and estimator_loading:
            time.sleep(0.5)
    return estimator

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "device": device,
        "model_loaded": estimator is not None,
        "model_loading": estimator_loading,
        "engine": "Unified Meta Sapiens (Pose 308 + Depth) + SAM 3D Body (MHR)"
    }

@app.post("/api/switch-model")
def switch_model(model_type_param: str = Form(...)):
    global estimator, model_type
    requested_type = model_type_param.lower().strip()
    
    try:
        if requested_type == "sapiens":
            estimator = load_sapiens_estimator(device=device)
            model_type = "sapiens"
        else:
            ckpt_path = os.path.join(BASE_DIR, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "model.ckpt")
            mhr_path = os.path.join(BASE_DIR, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "assets", "mhr_model.pt")
            if not os.path.exists(ckpt_path):
                ckpt_path = "./sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt"
                mhr_path = "./sam-3d-body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
            model, model_cfg = load_sam_3d_body(checkpoint_path=ckpt_path, mhr_path=mhr_path, device=device, model_type=requested_type)
            model_cfg.defrost()
            model_cfg.MODEL.IMAGE_SIZE = [256, 256]
            model_cfg.freeze()
            estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg)
            model_type = requested_type
    except Exception as e:
        print(f"Error loading model_type '{requested_type}': {e}. Falling back to 'sapiens'...")
        estimator = load_sapiens_estimator(device=device)
        model_type = "sapiens"
    
    return {"status": "success", "model_type": model_type}

@app.post("/api/measure/photo")
async def measure_photo(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
        raise HTTPException(status_code=400, detail="Invalid image format. Please upload JPG, PNG, or WebP.")

    active_estimator = get_estimator()
    if active_estimator is None:
        raise HTTPException(status_code=503, detail="3D Body Estimator model is still initializing. Please try again in a few seconds.")

    # Save uploaded file
    file_id = str(uuid.uuid4())[:8]
    temp_input_path = os.path.join(OUTPUT_DIR, f"input_{file_id}_{file.filename}")
    with open(temp_input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Read image
    img_bgr = cv2.imread(temp_input_path)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not read uploaded image file.")

    # 1. Detect human bounding box using YOLOv8
    boxes = detect_human_bbox_yolo(img_bgr)
    if len(boxes) == 0:
        return JSONResponse(status_code=200, content={
            "success": False,
            "message": "No human body detected in the uploaded image. Please upload a clear photo of a person."
        })
    
    # Crop to person bounding box (+15% padding) for 4x faster CPU processing
    box = boxes[0]
    h_orig, w_orig = img_bgr.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1 = max(0, int(box[0] - 0.15 * bw))
    y1 = max(0, int(box[1] - 0.15 * bh))
    x2 = min(w_orig, int(box[2] + 0.15 * bw))
    y2 = min(h_orig, int(box[3] + 0.15 * bh))
    
    crop_bgr = img_bgr[y1:y2, x1:x2]
    if crop_bgr.size == 0:
        crop_bgr = img_bgr

    from measure_body import resize_input_fast
    crop_bgr = resize_input_fast(crop_bgr, max_dim=256)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    
    # 2. Run Inference on human subject crop
    t0 = time.time()
    print(f"Starting inference on cropped human ({crop_bgr.shape[1]}x{crop_bgr.shape[0]}) using {model_type}...")
    with torch.inference_mode():
        if model_type == "sapiens":
            outputs = active_estimator.process_one_image(crop_bgr)
        else:
            outputs = active_estimator.process_one_image(crop_rgb, inference_type="body")
    print(f"Inference completed in {time.time() - t0:.1f}s")
    
    if len(outputs) == 0 or "pred_vertices" not in outputs[0]:
        return JSONResponse(status_code=200, content={
            "success": False,
            "message": "No human body detected in the uploaded image. Please upload a clear full-body photo."
        })

    # 3. Extract Measurements
    verts = outputs[0]["pred_vertices"]
    if model_type == "sapiens":
        measurements = extract_sapiens_body_measurements(verts)
    else:
        measurements = extract_body_measurements(verts)
    measurements = {k: round(float(v), 1) for k, v in measurements.items()}

    # 4. Extract 3D Mesh Data (Vertices & Faces) for Interactive WebGL Three.js Renderer
    mesh_verts = np.round(verts.astype(np.float32), 4).tolist()
    mesh_faces = active_estimator.faces.tolist() if hasattr(active_estimator, "faces") and active_estimator.faces is not None else []

    # 5. Generate 2D Overlay Preview
    preview_filename = f"rend_{file_id}.jpg"
    preview_path = os.path.join(OUTPUT_DIR, preview_filename)
    
    try:
        if model_type != "sapiens" and hasattr(active_estimator, "faces"):
            rend_img = visualize_sample_together(crop_bgr, outputs, active_estimator.faces)
            cv2.imwrite(preview_path, rend_img.astype(np.uint8))
        else:
            cv2.imwrite(preview_path, crop_bgr)
        preview_url = f"/static/outputs/{preview_filename}"
    except Exception as e:
        print("Visualization rendering fallback warning:", e)
        cv2.imwrite(preview_path, crop_bgr)
        preview_url = f"/static/outputs/{preview_filename}"

    return JSONResponse(content={
        "success": True,
        "model_type": model_type,
        "measurements": measurements,
        "mesh_3d": {
            "vertices": mesh_verts,
            "faces": mesh_faces
        },
        "preview_url": preview_url,
        "detected_persons": len(outputs)
    })

@app.post("/api/measure/video")
async def measure_video(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Invalid video format. Please upload MP4, AVI, or MOV.")

    active_estimator = get_estimator()
    if active_estimator is None:
        raise HTTPException(status_code=503, detail="3D Body Estimator model is still initializing. Please try again in a few seconds.")

    file_id = str(uuid.uuid4())[:8]
    temp_video_path = os.path.join(OUTPUT_DIR, f"video_{file_id}_{file.filename}")
    with open(temp_video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    if model_type == "sapiens":
        measurements, last_verts = process_sapiens_video_measurements(temp_video_path, active_estimator, max_frames=30)
    else:
        measurements, last_verts = process_video_measurements(temp_video_path, active_estimator, max_frames=30)
    
    if not measurements:
        return JSONResponse(status_code=200, content={
            "success": False,
            "message": "No human body detected across video frames."
        })

    mesh_verts = np.round(last_verts.astype(np.float32), 4).tolist() if last_verts is not None else []
    mesh_faces = active_estimator.faces.tolist() if hasattr(active_estimator, "faces") and active_estimator.faces is not None else []

    return {
        "success": True,
        "model_type": model_type,
        "measurements": measurements,
        "mesh_3d": {
            "vertices": mesh_verts,
            "faces": mesh_faces
        },
        "frames_analyzed": 30
    }

# Mount static files for Frontend UI
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def read_root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
