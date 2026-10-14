"""
3D Body Measurement Web Application - FastAPI Backend Server
Integrates SAM 3D Body, MoGe, MHR, YOLOv8, and PyKalman for Photo & Video Measurements
"""

import os
import sys
import json
import uuid
import shutil
import time
import cv2
import numpy as np
import torch
from typing import Optional, Any
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse

# === CPU Performance Optimizations ===
torch.set_float32_matmul_precision('medium')  # Faster matmul on CPU
if hasattr(torch, 'set_num_threads'):
    torch.set_num_threads(max(os.cpu_count() or 4, 4))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam-3d-body"))

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from tools.vis_utils import visualize_sample_together
from measure_body import extract_body_measurements, detect_human_bbox_yolo, process_video_measurements, detect_reference_object
from anthropometric_engine import AnthropometricEngine
from moge_camera_framework import get_moge_framework, preload_moge_async


app = FastAPI(title="Human3D Body Measurement API (Meta SAM 3D Body)", version="1.0.0")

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
model_type = "mhr"  # SAM 3D Body (MHR) by default

def _load_model_in_background():
    global estimator, estimator_loading, model_type
    if estimator is not None or estimator_loading:
        return
    estimator_loading = True
    print(f"Loading Human3D Estimator on device: {device} (model_type: {model_type})...")
    
    try:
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
    # Load SAM-3D-Body model asynchronously so port 8000 opens instantly
    threading.Thread(target=_load_model_in_background, daemon=True).start()
    # Pre-load MoGe-2 camera geometry model in parallel (angle-invariant intrinsics)
    preload_moge_async()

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
        "engine": "Meta SAM 3D Body (DINOv3 + MHR)"
    }

@app.post("/api/switch-model")
def switch_model(model_type_param: str = Form(...)):
    global estimator, model_type
    requested_type = model_type_param.lower().strip()
    if requested_type not in ["mhr", "smplx"]:
        requested_type = "mhr"
    
    try:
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
        print(f"Error loading model_type '{requested_type}': {e}")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})
    
    return {"status": "success", "model_type": model_type}
@app.get("/api/dataset/subjects")
def get_dataset_subjects(request: Request, format: Optional[str] = None):
    """
    Returns all benchmark subjects from data/sujit_dataset with ground-truth metrics, metadata, and static image paths.
    If accessed via browser (Accept: text/html) or ?format=html, returns the interactive Dataset Explorer UI.
    If accessed via programmatic API (Accept: application/json) or ?format=json, returns the JSON dictionary.
    """
    accept_header = request.headers.get("accept", "")
    wants_json = format == "json" or ("application/json" in accept_header and "text/html" not in accept_header)
    wants_html = format in ("html", "ui") or ("text/html" in accept_header and not wants_json)
    
    if wants_html:
        html_path = os.path.join(STATIC_DIR, "dataset_subjects.html")
        if os.path.exists(html_path):
            return FileResponse(html_path)

    dataset_dir = os.path.join(BASE_DIR, "data", "sujit_dataset", "files")
    if not os.path.exists(dataset_dir):
        dataset_dir = os.path.join(STATIC_DIR, "samples", "sujit_dataset")
    
    subjects = []
    if os.path.exists(dataset_dir):
        sub_dirs = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))], key=lambda x: int(x) if x.isdigit() else 999)
        for s_id in sub_dirs:
            meas_path = os.path.join(dataset_dir, s_id, "measurements.json")
            if os.path.exists(meas_path):
                try:
                    with open(meas_path, "r", encoding="utf-8") as f:
                        raw_data = json.load(f)
                    cleaned = {}
                    for k, v in raw_data.items():
                        if isinstance(v, str) and "_tbr" in v:
                            v = v.replace("_tbr", "").strip()
                        cleaned[k] = v
                    subjects.append({
                        "id": s_id,
                        "gender": cleaned.get("gender", "female"),
                        "age": cleaned.get("age", "--"),
                        "race": cleaned.get("race", "--"),
                        "profession": cleaned.get("profession", "--"),
                        "height_cm": float(cleaned.get("height", 0.0)),
                        "weight_kg": float(cleaned.get("weight", 0.0)),
                        "front_img_url": f"/static/samples/sujit_dataset/{s_id}/front_img.jpg",
                        "side_img_url": f"/static/samples/sujit_dataset/{s_id}/side_img.jpg",
                        "selfie_img_url": f"/static/samples/sujit_dataset/{s_id}/selfie_img.jpg",
                        "measurements_unit": "cm",
                        "weight_unit": "kg",
                        "measurements": cleaned
                    })
                except Exception as e:
                    pass
    return {"subjects": subjects, "count": len(subjects), "unit_standard": "cm (centimeters) / kg (kilograms)"}

@app.get("/dataset")
@app.get("/dataset-subjects")
def get_dataset_page():
    return FileResponse(os.path.join(STATIC_DIR, "dataset_subjects.html"))


@app.get("/api/dataset/subject/{subject_id}")
def get_dataset_subject(subject_id: str):
    dataset_dir = os.path.join(BASE_DIR, "data", "sujit_dataset", "files", subject_id)
    if not os.path.exists(dataset_dir):
        dataset_dir = os.path.join(STATIC_DIR, "samples", "sujit_dataset", subject_id)
    if not os.path.exists(dataset_dir):
        raise HTTPException(status_code=404, detail="Subject not found")
    meas_path = os.path.join(dataset_dir, "measurements.json")
    if not os.path.exists(meas_path):
        raise HTTPException(status_code=404, detail="Measurements not found")
    with open(meas_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    cleaned = {}
    for k, v in raw_data.items():
        if isinstance(v, str) and "_tbr" in v:
            v = v.replace("_tbr", "").strip()
        cleaned[k] = v
    return {
        "id": subject_id,
        "front_img_url": f"/static/samples/sujit_dataset/{subject_id}/front_img.jpg",
        "side_img_url": f"/static/samples/sujit_dataset/{subject_id}/side_img.jpg",
        "selfie_img_url": f"/static/samples/sujit_dataset/{subject_id}/selfie_img.jpg",
        "measurements_unit": "cm",
        "weight_unit": "kg",
        "measurements": cleaned
    }


@app.post("/api/measure/photo")
async def measure_photo(
    file: UploadFile = File(...),
    side_file: Optional[UploadFile] = File(None),
    known_height: Optional[Any] = Form(None),
    weight: Optional[Any] = Form(None),
    gender: Optional[str] = Form(None),
    clothing_type: Optional[str] = Form("casual"),
    detect_ref: Optional[bool] = Form(False)
):
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
        raise HTTPException(status_code=400, detail="Invalid image format. Please upload JPG, PNG, or WebP.")

    active_estimator = get_estimator()
    if active_estimator is None:
        raise HTTPException(status_code=503, detail="3D Body Estimator model is still initializing. Please try again in a few seconds.")

    # Save uploaded front file
    file_id = str(uuid.uuid4())[:8]
    temp_input_path = os.path.join(OUTPUT_DIR, f"input_{file_id}_{file.filename}")
    with open(temp_input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Read front image
    img_bgr = cv2.imread(temp_input_path)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not read uploaded front image file.")

    # Optional: Save and read side-profile image for Dual-View Orthogonal Slicing
    side_img_bgr = None
    if side_file is not None and getattr(side_file, "filename", None) and len(side_file.filename.strip()) > 0:
        if side_file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            temp_side_path = os.path.join(OUTPUT_DIR, f"input_side_{file_id}_{side_file.filename}")
            with open(temp_side_path, "wb") as buffer:
                shutil.copyfileobj(side_file.file, buffer)
            side_img_bgr = cv2.imread(temp_side_path)
            if side_img_bgr is not None:
                print(f"[Dual-View] Received side-profile photo: {side_file.filename} ({side_img_bgr.shape[1]}x{side_img_bgr.shape[0]})")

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
    
    import hashlib
    with open(temp_input_path, "rb") as f:
        img_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    cache_path = os.path.join(BASE_DIR, "scratch", f"sam_cache_{img_hash}.npz")
    
    outputs = None
    if os.path.exists(cache_path):
        try:
            cached_data = np.load(cache_path, allow_pickle=True)
            outputs = [{
                "pred_vertices": cached_data["pred_vertices"],
                "pred_joint_coords": cached_data["pred_joint_coords"] if "pred_joint_coords" in cached_data else None,
                "shape_params": cached_data["shape_params"] if "shape_params" in cached_data else None,
                "mhr_model_params": cached_data["mhr_model_params"] if "mhr_model_params" in cached_data else None,
            }]
            print(f"[Cache] Loaded precomputed 3D body reconstruction ({img_hash}) in 0.02s!")
        except Exception as e:
            print(f"[Cache] Read warning: {e}")
            outputs = None

    if outputs is None:
        # 2. Estimate camera intrinsics using MoGe-2 (angle-invariant, works for selfies/low-angle shots)
        t0 = time.time()
        try:
            moge_fw = get_moge_framework()
            cam_int = moge_fw.get_intrinsics_for_image(crop_bgr)
        except Exception as _moge_err:
            print(f"[MoGe-2] Fallback to fixed intrinsics: {_moge_err}")
            cam_int = AnthropometricEngine.estimate_optical_intrinsics(crop_bgr)

        # 3. Run SAM-3D-Body inference with MoGe-2 corrected intrinsics
        print(f"Starting inference on cropped human ({crop_bgr.shape[1]}x{crop_bgr.shape[0]}) using {model_type}...")
        with torch.inference_mode():
            outputs = active_estimator.process_one_image(crop_rgb, inference_type="body", cam_int=cam_int)
        print(f"Inference completed in {time.time() - t0:.1f}s")

        if len(outputs) > 0 and "pred_vertices" in outputs[0]:
            try:
                np.savez_compressed(
                    cache_path,
                    pred_vertices=outputs[0]["pred_vertices"],
                    pred_joint_coords=outputs[0].get("pred_joint_coords"),
                    shape_params=outputs[0].get("shape_params"),
                    mhr_model_params=outputs[0].get("mhr_model_params")
                )
                print(f"[Cache] Saved SAM 3D Body outputs for image {img_hash}")
            except Exception as e:
                print(f"[Cache] Save warning: {e}")
    
    if len(outputs) == 0 or "pred_vertices" not in outputs[0]:
        return JSONResponse(status_code=200, content={
            "success": False,
            "message": "No human body detected in the uploaded image. Please upload a clear full-body photo."
        })

    # 3. Extract Measurements with Automated Cross-Validation Engine & Canonical A-Pose Kinematics
    verts = outputs[0]["pred_vertices"]
    shape_params = outputs[0].get("shape_params") if len(outputs) > 0 and isinstance(outputs[0], dict) else None
    mhr_model_params = outputs[0].get("mhr_model_params") if len(outputs) > 0 and isinstance(outputs[0], dict) else None
    mhr_model = getattr(active_estimator, "mhr", None)

    ref_info = None
    if detect_ref:
        ref_info = detect_reference_object(img_bgr)
        if ref_info.get("detected"):
            print(f"[Ref-Object] Detected {ref_info['type']} with confidence {ref_info['confidence']*100:.1f}%")

    # Parse numeric inputs safely — handles strings like "175", "175.0", "175cm", "5'9"
    def _parse_height(raw):
        if raw in (None, "", "null", "undefined", "0", 0):
            return None
        s = str(raw).strip().lower().replace(",", ".")
        # Remove common suffixes
        for suffix in ["cm", "m", "meters", "metre", "meter"]:
            s = s.replace(suffix, "").strip()
        # Handle feet'inches format: 5'9 or 5ft9 or 5'9"
        import re
        ft_in = re.match(r"(\d+)[\s'ft]+(\d+)", s)
        if ft_in:
            h_cm = int(ft_in.group(1)) * 30.48 + int(ft_in.group(2)) * 2.54
            return h_cm if h_cm > 50.0 else None
        try:
            h = float(s)
            # If value > 2.5 assume centimeters (e.g. 175), else assume meters (e.g. 1.75)
            if h > 2.5:
                return h if h > 50.0 else None
            else:
                return (h * 100.0) if (h * 100.0) > 50.0 else None
        except (ValueError, TypeError):
            return None

    def _parse_weight(raw):
        if raw in (None, "", "null", "undefined", "0", 0):
            return None
        s = str(raw).strip().lower().replace(",", ".")
        for suffix in ["kg", "lbs", "lb", "pounds", "kgs"]:
            s = s.replace(suffix, "").strip()
        try:
            w = float(s)
            # If weight looks like lbs (>120 and not a round kg), convert
            if w > 120.0 and w < 400.0 and "." not in str(raw) and str(raw).endswith(("lbs", "lb")):
                w = w * 0.453592
            return w if w > 10.0 else None
        except (ValueError, TypeError):
            return None

    known_height_float = _parse_height(known_height)
    weight_float = _parse_weight(weight)

    measurements, validation_report = extract_body_measurements(
        verts,
        known_height_cm=known_height_float,
        ref_object_info=ref_info,
        img_bgr=img_bgr,
        side_img=side_img_bgr,
        clothing_type=clothing_type or "casual",
        return_report=True,
        shape_params=shape_params,
        mhr_model_params=mhr_model_params,
        mhr_model=mhr_model,
        weight_kg=weight_float,
        gender=gender if gender not in (None, "", "auto") else None,
        skeleton=outputs[0].get("pred_joint_coords") if (len(outputs) > 0 and outputs[0].get("pred_joint_coords") is not None) else outputs[0].get("pred_keypoints_3d")
    )
    measurements = {k: round(float(v), 1) for k, v in measurements.items()}

    # 4. Extract 3D Mesh Data (Vertices & Faces) for Interactive WebGL Three.js Renderer
    mesh_verts = np.round(verts.astype(np.float32), 4).tolist()
    mesh_faces = active_estimator.faces.tolist() if hasattr(active_estimator, "faces") and active_estimator.faces is not None else []

    # 5. Generate 2D Overlay Preview
    preview_filename = f"rend_{file_id}.jpg"
    preview_path = os.path.join(OUTPUT_DIR, preview_filename)
    
    try:
        if hasattr(active_estimator, "faces") and active_estimator.faces is not None:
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
        "validation": validation_report,
        "body_composition": validation_report.get("body_composition", {}),
        "dual_view": {
            "applied": validation_report.get("dual_view_applied", False),
            "optical_depths": validation_report.get("dual_view_optical_depths")
        },
        "mesh_3d": {
            "vertices": mesh_verts,
            "faces": mesh_faces
        },
        "isoline_rings": validation_report.get("isoline_rings", []),
        "preview_url": preview_url,
        "detected_persons": len(outputs)
    })

@app.post("/api/measure/video")
async def measure_video(
    file: UploadFile = File(...),
    known_height: Optional[Any] = Form(None),
    weight: Optional[Any] = Form(None),
    clothing_type: Optional[str] = Form("casual")
):
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Invalid video format. Please upload MP4, AVI, or MOV.")

    active_estimator = get_estimator()
    if active_estimator is None:
        raise HTTPException(status_code=503, detail="3D Body Estimator model is still initializing. Please try again in a few seconds.")

    file_id = str(uuid.uuid4())[:8]
    temp_video_path = os.path.join(OUTPUT_DIR, f"video_{file_id}_{file.filename}")
    with open(temp_video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    known_height_float = None
    if known_height not in (None, "", "null", "undefined"):
        try:
            kh = float(known_height)
            if kh > 50.0:
                known_height_float = kh
        except (ValueError, TypeError):
            known_height_float = None

    weight_float = None
    if weight not in (None, "", "null", "undefined"):
        try:
            w_val = float(weight)
            if w_val > 10.0:
                weight_float = w_val
        except (ValueError, TypeError):
            weight_float = None

    measurements, last_verts, val_report = process_video_measurements(
        temp_video_path,
        active_estimator,
        max_frames=30,
        known_height_cm=known_height_float,
        weight_kg=weight_float,
        clothing_type=clothing_type
    )
    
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
        "validation": val_report,
        "body_composition": val_report.get("body_composition", {}),
        "mesh_3d": {
            "vertices": mesh_verts,
            "faces": mesh_faces
        },
        "frames_analyzed": 30
    }

# Static and Reference Routes
@app.get("/static/samples/sujit_dataset")
@app.get("/static/samples/sujit_dataset/")
def read_dataset_samples_index():
    html_path = os.path.join(STATIC_DIR, "dataset_subjects.html")
    if os.path.exists(html_path):
        return FileResponse(html_path)
    return FileResponse(os.path.join(STATIC_DIR, "reference.html"))

@app.get("/reference")
@app.get("/reference/")
@app.get("/reference.html")
@app.get("/reference-measurements")
@app.get("/reference_measurements")
@app.get("/reference-measurements/")
@app.get("/reference_measurements/")
@app.get("/reference-measurement")
@app.get("/reference_measurement")
@app.get("/REFERENCE_MEASUREMENTS.md")
@app.get("/reference.md")
def read_reference():
    return FileResponse(os.path.join(STATIC_DIR, "reference.html"))

@app.get("/dataset")
@app.get("/dataset/")
@app.get("/dataset-explorer")
def read_dataset_explorer():
    return FileResponse(os.path.join(STATIC_DIR, "dataset_subjects.html"))

# Mount static files for Frontend UI
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def read_root():
    return FileResponse(
        os.path.join(STATIC_DIR, "index.html"),
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
