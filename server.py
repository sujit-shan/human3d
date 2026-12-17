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
from contextlib import asynccontextmanager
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
from measure_body import extract_body_measurements, detect_human_bbox_yolo, process_video_measurements, detect_reference_object, resize_input_fast
from anthropometric_engine import AnthropometricEngine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load SAM-3D-Body model asynchronously so port 8000 opens instantly
    threading.Thread(target=_load_model_in_background, daemon=True).start()
    # Pre-load YOLOv8n-seg and Sapiens 0.3B (side pose) in background
    threading.Thread(target=AnthropometricEngine.get_instance().preload_models, daemon=True).start()
    yield


app = FastAPI(title="Human3D Body Measurement API (Meta SAM 3D Body)", version="1.0.0", lifespan=lifespan)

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
    weight_kg: Optional[Any] = Form(None),
    gender: Optional[str] = Form(None),
    clothing_type: Optional[str] = Form("casual"),
    detect_ref: Optional[bool] = Form(False)
):
    fname = file.filename or ""
    if not fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
        raise HTTPException(status_code=400, detail="Invalid image format. Please upload JPG, PNG, or WebP.")

    active_estimator = get_estimator()
    if active_estimator is None:
        raise HTTPException(status_code=503, detail="3D Body Estimator model is still initializing. Please try again in a few seconds.")

    # Save uploaded front file
    file_id = str(uuid.uuid4())[:8]
    temp_input_path = os.path.join(OUTPUT_DIR, f"input_{file_id}_{fname}")
    with open(temp_input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Read front image
    img_bgr = cv2.imread(temp_input_path)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not read uploaded front image file.")

    # Optional: Save and read side-profile image for Dual-View Orthogonal Slicing
    side_img_bgr = None
    side_hash = None
    if side_file is not None and getattr(side_file, "filename", None) and len(side_file.filename.strip()) > 0:
        if side_file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            temp_side_path = os.path.join(OUTPUT_DIR, f"input_side_{file_id}_{side_file.filename}")
            with open(temp_side_path, "wb") as buffer:
                shutil.copyfileobj(side_file.file, buffer)
            side_img_bgr = cv2.imread(temp_side_path)
            if side_img_bgr is not None:
                import hashlib as _hs
                with open(temp_side_path, "rb") as _sf:
                    side_hash = _hs.sha256(_sf.read()).hexdigest()[:16]
                print(f"[Dual-View] Received side-profile photo: {side_file.filename} ({side_img_bgr.shape[1]}x{side_img_bgr.shape[0]}, hash={side_hash})")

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
        x1, y1 = 0, 0
    crop_raw_h, crop_raw_w = crop_bgr.shape[:2]

    from measure_body import resize_input_fast
    crop_bgr = resize_input_fast(crop_bgr, max_dim=384)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    s_crop_x = crop_bgr.shape[1] / float(max(1, crop_raw_w))
    s_crop_y = crop_bgr.shape[0] / float(max(1, crop_raw_h))
    
    import hashlib
    with open(temp_input_path, "rb") as f:
        img_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    cache_path = os.path.join(BASE_DIR, "scratch", f"sam_cache_{img_hash}_v2.npz")
    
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
        # Launch Sapiens Side only (when side_img provided) concurrently with SAM 3D Body inference
        from concurrent.futures import ThreadPoolExecutor as _TPE
        _ae = AnthropometricEngine.get_instance()
        with _TPE(max_workers=1) as _pre_pool:
            _fut_ss = _pre_pool.submit(_ae.extract_sapiens_landmarks, side_img_bgr, side_hash) if (side_img_bgr is not None and side_hash) else None
            # 2. Estimate camera intrinsics from EXIF focal metadata or 68.5deg wide-angle fallback
            t0 = time.time()
            with open(temp_input_path, "rb") as _mf:
                _img_bytes = _mf.read()
            cam_int = AnthropometricEngine.estimate_optical_intrinsics(img_bgr, img_bytes=_img_bytes).clone()
            cam_int[0, 0, 0] *= s_crop_x
            cam_int[0, 1, 1] *= s_crop_y
            cam_int[0, 0, 2] = (cam_int[0, 0, 2] - x1) * s_crop_x
            cam_int[0, 1, 2] = (cam_int[0, 1, 2] - y1) * s_crop_y

            # 3. Run SAM-3D-Body inference
            print(f"Starting inference on cropped human ({crop_bgr.shape[1]}x{crop_bgr.shape[0]}) using {model_type}...")
            with torch.inference_mode():
                outputs = active_estimator.process_one_image(crop_rgb, inference_type="body", cam_int=cam_int)
            print(f"Inference completed in {time.time() - t0:.1f}s")
            if _fut_ss is not None:
                try: _fut_ss.result(timeout=60)
                except Exception: pass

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
            ref_conf = float(ref_info.get("confidence") or 0.0)
            print(f"[Ref-Object] Detected {ref_info['type']} with confidence {ref_conf*100:.1f}%")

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
    weight_float = _parse_weight(weight) or _parse_weight(weight_kg)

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
        skeleton=outputs[0].get("pred_joint_coords") if (len(outputs) > 0 and outputs[0].get("pred_joint_coords") is not None) else outputs[0].get("pred_keypoints_3d"),
        img_hash=img_hash,
        side_hash=side_hash
    )
    measurements = {k: round(float(v), 1) for k, v in measurements.items()}

    # 4. Extract 3D Mesh Data (Vertices & Faces) for Interactive WebGL Three.js Renderer
    mesh_verts = np.round(np.asarray(verts, dtype=np.float32), 4).tolist()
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
        "landmark_markers": validation_report.get("landmark_markers", []),
        "preview_url": preview_url,
        "detected_persons": len(outputs)
    })


def _extract_json_dict(raw_text: str):
    import re as _re
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = _re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", txt)
        txt = _re.sub(r"\s*```$", "", txt)
    m = _re.search(r"\{[\s\S]*\}", txt)
    cand = m.group(0) if m else txt
    # Strip trailing commas and single-line // comments
    cleaned = _re.sub(r"//[^\n]*", "", cand)
    cleaned = _re.sub(r",\s*([}\]])", r"\1", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:
        # Fallback: extract "key": numeric pairs even if commas/units are malformed
        pairs = _re.findall(r'"([a-zA-Z0-9_]+)"\s*:\s*(-?\d+(?:\.\d+)?)', cleaned)
        if pairs:
            return {k: float(v) for k, v in pairs}
        raise


@app.post("/api/measure/gemini")
async def measure_photo_gemini(
    file: UploadFile = File(...),
    side_file: Optional[UploadFile] = File(None),
    known_height: Optional[Any] = Form(None),
    weight: Optional[Any] = Form(None),
    weight_kg: Optional[Any] = Form(None),
    gender: Optional[str] = Form(None),
    clothing_type: Optional[str] = Form("casual"),
    api_key: Optional[str] = Form(None),
    provider: Optional[str] = Form("gemini"),
    model: Optional[str] = Form(None),
    base_url: Optional[str] = Form(None),
):
    """
    Runs body measurement estimation directly via Gemini Vision API or OrcaRouter
    (OpenAI-compatible multimodal gateway supporting Claude, GPT, Qwen, Gemini, etc.).
    """
    import base64
    import requests as _requests

    prov = (provider or "gemini").strip().lower()
    explicit_key = (api_key or "").strip()
    if explicit_key.startswith("sk-orca-"):
        prov = "orcarouter"
    elif explicit_key.startswith("sk-or-"):
        prov = "openrouter"
    elif explicit_key.startswith("gsk_"):
        prov = "groq"

    omni_base = ""
    if prov == "orcarouter":
        resolved_key = explicit_key or os.environ.get("ORCA_API_KEY", "").strip()
        if not resolved_key:
            return JSONResponse(status_code=400, content={
                "success": False,
                "message": "ORCA_API_KEY is not configured. Set ORCA_API_KEY on the server or paste an sk-orca-... key."
            })
    elif prov == "groq":
        resolved_key = explicit_key or os.environ.get("GROQ_API_KEY", "").strip()
        if not resolved_key:
            return JSONResponse(status_code=400, content={
                "success": False,
                "message": "GROQ_API_KEY is not configured. Set GROQ_API_KEY on the server or paste a gsk_... key."
            })
    elif prov == "flaqai":
        resolved_key = explicit_key or os.environ.get("FLAQ_API_KEY", "").strip()
        if not resolved_key:
            return JSONResponse(status_code=400, content={
                "success": False,
                "message": "FLAQ_API_KEY is not configured. Set FLAQ_API_KEY on the server or paste a Flaq AI key."
            })
    elif prov == "openrouter":
        resolved_key = explicit_key or os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not resolved_key:
            return JSONResponse(status_code=400, content={
                "success": False,
                "message": "OPENROUTER_API_KEY is not configured. Set OPENROUTER_API_KEY on the server or paste an sk-or-... key."
            })
    elif prov == "omnirouter":
        resolved_key = explicit_key or os.environ.get("OMNIROUTER_API_KEY", "").strip()
        omni_base = (base_url or os.environ.get("OMNIROUTER_BASE_URL", "http://localhost:20128/v1")).strip().rstrip("/")
        if not resolved_key and not ("localhost" in omni_base or "127.0.0.1" in omni_base):
            return JSONResponse(status_code=400, content={
                "success": False,
                "message": "OMNIROUTER_API_KEY is required for hosted OmniRouter URLs (optional only for local localhost:20128/v1)."
            })
    else:
        prov = "gemini"
        resolved_key = explicit_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not resolved_key:
            return JSONResponse(status_code=400, content={
                "success": False,
                "message": "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY on the server or paste a key in the UI."
            })

    front_bytes = await file.read()
    if not front_bytes:
        return JSONResponse(status_code=400, content={"success": False, "message": "Empty image upload."})

    front_mime = file.content_type if (file.content_type and file.content_type.startswith("image/")) else "image/jpeg"
    parts_meta = []
    if known_height not in (None, "", "null", "undefined", "0", 0):
        parts_meta.append(f"- Known Height: {known_height} cm")
    if weight not in (None, "", "null", "undefined", "0", 0):
        parts_meta.append(f"- Known Weight: {weight} kg")
    if gender not in (None, "", "auto", "null", "undefined"):
        parts_meta.append(f"- Gender: {gender}")
    if clothing_type:
        parts_meta.append(f"- Clothing: {clothing_type}")
    meta_block = "\n".join(parts_meta) if parts_meta else "- No extra biometrics provided (estimate from visual proportions)."

    schema_keys = {
        "height": 0.0,
        "chest_circumference_cm": 0.0,
        "under_chest_circumference_cm": 0.0,
        "waist_circumference_cm": 0.0,
        "hips_circumference_cm": 0.0,
        "pelvis_circumference_cm": 0.0,
        "shoulder_width_cm": 0.0,
        "front_build_cm": 0.0,
        "neck_waist_length_front_cm": 0.0,
        "arm_length_cm": 0.0,
        "leg_length_cm": 0.0,
        "thigh_circumference_cm": 0.0,
        "neck_circumference_cm": 0.0,
    }

    prompt = (
        "You are an expert anthropometry and tailoring measurement specialist.\n"
        "Analyze the attached full-body photo(s) (front view, plus side profile if provided).\n"
        "Subject metadata:\n"
        f"{meta_block}\n\n"
        "Use these exact tailoring definitions in centimeters (cm):\n"
        "- height: total standing stature from sole to crown\n"
        "- chest_circumference_cm: fullest chest / bust circumference\n"
        "- under_chest_circumference_cm: ribcage band directly below bust / pectorals\n"
        "- waist_circumference_cm: natural narrowest waist / navel circumference\n"
        "- hips_circumference_cm: upper-hip / iliac crest circumference (just below waist)\n"
        "- pelvis_circumference_cm: widest gluteal / seat circumference\n"
        "- shoulder_width_cm: acromion-to-acromion shoulder breadth\n"
        "- front_build_cm: anterior chest width across pectoral / axillary folds\n"
        "- neck_waist_length_front_cm: front vertical distance from collarbone / neck base to waist\n"
        "- arm_length_cm: shoulder tip to wrist\n"
        "- leg_length_cm: outseam length from waist / hip beltline down to floor (NOT crotch inseam)\n"
        "- thigh_circumference_cm: upper thigh circumference below gluteal fold\n"
        "- neck_circumference_cm: neck circumference at base / mid-neck\n\n"
        "Return ONLY valid JSON with these exact numeric keys:\n"
        + json.dumps(schema_keys, indent=2)
    )

    front_b64 = base64.b64encode(front_bytes).decode("utf-8")
    side_b64 = None
    side_mime = "image/jpeg"
    has_side = False
    if side_file is not None and getattr(side_file, "filename", None):
        side_bytes = await side_file.read()
        if side_bytes:
            side_mime = side_file.content_type if (side_file.content_type and side_file.content_type.startswith("image/")) else "image/jpeg"
            side_b64 = base64.b64encode(side_bytes).decode("utf-8")
            has_side = True

    def _resize_jpeg_b64(raw_bytes, max_dim=512):
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return base64.b64encode(raw_bytes).decode("utf-8")
        ih, iw = img.shape[:2]
        sc = min(1.0, float(max_dim) / float(max(ih, iw)))
        if sc < 1.0:
            img = cv2.resize(img, (max(1, int(iw * sc)), max(1, int(ih * sc))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf.tobytes() if ok else raw_bytes).decode("utf-8")

    def _call_openai_vision(endpoint_url, label, model_name, max_dim=None, extra_body=None, timeout_s=60):
        """Send front (+ optional side) images to an OpenAI-compatible vision endpoint."""
        f_b64 = _resize_jpeg_b64(front_bytes, max_dim) if max_dim else front_b64
        f_mime = "image/jpeg" if max_dim else front_mime
        content_blocks = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{f_mime};base64,{f_b64}"}},
        ]
        if side_b64:
            s_b64 = _resize_jpeg_b64(side_bytes, max_dim) if max_dim else side_b64
            s_mime = "image/jpeg" if max_dim else side_mime
            content_blocks.append({"type": "image_url", "image_url": {"url": f"data:{s_mime};base64,{s_b64}"}})
        body = {
            "model": model_name,
            "temperature": 0.1,
            "max_tokens": 2200,
            "messages": [{"role": "user", "content": content_blocks}],
        }
        if extra_body:
            body.update(extra_body)
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "curl/8.0",
        }
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"
        resp = _requests.post(
            endpoint_url,
            headers=headers,
            json=body,
            timeout=timeout_s,
        )
        if not resp.ok:
            return None, JSONResponse(status_code=resp.status_code, content={
                "success": False,
                "message": f"{label} error ({resp.status_code}) [{model_name}]: {resp.text[:300]}"
            })
        msg_obj = resp.json()["choices"][0]["message"]
        return (msg_obj.get("content") or msg_obj.get("reasoning") or ""), None

    t0 = time.time()
    try:
        if prov == "groq":
            model_name = (model or "").strip() or os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
            # Resize to 512px to stay well below Groq's 7000 ITPM free-tier token ceiling
            raw_text, err_resp = _call_openai_vision(
                "https://api.groq.com/openai/v1/chat/completions",
                "Groq API",
                model_name,
                max_dim=512,
                extra_body={"temperature": 0.0, "max_tokens": 600, "response_format": {"type": "json_object"}},
                timeout_s=60,
            )
            if err_resp:
                return err_resp
        elif prov == "orcarouter":
            model_name = (model or "").strip() or os.environ.get("ORCA_MODEL", "anthropic/claude-sonnet-5.5")
            raw_text, err_resp = _call_openai_vision(
                "https://api.orcarouter.ai/v1/chat/completions",
                "OrcaRouter",
                model_name,
                extra_body={"temperature": 0.0, "max_tokens": 600},
                timeout_s=90,
            )
            if err_resp:
                return err_resp
        elif prov == "flaqai":
            model_name = (model or "").strip() or os.environ.get("FLAQ_MODEL", "gemini-3.7-flash-image-to-text")
            raw_text, err_resp = _call_openai_vision(
                "https://api.flaq.ai/api/v1/chat/completions",
                "Flaq AI",
                model_name,
                max_dim=1024,
                timeout_s=60,
            )
            if err_resp:
                return err_resp
        elif prov == "openrouter":
            model_name = (model or "").strip() or os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
            raw_text, err_resp = _call_openai_vision(
                "https://openrouter.ai/api/v1/chat/completions",
                "OpenRouter",
                model_name,
                max_dim=768,
                extra_body={"temperature": 0.0, "max_tokens": 4000, "reasoning": {"effort": "low"}},
                timeout_s=60,
            )
            if err_resp:
                return err_resp
        elif prov == "omnirouter":
            model_name = (model or "").strip() or os.environ.get("OMNIROUTER_MODEL", "auto/best-free")
            omni_endpoint = f"{omni_base}/chat/completions" if not omni_base.endswith("/chat/completions") else omni_base
            raw_text, err_resp = _call_openai_vision(
                omni_endpoint,
                "OmniRouter",
                model_name,
                max_dim=768,
                extra_body={"temperature": 0.0, "max_tokens": 2500},
                timeout_s=60,
            )
            if err_resp:
                return err_resp
        else:
            model_name = (model or "").strip() or os.environ.get("GEMINI_MODEL", "models/gemini-3-flash-preview")
            if not model_name.startswith("models/"):
                model_name = f"models/{model_name}"
            parts = [
                {"text": prompt},
                {"inline_data": {"mime_type": front_mime, "data": front_b64}},
            ]
            if side_b64:
                parts.append({"inline_data": {"mime_type": side_mime, "data": side_b64}})
            url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={resolved_key}"
            payload = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            }
            resp = _requests.post(url, json=payload, timeout=60)
            if resp.status_code == 429 and model_name != "models/gemini-3.1-flash-lite":
                model_name = "models/gemini-3.1-flash-lite"
                url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={resolved_key}"
                resp = _requests.post(url, json=payload, timeout=60)
            if not resp.ok:
                return JSONResponse(status_code=resp.status_code, content={
                    "success": False,
                    "message": f"Gemini API error ({resp.status_code}) [{model_name}]: {resp.text[:300]}"
                })
            raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]

        parsed = _extract_json_dict(raw_text or "")
        cleaned = {}
        for k in schema_keys:
            val = parsed.get(k)
            if val is not None:
                cleaned[k] = round(float(val), 1)
        return JSONResponse(content={
            "success": True,
            "provider": prov,
            "model": model_name,
            "dual_view": has_side,
            "elapsed_s": round(time.time() - t0, 2),
            "measurements": cleaned
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={
            "success": False,
            "message": f"{prov.upper()} estimation failed: {e}"
        })

@app.post("/api/measure/video")
async def measure_video(
    file: UploadFile = File(...),
    known_height: Optional[Any] = Form(None),
    weight: Optional[Any] = Form(None),
    clothing_type: Optional[str] = Form("casual")
):
    vname = file.filename or ""
    if not vname.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Invalid video format. Please upload MP4, AVI, or MOV.")

    active_estimator = get_estimator()
    if active_estimator is None:
        raise HTTPException(status_code=503, detail="3D Body Estimator model is still initializing. Please try again in a few seconds.")

    file_id = str(uuid.uuid4())[:8]
    temp_video_path = os.path.join(OUTPUT_DIR, f"video_{file_id}_{vname}")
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
        "isoline_rings": val_report.get("isoline_rings", []) if isinstance(val_report, dict) else [],
        "landmark_markers": val_report.get("landmark_markers", []) if isinstance(val_report, dict) else [],
        "frames_analyzed": 8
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
