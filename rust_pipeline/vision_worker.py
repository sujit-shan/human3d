"""
Pure Neural Tensor Worker (:8001) for the Rust Axum Pipeline
============================================================
Zero HTTP routing, zero UI logic, zero 3D geometry slicing, zero server.py/measure_body imports.
Runs ONLY neural passes (YOLOv8n crop + SAM 3D Body MHR + optional Sapiens Side / YOLOv8n-seg)
and returns compact base64-encoded little-endian float32 vertex/joint buffers to Rust `human3d_server`.
"""

import base64
import hashlib
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Optional, cast

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "sam-3d-body"))

from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
from tools.vis_utils import visualize_sample_together
from anthropometric_engine import AnthropometricEngine

if hasattr(torch, "set_num_threads"):
    torch.set_num_threads(max(os.cpu_count() or 4, 4))

OUTPUT_DIR = os.path.join(BASE_DIR, "static", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

estimator: Optional[SAM3DBodyEstimator] = None
estimator_loading = False
device = "cuda" if torch.cuda.is_available() else "cpu"

_YOLO_DET = None
_MHR_MODEL = None


def _pack_f32_b64(arr: Optional[np.ndarray]) -> Optional[str]:
    if arr is None:
        return None
    buf = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    return base64.b64encode(buf).decode("ascii")


def _detect_human_bbox(img_bgr: np.ndarray) -> np.ndarray:
    global _YOLO_DET
    h, w = img_bgr.shape[:2]
    try:
        from ultralytics import YOLO
        if _YOLO_DET is None:
            _YOLO_DET = YOLO("yolov8n.pt")
        res = _YOLO_DET(img_bgr, verbose=False)
        boxes = []
        for r in res:
            for b in r.boxes:
                if int(b.cls[0]) == 0 and float(b.conf[0]) >= 0.20:
                    boxes.append(b.xyxy[0].cpu().numpy())
        if boxes:
            arr = np.array(boxes, dtype=np.float32)
            areas = (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])
            return arr[np.argsort(-areas)]
    except Exception as e:
        print("[VisionWorker] YOLO detect warning:", e)
    return np.array([[0, 0, w, h]], dtype=np.float32)


def _resize_fast(img_bgr: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        return cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img_bgr


def _get_mhr():
    global _MHR_MODEL
    if _MHR_MODEL is None:
        p = os.path.join(BASE_DIR, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "assets", "mhr_model.pt")
        if os.path.exists(p):
            _MHR_MODEL = torch.jit.load(p, map_location="cpu")
    return _MHR_MODEL


def _intrinsics_from_focal_or_fov(img_shape, focal_35mm: Optional[float], fov_deg: float = 68.5) -> torch.Tensor:
    h, w = img_shape[:2]
    if focal_35mm is not None and focal_35mm > 5.0:
        f_px = (float(focal_35mm) / 36.0) * float(w)
    else:
        f_px = (float(w) / 2.0) / float(np.tan(np.radians(fov_deg) / 2.0))
    return torch.tensor(
        [[[f_px, 0.0, w / 2.0], [0.0, f_px, h / 2.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )


def _load_estimator():
    global estimator, estimator_loading
    if estimator is not None or estimator_loading:
        return
    estimator_loading = True
    try:
        ckpt = os.path.join(BASE_DIR, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "model.ckpt")
        mhr = os.path.join(BASE_DIR, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "assets", "mhr_model.pt")
        model, cfg = load_sam_3d_body(checkpoint_path=ckpt, mhr_path=mhr, device=device, model_type="mhr")
        cfg.defrost()
        cfg.MODEL.IMAGE_SIZE = [256, 256]
        cfg.freeze()
        estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
        print("[VisionWorker] SAM 3D Body ready!")
    finally:
        estimator_loading = False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_load_estimator, daemon=True).start()
    threading.Thread(target=AnthropometricEngine.get_instance().preload_models, daemon=True).start()
    yield


app = FastAPI(title="Human3D Neural Tensor Worker", lifespan=lifespan)


class InferRequest(BaseModel):
    file_id: str
    front_path: str
    side_path: Optional[str] = None
    detect_ref: bool = False
    focal_35mm: Optional[float] = None


class InferVideoRequest(BaseModel):
    video_path: str


def _extract_side_span_curve(ae: AnthropometricEngine, side_img_bgr, side_hash: str) -> tuple[Optional[list[float]], bool]:
    sap_side = ae.extract_sapiens_landmarks(side_img_bgr, cache_key=side_hash)
    if not sap_side:
        return None, False
    stature_px = float(sap_side.get("stature_px", 0.0))
    heel_y_px = float(sap_side.get("heel_y_px", 0.0))
    if stature_px < 50.0 or heel_y_px <= 0.0:
        return None, True

    cpath = os.path.join(BASE_DIR, "scratch", f"side_mask_{side_hash}.npz")
    if os.path.exists(cpath):
        try:
            curve = np.load(cpath)["span_curve"]
            return [float(x) for x in curve], True
        except Exception:
            pass

    from ultralytics import YOLO
    if ae.yolo_seg_model is None:
        ae.yolo_seg_model = YOLO("yolov8n-seg.pt")
    h_img, w_img = side_img_bgr.shape[:2]
    scale_seg = min(1.0, 640.0 / float(max(h_img, w_img)))
    img_seg = (
        cv2.resize(side_img_bgr, (int(w_img * scale_seg), int(h_img * scale_seg)), interpolation=cv2.INTER_AREA)
        if scale_seg < 1.0
        else side_img_bgr
    )
    hs, ws = img_seg.shape[:2]
    sres = ae.yolo_seg_model(img_seg, classes=[0], verbose=False)[0]
    if sres.masks is None or len(sres.masks.data) == 0:
        return None, True
    best_idx = 0
    if sres.boxes is not None and len(sres.boxes.xyxy) > 1:
        boxes = sres.boxes.xyxy.cpu().numpy()
        best_idx = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
    m_raw = sres.masks.data[best_idx].cpu().numpy()
    mask_s = cv2.resize((m_raw > 0.5).astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST)
    st_s = stature_px * scale_seg
    heel_s = heel_y_px * scale_seg
    span_curve = np.zeros(100, dtype=np.float32)
    for bi in range(100):
        r_v = (bi + 0.5) / 100.0
        yp = int(np.clip(heel_s - r_v * st_s, 0, hs - 1))
        band = mask_s[max(0, yp - 1):min(hs, yp + 2), :]
        spans = []
        for row in band:
            xs = np.where(row > 0)[0]
            if len(xs) >= 3:
                spans.append(float(xs[-1] - xs[0]) / st_s)
        if spans:
            span_curve[bi] = float(np.median(spans))
    os.makedirs(os.path.join(BASE_DIR, "scratch"), exist_ok=True)
    np.savez(cpath, span_curve=span_curve)
    return [float(x) for x in span_curve], True


def _run_frame_sam(img_bgr: np.ndarray, img_hash: str, focal_35mm: Optional[float]):
    boxes = _detect_human_bbox(img_bgr)
    box = boxes[0]
    bw, bh = box[2] - box[0], box[3] - box[1]
    h_i, w_i = img_bgr.shape[:2]
    x1, y1 = max(0, int(box[0] - 0.15 * bw)), max(0, int(box[1] - 0.15 * bh))
    x2, y2 = min(w_i, int(box[2] + 0.15 * bw)), min(h_i, int(box[3] + 0.15 * bh))
    crop_bgr = _resize_fast(img_bgr[y1:y2, x1:x2], 384)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    s_x = crop_bgr.shape[1] / float(max(1, x2 - x1))
    s_y = crop_bgr.shape[0] / float(max(1, y2 - y1))

    cache_path = os.path.join(BASE_DIR, "scratch", f"sam_cache_{img_hash}_v2.npz")
    outputs = None
    if os.path.exists(cache_path):
        try:
            c = np.load(cache_path, allow_pickle=True)
            outputs = [{
                "pred_vertices": c["pred_vertices"],
                "pred_joint_coords": c["pred_joint_coords"] if "pred_joint_coords" in c else None,
                "shape_params": c["shape_params"] if "shape_params" in c else None,
                "mhr_model_params": c["mhr_model_params"] if "mhr_model_params" in c else None,
            }]
        except Exception:
            outputs = None

    if outputs is None:
        cam_int = _intrinsics_from_focal_or_fov(img_bgr.shape, focal_35mm)
        cam_int[0, 0, 0] *= s_x
        cam_int[0, 1, 1] *= s_y
        cam_int[0, 0, 2] = (cam_int[0, 0, 2] - x1) * s_x
        cam_int[0, 1, 2] = (cam_int[0, 1, 2] - y1) * s_y
        if estimator is None:
            raise RuntimeError("SAM 3D Body estimator is not loaded yet.")
        with torch.inference_mode():
            outputs = estimator.process_one_image(crop_rgb, inference_type="body", cam_int=cast(Any, cam_int))
        if outputs and "pred_vertices" in outputs[0]:
            np.savez_compressed(
                cache_path,
                pred_vertices=outputs[0]["pred_vertices"],
                pred_joint_coords=outputs[0].get("pred_joint_coords"),
                shape_params=outputs[0].get("shape_params"),
                mhr_model_params=outputs[0].get("mhr_model_params"),
            )
    return outputs, crop_bgr


def _unpose_mhr(o: dict):
    verts_posed = np.asarray(o["pred_vertices"], dtype=np.float32)
    if float(np.ptp(verts_posed[:, 1])) > 10.0:
        verts_posed = verts_posed / 100.0
    sk_raw = o.get("pred_joint_coords")
    sk_posed = np.asarray(sk_raw, dtype=np.float32) if sk_raw is not None else None
    if sk_posed is not None and float(np.ptp(sk_posed[:, 1])) > 10.0:
        sk_posed = sk_posed / 100.0

    canonical_unposed = False
    verts_cm = verts_posed * 100.0
    sk_cm = sk_posed * 100.0 if sk_posed is not None else None
    if verts_cm[:, 1].min() < -20.0 and verts_cm[:, 1].max() > 20.0:
        verts_cm[:, 1] = -verts_cm[:, 1]

    sh_p = o.get("shape_params")
    mp_p = o.get("mhr_model_params")
    if sh_p is not None and mp_p is not None:
        mhr_engine = getattr(estimator, "mhr", None) or _get_mhr()
        if mhr_engine is not None:
            try:
                sh_t = torch.from_numpy(sh_p).float().unsqueeze(0) if isinstance(sh_p, np.ndarray) else sh_p
                mp_t = torch.from_numpy(mp_p).float().unsqueeze(0) if isinstance(mp_p, np.ndarray) else mp_p
                mp_unp = mp_t.clone()
                mp_unp[0, :127] = 0.0
                with torch.inference_mode():
                    v_raw, sk_raw_u = mhr_engine(sh_t, mp_unp, torch.zeros(1, 72))
                verts_cm = v_raw[0].detach().cpu().numpy().astype(np.float32)
                sk_cm = sk_raw_u[0, :, :3].detach().cpu().numpy().astype(np.float32)
                canonical_unposed = True
            except Exception as e:
                print("[VisionWorker] MHR unpose warning:", e)
    return verts_cm, verts_posed, sk_cm, sk_posed, canonical_unposed


@app.get("/health")
def health():
    return {
        "device": device,
        "model_loaded": estimator is not None,
        "model_loading": estimator_loading,
    }


@app.post("/infer")
def infer(req: InferRequest):
    if estimator is None:
        return {"success": False, "message": "SAM 3D Body still loading"}
    t0 = time.perf_counter()

    img_bgr = cv2.imread(req.front_path)
    if img_bgr is None:
        return {"success": False, "message": "Could not decode front image"}
    with open(req.front_path, "rb") as f:
        img_hash = hashlib.sha256(f.read()).hexdigest()[:16]

    outputs, crop_bgr = _run_frame_sam(img_bgr, img_hash, req.focal_35mm)
    if not outputs or "pred_vertices" not in outputs[0]:
        return {"success": False, "message": "No human body detected"}

    o = outputs[0]
    verts_cm, verts_posed, sk_cm, sk_posed, canonical_unposed = _unpose_mhr(o)

    side_curve = None
    sapiens_side_ok = False
    if req.side_path and os.path.exists(req.side_path):
        side_bgr = cv2.imread(req.side_path)
        if side_bgr is not None:
            with open(req.side_path, "rb") as sf:
                shash = hashlib.sha256(sf.read()).hexdigest()[:16]
            side_curve, sapiens_side_ok = _extract_side_span_curve(AnthropometricEngine.get_instance(), side_bgr, shash)

    prev_name = f"rend_{req.file_id}.jpg"
    prev_path = os.path.join(OUTPUT_DIR, prev_name)
    try:
        if hasattr(estimator, "faces") and estimator.faces is not None and "pred_cam_t" in o:
            cv2.imwrite(prev_path, visualize_sample_together(crop_bgr, outputs, estimator.faces).astype(np.uint8))
        else:
            cv2.imwrite(prev_path, crop_bgr)
    except Exception:
        cv2.imwrite(prev_path, crop_bgr)

    return {
        "success": True,
        "verts_unposed_f32_b64": _pack_f32_b64(verts_cm),
        "verts_posed_f32_b64": _pack_f32_b64(verts_posed),
        "skeleton_f32_b64": _pack_f32_b64(sk_cm),
        "skeleton_posed_f32_b64": _pack_f32_b64(sk_posed),
        "side_span_curve": side_curve,
        "sapiens_side_ok": sapiens_side_ok,
        "canonical_unposed": canonical_unposed,
        "ref_scale_factor": None,
        "ref_type": None,
        "preview_url": f"/static/outputs/{prev_name}",
        "detected_persons": len(outputs),
        "infer_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@app.post("/infer_video")
def infer_video(req: InferVideoRequest):
    if estimator is None:
        return {"success": False, "message": "SAM 3D Body still loading"}
    cap = cv2.VideoCapture(req.video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // 8)
    ae = AnthropometricEngine.get_instance()

    frames = []
    idx = 0
    while cap.isOpened() and len(frames) < 8:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        fr = _resize_fast(frame, 640)
        h_f = hashlib.sha256(fr.tobytes()[:65536]).hexdigest()[:16]
        sap = ae.extract_sapiens_landmarks(fr, cache_key=h_f)
        sharp = float(cv2.Laplacian(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        frames.append((fr, h_f, sap, sharp))
        idx += step
    cap.release()

    if not frames:
        return {"success": False, "message": "No frames decoded from video"}

    is_side = lambda s: bool(s and float(s.get("arm_len_ratio", 0.0)) > 0.0 and (float(s.get("acr_span_ratio", 0.0)) / float(s["arm_len_ratio"])) < 0.30)
    front_cands = [f for f in frames if not is_side(f[2])] or frames
    best_front = max(front_cands, key=lambda f: f[3])
    side_cands = [f for f in frames if is_side(f[2])]
    best_side = max(side_cands, key=lambda f: f[3]) if side_cands else None

    outputs, _ = _run_frame_sam(best_front[0], best_front[1], None)
    if not outputs or "pred_vertices" not in outputs[0]:
        return {"success": False, "message": "No human detected in video"}

    verts_cm, verts_posed, sk_cm, sk_posed, canonical_unposed = _unpose_mhr(outputs[0])
    side_curve = None
    if best_side is not None:
        side_curve, _ = _extract_side_span_curve(ae, best_side[0], best_side[1])

    return {
        "success": True,
        "frames_analyzed": len(frames),
        "verts_unposed_f32_b64": _pack_f32_b64(verts_cm),
        "verts_posed_f32_b64": _pack_f32_b64(verts_posed),
        "skeleton_f32_b64": _pack_f32_b64(sk_cm),
        "skeleton_posed_f32_b64": _pack_f32_b64(sk_posed),
        "side_span_curve": side_curve,
        "canonical_unposed": canonical_unposed,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
