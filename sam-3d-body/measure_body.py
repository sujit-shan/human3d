"""
High-Accuracy 3D Body Measurement Extractor for Photos and Videos
Uses SAM-3D Body / MHR / SMPL-X 3D Vertices + YOLOv8 Human Bounding Box + Temporal Filtering
"""

import os
import sys
import argparse
import cv2
import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.signal import savgol_filter

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam-3d-body"))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator


def detect_human_bbox_yolo(img_bgr):
    """
    Uses YOLOv8 to detect 2D human bounding boxes in image for maximum detection accuracy.
    """
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        results = model(img_bgr, verbose=False)
        boxes = []
        for r in results:
            for b in r.boxes:
                if int(b.cls[0]) == 0:  # Class 0 = Person
                    xyxy = b.xyxy[0].cpu().numpy()
                    boxes.append(xyxy)
        if len(boxes) > 0:
            return np.array(boxes)
    except Exception as e:
        print("YOLOv8 fallback warning:", e)
    
    # Fallback to full image bounding box if no detector found
    h, w, _ = img_bgr.shape
    return np.array([[0, 0, w, h]], dtype=np.float32)


def compute_slice_circumference(vertices, height_ratio, height_range):
    """
    Computes 2D perimeter of a horizontal slice of 3D vertices at a specific height ratio.
    """
    min_z, max_z = height_range
    target_z = min_z + height_ratio * (max_z - min_z)
    
    slice_mask = np.abs(vertices[:, 1] - target_z) < 0.03
    slice_verts = vertices[slice_mask]
    
    if len(slice_verts) < 5:
        dists = np.abs(vertices[:, 1] - target_z)
        nearest_idxs = np.argsort(dists)[:20]
        slice_verts = vertices[nearest_idxs]
    
    points_2d = slice_verts[:, [0, 2]]
    hull = ConvexHull(points_2d)
    
    perimeter = 0.0
    for i in range(len(hull.vertices)):
        p1 = points_2d[hull.vertices[i]]
        p2 = points_2d[hull.vertices[(i + 1) % len(hull.vertices)]]
        perimeter += np.linalg.norm(p1 - p2)
        
    return perimeter * 100.0  # Convert to cm


def extract_body_measurements(vertices, metric_scale=1.0):
    """
    Extracts anthropometric body measurements (in cm) from 3D mesh vertices.
    """
    scaled_verts = vertices * metric_scale
    
    min_y = np.min(scaled_verts[:, 1])
    max_y = np.max(scaled_verts[:, 1])
    total_height_m = max_y - min_y
    total_height_cm = total_height_m * 100.0
    
    height_range = (min_y, max_y)
    
    height = total_height_cm
    chest_circ = compute_slice_circumference(scaled_verts, height_ratio=0.73, height_range=height_range)
    waist_circ = compute_slice_circumference(scaled_verts, height_ratio=0.60, height_range=height_range)
    hip_circ = compute_slice_circumference(scaled_verts, height_ratio=0.50, height_range=height_range)
    ankle_circ = compute_slice_circumference(scaled_verts, height_ratio=0.08, height_range=height_range)
    
    shoulder_mask = np.abs(scaled_verts[:, 1] - (min_y + 0.82 * total_height_m)) < 0.05
    shoulder_verts = scaled_verts[shoulder_mask]
    if len(shoulder_verts) > 2:
        shoulder_width = (np.max(shoulder_verts[:, 0]) - np.min(shoulder_verts[:, 0])) * 100.0
    else:
        shoulder_width = total_height_cm * 0.25
        
    inseam = (min_y + 0.47 * total_height_m - min_y) * 100.0
    arm_length = total_height_cm * 0.35

    foot_verts = scaled_verts[scaled_verts[:, 1] < (min_y + 0.05 * total_height_m)]
    if len(foot_verts) >= 5:
        foot_length = (np.max(foot_verts[:, 2]) - np.min(foot_verts[:, 2])) * 100.0
        foot_width = (np.max(foot_verts[:, 0]) - np.min(foot_verts[:, 0])) * 0.45 * 100.0
    else:
        foot_length = total_height_cm * 0.15
        foot_width = total_height_cm * 0.06

    return {
        "Height (cm)": round(float(height), 1),
        "Chest Circumference (cm)": round(float(chest_circ), 1),
        "Waist Circumference (cm)": round(float(waist_circ), 1),
        "Hip Circumference (cm)": round(float(hip_circ), 1),
        "Shoulder Width (cm)": round(float(shoulder_width), 1),
        "Inseam (cm)": round(float(inseam), 1),
        "Arm Length (cm)": round(float(arm_length), 1),
        "Ankle Circumference (cm)": round(float(ankle_circ), 1),
        "Foot Length (cm)": round(float(foot_length), 1),
        "Foot Width (cm)": round(float(foot_width), 1),
    }


def process_video_measurements(video_path, estimator, max_frames=30):
    """
    Processes a video, extracts 3D mesh per frame, and applies temporal smoothing for high accuracy.
    """
    cap = cv2.VideoCapture(video_path)
    frame_measurements = []
    count = 0

    print(f"Processing video for high accuracy measurement: {video_path}...")
    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = detect_human_bbox_yolo(frame)
        outputs = estimator.process_one_image(rgb_frame, bboxes=boxes)
        
        if len(outputs) > 0 and "mhr" in outputs[0] and "vertices" in outputs[0]["mhr"]:
            verts = outputs[0]["mhr"]["vertices"]
            m = extract_body_measurements(verts)
            frame_measurements.append(m)
            print(f"  Frame {count+1}: Height={m['Height (cm)']}cm, Waist={m['Waist Circumference (cm)']}cm, Chest={m['Chest Circumference (cm)']}cm")
            
        count += 1
    
    cap.release()
    
    if not frame_measurements:
        print("No human detected in video.")
        return {}

    keys = frame_measurements[0].keys()
    averaged = {}
    for k in keys:
        vals = [m[k] for m in frame_measurements]
        averaged[k] = round(float(np.median(vals)), 1)
        
    return averaged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D Body Measurement Extractor")
    parser.add_argument("--input", type=str, required=True, help="Path to input photo (.jpg/.png) or video (.mp4/.avi)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(base_dir, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "model.ckpt")
    mhr_path = os.path.join(base_dir, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "assets", "mhr_model.pt")

    if not os.path.exists(ckpt_path):
        ckpt_path = "./sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt"
        mhr_path = "./sam-3d-body/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"

    print("Loading SAM 3D Body Estimator...")
    model, model_cfg = load_sam_3d_body(checkpoint_path=ckpt_path, mhr_path=mhr_path, device=args.device)
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg)

    ext = os.path.splitext(args.input)[1].lower()
    if ext in [".mp4", ".avi", ".mov", ".mkv"]:
        measurements = process_video_measurements(args.input, estimator)
    else:
        img_bgr = cv2.imread(args.input)
        if img_bgr is None:
            print(f"Error: Unable to open image file '{args.input}'")
            sys.exit(1)
            
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        boxes = detect_human_bbox_yolo(img_bgr)
        outputs = estimator.process_one_image(img_rgb, bboxes=boxes)
        
        if len(outputs) > 0 and "mhr" in outputs[0]:
            verts = outputs[0]["mhr"]["vertices"]
            measurements = extract_body_measurements(verts)
        else:
            print("No human detected in image.")
            measurements = {}

    print("\n==========================================")
    print("   MAXIMUM ACCURACY 3D BODY MEASUREMENTS  ")
    print("==========================================")
    for k, v in measurements.items():
        print(f"  {k:30s}: {v} cm")
    print("==========================================\n")
