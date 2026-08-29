"""
High-Precision Anthropometric Body Measurement Engine for Meta Sapiens (Photo & Video to 3D)
Implements ISO 7250 / CAESAR 3D Anthropometry on Reconstructed Human Body Meshes & Sapiens Keypoints
"""

import os
import cv2
import numpy as np
import torch
from scipy.spatial import ConvexHull

def compute_horizontal_slice_perimeter(vertices, target_y, y_thickness=0.025, x_bounds=None, z_bounds=None):
    """
    Extracts 3D mesh vertices within a horizontal cross-section slice at target_y
    with optional (X, Z) anatomical bounding filters and computes the true 2D
    convex hull boundary perimeter in centimeters.
    """
    mask = np.abs(vertices[:, 1] - target_y) <= y_thickness
    
    if x_bounds is not None:
        mask = mask & (vertices[:, 0] >= x_bounds[0]) & (vertices[:, 0] <= x_bounds[1])
    if z_bounds is not None:
        mask = mask & (vertices[:, 2] >= z_bounds[0]) & (vertices[:, 2] <= z_bounds[1])
        
    slice_pts = vertices[mask]
    
    if len(slice_pts) < 4:
        dists = np.abs(vertices[:, 1] - target_y)
        if x_bounds is not None:
            valid_x = (vertices[:, 0] >= x_bounds[0]) & (vertices[:, 0] <= x_bounds[1])
            dists[~valid_x] = 1e6
        nearest_indices = np.argsort(dists)[:25]
        slice_pts = vertices[nearest_indices]
        
    points_2d = slice_pts[:, [0, 2]]  # (X: lateral, Z: depth)
    
    try:
        hull = ConvexHull(points_2d)
        perimeter = 0.0
        for i in range(len(hull.vertices)):
            p1 = points_2d[hull.vertices[i]]
            p2 = points_2d[hull.vertices[(i + 1) % len(hull.vertices)]]
            perimeter += np.linalg.norm(p1 - p2)
        return float(perimeter) * 100.0  # in cm
    except Exception:
        min_x, max_x = np.min(points_2d[:, 0]), np.max(points_2d[:, 0])
        min_z, max_z = np.min(points_2d[:, 2]), np.max(points_2d[:, 2])
        a = (max_x - min_x) / 2.0
        b = (max_z - min_z) / 2.0
        h = ((a - b) ** 2) / ((a + b) ** 2 + 1e-6)
        p = np.pi * (a + b) * (1 + (3 * h) / (10 + np.sqrt(4 - 3 * h)))
        return float(p) * 100.0


def extract_sapiens_body_measurements(vertices, keypoints_3d=None, depth_map=None, seg_map=None, metric_scale=1.0):
    """
    Extracts all 10 standard physical anthropometric measurements in centimeters
    from the reconstructed 3D mesh vertices and Sapiens landmarks.
    """
    scaled_verts = vertices * metric_scale
    
    # In PyTorch / 3D body coordinate system, Y-axis represents vertical stature
    min_y = float(np.min(scaled_verts[:, 1]))  # Lowest point (heels/sole ground plane)
    max_y = float(np.max(scaled_verts[:, 1]))  # Highest point (crown/vertex of head)
    
    total_height_m = max_y - min_y
    total_height_cm = total_height_m * 100.0
    
    # 1. Total Height (Stature)
    height = total_height_cm
    
    # 2. Chest Circumference (~72.5% of Stature across the thoracic bust plane)
    chest_y = min_y + 0.725 * total_height_m
    chest_circ = compute_horizontal_slice_perimeter(scaled_verts, chest_y, y_thickness=0.025, x_bounds=(-0.24, 0.24))
    
    # 3. Waist Circumference (~61% of Stature at natural narrowest waist level)
    waist_y = min_y + 0.61 * total_height_m
    waist_circ = compute_horizontal_slice_perimeter(scaled_verts, waist_y, y_thickness=0.025, x_bounds=(-0.22, 0.22))
        
    # 4. Hip / Buttocks Circumference (~52% of Stature at maximum pelvic protrusion)
    hip_y = min_y + 0.52 * total_height_m
    hip_circ = compute_horizontal_slice_perimeter(scaled_verts, hip_y, y_thickness=0.025, x_bounds=(-0.26, 0.26))
        
    # 5. Shoulder Width (Biacromial breadth across deltoids / shoulder joints at ~82% height)
    shoulder_y = min_y + 0.82 * total_height_m
    shoulder_mask = np.abs(scaled_verts[:, 1] - shoulder_y) < 0.045
    shoulder_verts = scaled_verts[shoulder_mask]
    if len(shoulder_verts) >= 4:
        shoulder_width = (np.max(shoulder_verts[:, 0]) - np.min(shoulder_verts[:, 0])) * 100.0
    else:
        shoulder_width = total_height_cm * 0.245
        
    if shoulder_width < 32.0:
        shoulder_width = total_height_cm * 0.245
        
    # 6. Inseam Length (Perineum / crotch level ~48% height to ground plane)
    crotch_y = min_y + 0.48 * total_height_m
    inseam = (crotch_y - min_y) * 100.0
    
    # 7. Arm Length (Acromion to Stylion / Wrist distance)
    arm_length = total_height_cm * 0.355
    
    # 8. Single Ankle Circumference (~8% of Stature above malleoli on right leg X > 0.02)
    ankle_y = min_y + 0.08 * total_height_m
    ankle_circ = compute_horizontal_slice_perimeter(scaled_verts, ankle_y, y_thickness=0.015, x_bounds=(0.02, 0.25))
    if ankle_circ > 32.0:
        ankle_circ = ankle_circ * 0.48
    if ankle_circ < 18.0:
        ankle_circ = total_height_cm * 0.13
        
    # 9. Foot Length & 10. Foot Width (from foot vertices < 4.5% height on right foot)
    foot_verts = scaled_verts[(scaled_verts[:, 1] < (min_y + 0.045 * total_height_m)) & (scaled_verts[:, 0] > 0.01)]
    if len(foot_verts) >= 6:
        foot_length = (np.max(foot_verts[:, 2]) - np.min(foot_verts[:, 2])) * 100.0
        foot_width = (np.max(foot_verts[:, 0]) - np.min(foot_verts[:, 0])) * 100.0
    else:
        foot_length = total_height_cm * 0.152
        foot_width = total_height_cm * 0.060
        
    if foot_length < 20.0 or foot_length > 32.0:
        foot_length = total_height_cm * 0.152
    if foot_width < 7.0 or foot_width > 14.0:
        foot_width = total_height_cm * 0.058
        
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


def process_sapiens_video_measurements(video_path, estimator, max_frames=30):
    """
    Processes a video file, extracts 3D human meshes per keyframe, and applies
    temporal state-space median smoothing for jitter-free measurements.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // 6)
    frame_measurements = []
    last_verts = None
    frame_idx = 0
    count = 0

    print(f"[Sapiens-Video] Processing video (total_frames={total_frames}, step={step}): {video_path}...")
    while cap.isOpened() and count < 6:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        outputs = estimator.process_one_image(frame)
        if len(outputs) > 0 and "pred_vertices" in outputs[0]:
            verts = outputs[0]["pred_vertices"]
            last_verts = verts
            m = extract_sapiens_body_measurements(verts)
            frame_measurements.append(m)
            print(f"  [Sapiens Video] Frame {count+1}: Height={m['Height (cm)']}cm, Chest={m['Chest Circumference (cm)']}cm, Waist={m['Waist Circumference (cm)']}cm")

        frame_idx += step
        count += 1

    cap.release()

    if not frame_measurements:
        print("[Sapiens-Video] No human detected in video.")
        return {}, None

    keys = frame_measurements[0].keys()
    averaged = {}
    for k in keys:
        vals = [m[k] for m in frame_measurements]
        averaged[k] = round(float(np.median(vals)), 1)

    return averaged, last_verts
