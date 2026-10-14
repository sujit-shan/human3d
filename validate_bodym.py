"""
BodyM (Amazon Science / Adversarial Body Sim) Validation & Benchmarking Harness
Validates Human3D Anthropometric Estimation against 3D-Scan Ground Truth.

Dataset Source: https://adversarialbodysim.github.io/
AWS Open Data S3: https://amazon-bodym.s3.amazonaws.com/
"""

import os
import sys

# Force UTF-8 output on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import argparse
import time
import urllib.request
import io
import json
import cv2
import numpy as np
import pandas as pd
import torch

# Ensure local modules are accessible
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, "sam-3d-body"))
sys.path.append(BASE_DIR)

from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from measure_body import extract_body_measurements

S3_BASE_URL = "https://amazon-bodym.s3.amazonaws.com"
CACHE_DIR = os.path.join(BASE_DIR, "data", "bodym_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def fetch_file(s3_relative_path, local_filename=None):
    """
    Downloads file from amazon-bodym S3 bucket with local disk caching.
    """
    if local_filename is None:
        local_filename = s3_relative_path.replace("/", "_")
    local_path = os.path.join(CACHE_DIR, local_filename)

    if os.path.exists(local_path):
        with open(local_path, "rb") as f:
            return f.read()

    url = f"{S3_BASE_URL}/{s3_relative_path}"
    print(f"  Downloading: {url} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Human3D-Validator/1.0"})
        with urllib.request.urlopen(req) as resp:
            content = resp.read()
            with open(local_path, "wb") as f:
                f.write(content)
            return content
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return None


def load_dataset_metadata(split="testA"):
    """
    Loads measurements, metadata (height/weight/gender), and photo mapping.
    """
    m_data = fetch_file(f"{split}/measurements.csv")
    hwg_data = fetch_file(f"{split}/hwg_metadata.csv")
    map_data = fetch_file(f"{split}/subject_to_photo_map.csv")

    if not m_data or not hwg_data or not map_data:
        raise RuntimeError(f"Failed to fetch metadata for split: {split}")

    df_m = pd.read_csv(io.StringIO(m_data.decode("utf-8")))
    df_hwg = pd.read_csv(io.StringIO(hwg_data.decode("utf-8")))
    df_map = pd.read_csv(io.StringIO(map_data.decode("utf-8")))

    # Merge on subject_id
    merged = pd.merge(df_m, df_hwg[["subject_id", "gender", "weight_kg"]], on="subject_id", how="left")
    # Take the first photo mapping per subject
    df_photo_first = df_map.groupby("subject_id")["photo_id"].first().reset_index()
    merged = pd.merge(merged, df_photo_first, on="subject_id", how="left")

    return merged


def get_silhouette_image_and_bbox(split, photo_id):
    """
    Downloads silhouette mask and derives tight subject bounding box.
    """
    mask_bytes = fetch_file(f"{split}/mask/{photo_id}.png")
    if not mask_bytes:
        return None, None

    mask = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None, None

    img_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    
    pts = np.argwhere(mask > 128)
    if len(pts) == 0:
        h, w = mask.shape[:2]
        bbox = np.array([[0, 0, w, h]], dtype=np.float32)
    else:
        y1, x1 = pts.min(axis=0)
        y2, x2 = pts.max(axis=0)
        # 5% padding around silhouette
        h_box, w_box = y2 - y1, x2 - x1
        pad_y = int(h_box * 0.05)
        pad_x = int(w_box * 0.05)
        h_img, w_img = mask.shape[:2]
        x1_p = max(0, x1 - pad_x)
        y1_p = max(0, y1 - pad_y)
        x2_p = min(w_img, x2 + pad_x)
        y2_p = min(h_img, y2 + pad_y)
        bbox = np.array([[x1_p, y1_p, x2_p, y2_p]], dtype=np.float32)

    return img_rgb, bbox


def run_benchmark(num_samples=5, split="testA", device="cpu", model_type="mhr", output_json="benchmark_bodym_results.json"):
    print("=" * 75)
    print(f"  HUMAN3D ANTHROPOMETRIC VALIDATION: BodyM Benchmark [{split}]")
    print("=" * 75)

    # 1. Load Ground Truth Metadata
    print("\n[1/3] Loading BodyM 3D-Scan Ground Truth Metadata...")
    df = load_dataset_metadata(split=split)
    total_subjects = len(df)
    print(f"  Total subjects in {split}: {total_subjects}")
    
    if num_samples is not None and num_samples > 0:
        df_eval = df.head(num_samples).copy()
    else:
        df_eval = df.copy()
    print(f"  Evaluating {len(df_eval)} subjects...\n")

    # 2. Load SAM 3D Body Model
    print(f"[2/3] Loading SAM 3D Body ({model_type.upper()}) on {device.upper()}...")
    ckpt_path = os.path.join(BASE_DIR, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "model.ckpt")
    mhr_path = os.path.join(BASE_DIR, "sam-3d-body", "checkpoints", "sam-3d-body-dinov3", "assets", "mhr_model.pt")
    
    model, model_cfg = load_sam_3d_body(checkpoint_path=ckpt_path, device=device, mhr_path=mhr_path, model_type=model_type)
    model_cfg.defrost()
    model_cfg.MODEL.IMAGE_SIZE = [256, 256]
    model_cfg.freeze()
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg)
    print("  SAM 3D Body Estimator Ready.\n")

    # Metrics Mapping: Ground Truth Column -> Human3D Metric Name
    METRIC_MAP = {
        "height": "Height (cm)",
        "chest": "Chest Circumference (cm)",
        "waist": "Waist Circumference (cm)",
        "hip": "Hip Circumference (cm)",
        "shoulder-breadth": "Shoulder Width (cm)",
        "leg-length": "Inseam (cm)",
        "arm-length": "Arm Length (cm)",
        "ankle": "Ankle Circumference (cm)",
    }

    results = []
    error_accum = {k: [] for k in METRIC_MAP.keys()}

    print("[3/3] Running Validation Inference...")
    for idx, row in df_eval.iterrows():
        sub_id = row["subject_id"]
        photo_id = row["photo_id"]
        gt_height = float(row["height"])
        gender = str(row.get("gender", "unknown"))

        print(f"\n--- Subject #{len(results)+1}/{len(df_eval)}: ID={sub_id[:12]}... (Gender: {gender}, GT Height: {gt_height:.1f} cm) ---")

        # Load input image
        img_rgb, bbox = get_silhouette_image_and_bbox(split, photo_id)
        if img_rgb is None:
            print("  Skipping: Silhouette mask not found.")
            continue

        # Forward pass
        t0 = time.time()
        with torch.inference_mode():
            outputs = estimator.process_one_image(img_rgb, bboxes=bbox)
        t_infer = time.time() - t0

        if not outputs or "pred_vertices" not in outputs[0]:
            print("  Warning: Estimator produced no vertices.")
            continue

        verts = outputs[0]["pred_vertices"]
        shape_params = outputs[0].get("shape_params")
        mhr_model_params = outputs[0].get("mhr_model_params")
        mhr_model = getattr(estimator, "mhr", None)
        wt = float(row["weight_kg"]) if pd.notnull(row.get("weight_kg")) else None

        # Extract measurements using canonical A-pose kinematics and known stature calibration
        skeleton = outputs[0].get("pred_skeleton")
        pred_m = extract_body_measurements(
            verts,
            known_height_cm=gt_height,
            shape_params=shape_params,
            mhr_model_params=mhr_model_params,
            mhr_model=mhr_model,
            weight_kg=wt,
            clothing_type="nude",
            skeleton=skeleton
        )

        # Compare with Ground Truth
        subject_record = {
            "index": len(results) + 1,
            "subject_id": sub_id,
            "photo_id": photo_id,
            "gender": gender,
            "inference_time_s": round(t_infer, 2),
            "metrics": {}
        }

        print(f"  Inference Time: {t_infer:.2f}s")
        print(f"  {'Measurement':<26s} | {'Ground Truth':>12s} | {'Predicted':>10s} | {'Abs Error':>10s} | {'Accuracy':>9s}")
        print("  " + "-" * 75)

        for gt_col, pred_name in METRIC_MAP.items():
            gt_val = float(row[gt_col])
            pred_val = float(pred_m.get(pred_name, 0.0))
            abs_err = abs(pred_val - gt_val)
            pct_acc = max(0.0, 100.0 - (abs_err / gt_val * 100.0))

            error_accum[gt_col].append(abs_err)

            subject_record["metrics"][gt_col] = {
                "ground_truth": round(gt_val, 1),
                "predicted": round(pred_val, 1),
                "abs_error_cm": round(abs_err, 2),
                "accuracy_pct": round(pct_acc, 2),
            }

            print(f"  {pred_name:<26s} | {gt_val:10.1f} cm | {pred_val:8.1f} cm | {abs_err:8.1f} cm | {pct_acc:8.1f}%")

        results.append(subject_record)

    # 4. Generate Overall Scorecard Summary
    print("\n" + "=" * 75)
    print("  OVERALL BENCHMARK SCORECARD ACROSS TESTED SUBJECTS")
    print("=" * 75)
    print(f"{'Measurement':<26s} | {'MAE (cm)':>10s} | {'RMSE (cm)':>10s} | {'Max Err (cm)':>12s} | {'Mean Acc (%)':>12s}")
    print("-" * 75)

    summary_stats = {}
    overall_mae = []
    overall_acc = []

    for gt_col, pred_name in METRIC_MAP.items():
        errs = np.array(error_accum[gt_col])
        if len(errs) == 0:
            continue
        mae = float(np.mean(errs))
        rmse = float(np.sqrt(np.mean(errs ** 2)))
        max_err = float(np.max(errs))
        
        # Calculate mean accuracy
        accs = [r["metrics"][gt_col]["accuracy_pct"] for r in results]
        mean_acc = float(np.mean(accs))

        overall_mae.append(mae)
        overall_acc.append(mean_acc)

        summary_stats[gt_col] = {
            "name": pred_name,
            "mae_cm": round(mae, 2),
            "rmse_cm": round(rmse, 2),
            "max_err_cm": round(max_err, 2),
            "mean_accuracy_pct": round(mean_acc, 2)
        }

        print(f"{pred_name:<26s} | {mae:8.2f} cm | {rmse:8.2f} cm | {max_err:10.2f} cm | {mean_acc:10.2f}%")

    mean_overall_mae = float(np.mean(overall_mae))
    mean_overall_acc = float(np.mean(overall_acc))

    print("-" * 75)
    print(f"{'OVERALL AVERAGE':<26s} | {mean_overall_mae:8.2f} cm | {'-':>10s} | {'-':>12s} | {mean_overall_acc:10.2f}%")
    print("=" * 75)

    # Save to JSON
    export_payload = {
        "dataset": "BodyM (Amazon Science / Adversarial Body Sim)",
        "dataset_url": "https://adversarialbodysim.github.io/",
        "split": split,
        "sample_count": len(results),
        "overall_mae_cm": round(mean_overall_mae, 2),
        "overall_mean_accuracy_pct": round(mean_overall_acc, 2),
        "summary": summary_stats,
        "individual_results": results
    }

    out_path = os.path.join(BASE_DIR, output_json)
    with open(out_path, "w") as f:
        json.dump(export_payload, f, indent=2)
    print(f"\n[OK] Full benchmark results successfully saved to: {out_path}\n")

    return export_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BodyM Ground-Truth Validation Harness for Human3D")
    parser.add_argument("--samples", type=int, default=5, help="Number of test subjects to validate (default: 5, use -1 for all)")
    parser.add_argument("--split", type=str, default="testA", choices=["testA", "testB", "train"], help="BodyM dataset split")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run inference on ('cpu' or 'cuda')")
    parser.add_argument("--model", type=str, default="mhr", choices=["mhr", "smplx"], help="Model type")
    parser.add_argument("--output", type=str, default="benchmark_bodym_results.json", help="Output JSON path")
    args = parser.parse_args()

    num = None if args.samples == -1 else args.samples
    run_benchmark(num_samples=num, split=args.split, device=args.device, model_type=args.model, output_json=args.output)
