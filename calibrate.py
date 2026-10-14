"""
calibrate.py — Run all dataset samples, compute mean signed errors, and
               auto-patch the CALIB dict in measure_body.py.

Usage:
    python calibrate.py
"""

import os
import json
import time
import requests
import re

DATASET_DIR   = "static/samples/sujit_dataset"
SERVER_URL    = "http://localhost:8000"
MEASURE_FILE  = "measure_body.py"

# -----------------------------------------------------------------------
# Ground-truth key mappings: dataset key → API response key
# -----------------------------------------------------------------------
KEY_MAP = {
    "chest_circumference_cm":      "chest_circumference_cm",
    "waist_circumference_cm":      "waist_circumference_cm",
    "hips_circumference_cm":       "hips_circumference_cm",
    "shoulder_width_cm":           "shoulder_width_cm",
    "arm_length_cm":               "arm_length_cm",
    "leg_length_cm":               "leg_length_cm",
    "thigh_circumference_cm":      "thigh_circumference_cm",
    "neck_circumference_cm":       "neck_circumference_cm",
    "pelvis_circumference_cm":     "pelvis_circumference_cm",
    "under_chest_circumference_cm":"under_chest_circumference_cm",
}

# CALIB key for each measurement key
MEAS_TO_CALIB = {
    "chest_circumference_cm":       "chest",
    "waist_circumference_cm":       "waist",
    "hips_circumference_cm":        "hip",
    "shoulder_width_cm":            "shoulder",
    "arm_length_cm":                "arm",
    "leg_length_cm":                "leg",
    "thigh_circumference_cm":       "thigh",
    "neck_circumference_cm":        "neck",
    "pelvis_circumference_cm":      "pelvis",
    "under_chest_circumference_cm": "under_chest",
}

def parse_gt_value(v):
    """Parse a GT value that may be numeric or a string like '70.0_tbr'."""
    if v is None:
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        # Strip non-numeric suffix e.g. '70.0_tbr' -> 70.0
        import re as _re
        m = _re.match(r'[+-]?\d+\.?\d*', str(v))
        return float(m.group()) if m else None


def wait_for_server(timeout=120):
    print("Waiting for server...", end="", flush=True)
    for _ in range(timeout):
        try:
            r = requests.get(f"{SERVER_URL}/api/health", timeout=2)
            if r.json().get("model_loaded"):
                print(" ready!")
                return True
        except Exception:
            pass
        time.sleep(1)
        print(".", end="", flush=True)
    print(" TIMEOUT")
    return False

def load_gt(sample_dir):
    path = os.path.join(sample_dir, "measurements.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def run_sample(sample_dir, gt):
    img_path = os.path.join(sample_dir, "front_img.jpg")
    if not os.path.exists(img_path):
        img_path = os.path.join(sample_dir, "front.jpg")
    if not os.path.exists(img_path):
        return None

    known_h = parse_gt_value(
        gt.get("height") or gt.get("total_height_cm") or gt.get("height_cm")
    )
    if known_h is None:
        return None

    try:
        with open(img_path, "rb") as f:
            res = requests.post(
                f"{SERVER_URL}/api/measure/photo",
                files={"file": f},
                data={"known_height": str(float(known_h)), "clothing_type": "casual"},
                timeout=180,
            )
        return res.json().get("measurements", {})
    except Exception as e:
        print(f"  ERROR: {e}")
        return None

def compute_offsets(all_errors):
    """
    all_errors: dict { calib_key: [error1, error2, ...] }
    Returns dict { calib_key: mean_needed_offset }
    (positive offset = prediction is too low, needs to be raised)
    """
    offsets = {}
    for k, errs in all_errors.items():
        if errs:
            # mean_error = mean(predicted - gt)
            # if negative → we under-predict → need positive offset
            mean_err = sum(errs) / len(errs)
            offsets[k] = round(-mean_err, 2)  # negate: offset corrects the bias
    return offsets

def patch_calib(offsets):
    with open(MEASURE_FILE, "r", encoding="utf-8") as f:
        src = f.read()

    for calib_key, value in offsets.items():
        sign = "+" if value >= 0 else ""
        # Replace the line:  "key":  <old_value>,
        pattern = rf'(""{calib_key}"":\s*)([+-]?\d+\.?\d*)'
        # Use a simpler approach - replace line by line
    
    lines = src.splitlines(keepends=True)
    new_lines = []
    for line in lines:
        replaced = False
        for calib_key, value in offsets.items():
            # Match lines like:   "chest":       0.0,
            m = re.match(rf'\s+""{calib_key}"":\s+[+-]?\d+\.?\d*,', line)
            if m:
                indent = len(line) - len(line.lstrip())
                new_lines.append(f'{" " * indent}"{calib_key}": {value},\n')
                replaced = True
                break
        if not replaced:
            new_lines.append(line)

    with open(MEASURE_FILE, "w", encoding="utf-8") as f:
        f.writelines(new_lines)

def main():
    if not wait_for_server():
        print("Server not available. Start the server first.")
        return

    samples = sorted([
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ], key=lambda x: int(x) if x.isdigit() else 0)

    print(f"\nFound {len(samples)} samples: {samples}\n")

    all_errors = {k: [] for k in MEAS_TO_CALIB.values()}
    results = []

    for i, sample in enumerate(samples):
        sample_dir = os.path.join(DATASET_DIR, sample)
        gt = load_gt(sample_dir)
        if gt is None:
            print(f"[{sample}] No measurements.json — skipping")
            continue

        print(f"[{i+1}/{len(samples)}] Sample {sample}", end=" ... ", flush=True)
        pred = run_sample(sample_dir, gt)
        if pred is None:
            print("SKIP (no image or request failed)")
            continue

        row = {"sample": sample}
        for meas_key, calib_key in MEAS_TO_CALIB.items():
            gt_val = parse_gt_value(gt.get(meas_key))
            pr_val = pred.get(meas_key)
            if gt_val is not None and pr_val is not None:
                err = float(pr_val) - gt_val
                all_errors[calib_key].append(err)
                row[meas_key] = {"pred": float(pr_val), "gt": gt_val, "err": round(err, 2)}
        
        results.append(row)
        
        # Quick summary for this sample
        errs = [v["err"] for v in row.values() if isinstance(v, dict) and "err" in v]
        if errs:
            print(f"mean_err={sum(errs)/len(errs):+.1f} cm")
        else:
            print("no matching GT fields")

    print("\n" + "="*65)
    print("CALIBRATION RESULTS — Mean errors per measurement:")
    print("="*65)
    print(f"{'CALIB KEY':<18} {'N':>4} {'MEAN ERR':>10} {'NEEDED OFFSET':>14}")
    print("-"*50)

    offsets = compute_offsets(all_errors)
    for calib_key, errs in all_errors.items():
        if errs:
            mean_err = sum(errs) / len(errs)
            needed = offsets[calib_key]
            print(f"{calib_key:<18} {len(errs):>4} {mean_err:>+10.2f} {needed:>+14.2f}")

    print()
    print("Computed CALIB offsets:")
    print(json.dumps(offsets, indent=2))

    # Save to JSON
    with open("calibration_offsets.json", "w") as f:
        json.dump(offsets, f, indent=2)
    print("\nSaved to calibration_offsets.json")

    # Now auto-patch measure_body.py
    print("\nPatching CALIB values in measure_body.py...")
    with open(MEASURE_FILE, "r", encoding="utf-8") as f:
        src = f.read()

    # Find the CALIB block and replace each value
    new_src = src
    for calib_key, value in offsets.items():
        # Match:  "chest":       0.0,   or  "chest": +2.26,  etc.
        pattern = rf'("{re.escape(calib_key)}":\s*)([+-]?\d+\.?\d*)'
        replacement = rf'\g<1>{value}'
        new_src, count = re.subn(pattern, replacement, new_src)
        if count:
            print(f"  {calib_key}: -> {value:+.2f}")
        else:
            print(f"  WARNING: could not patch '{calib_key}'")

    with open(MEASURE_FILE, "w", encoding="utf-8") as f:
        f.write(new_src)

    print("\nDone! Restart the server and retest accuracy.")
    print(f"Processed {len(results)} / {len(samples)} samples.")

if __name__ == "__main__":
    main()
