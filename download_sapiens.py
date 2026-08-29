"""
Official Meta Sapiens Checkpoint Downloader with Progress Tracking & Integrity Verification
Downloads Sapiens-Pose (308 keypoints), Sapiens-Depth, and Sapiens-Seg from Hugging Face
"""

import os
import sys
import time
import urllib.request
import torch

MODELS = {
    "pose": {
        "name": "Sapiens-Pose (0.3B Torchscript)",
        "url": "https://huggingface.co/facebook/sapiens-pose-0.3b-torchscript/resolve/main/sapiens_0.3b_goliath_best_goliath_AP_573_torchscript.pt2",
        "filename": "sapiens_0.3b_goliath_best_goliath_AP_573_torchscript.pt2",
        "size_expected_mb": 1258.4,
    },
    "depth": {
        "name": "Sapiens-Depth (0.3B Torchscript)",
        "url": "https://huggingface.co/facebook/sapiens-depth-0.3b-torchscript/resolve/main/sapiens_0.3b_render_people_epoch_100_torchscript.pt2",
        "filename": "sapiens_0.3b_render_people_epoch_100_torchscript.pt2",
        "size_expected_mb": 1221.2,
    },
    "seg": {
        "name": "Sapiens-Seg (0.3B Torchscript)",
        "url": "https://huggingface.co/facebook/sapiens-seg-0.3b-torchscript/resolve/main/sapiens_0.3b_goliath_best_goliath_mIoU_7673_epoch_194_torchscript.pt2",
        "filename": "sapiens_0.3b_goliath_best_goliath_mIoU_7673_epoch_194_torchscript.pt2",
        "size_expected_mb": 1295.9,
    },
}

def download_file(url, target_path, model_name):
    tmp_path = target_path + ".tmp"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    
    # Check if already fully downloaded and valid
    if os.path.exists(target_path) and os.path.getsize(target_path) > 100 * 1024 * 1024:
        print(f"[{model_name}] Checkpoint already exists at {target_path} ({os.path.getsize(target_path) / (1024*1024):.1f} MB). Verifying...")
        try:
            m = torch.jit.load(target_path, map_location="cpu")
            print(f"[{model_name}] Verified successfully with torch.jit.load!")
            return True
        except Exception as e:
            print(f"[{model_name}] Existing file corrupt ({e}). Re-downloading...")
            os.remove(target_path)

    req = urllib.request.Request(url, headers=headers)
    print(f"\n=======================================================")
    print(f" Downloading {model_name}")
    print(f" Source URL: {url}")
    print(f" Target Path: {target_path}")
    print(f"=======================================================")
    
    t0 = time.time()
    last_print = 0
    
    try:
        with urllib.request.urlopen(req) as response, open(tmp_path, "wb") as out_file:
            total_size = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 1024 * 4  # 4MB chunks for fast network throughput
            
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                
                # Print progress every 2 seconds
                now = time.time()
                if now - last_print >= 2.0 or downloaded == total_size:
                    percent = (downloaded / total_size * 100) if total_size > 0 else 0
                    speed = (downloaded / (now - t0)) / (1024 * 1024) if (now - t0) > 0 else 0
                    print(f" Progress: {downloaded / (1024*1024):.1f}MB / {total_size / (1024*1024):.1f}MB ({percent:.1f}%) - Speed: {speed:.2f} MB/s", flush=True)
                    last_print = now
                    
        # Rename tmp to target
        if os.path.exists(target_path):
            os.remove(target_path)
        os.rename(tmp_path, target_path)
        print(f"[{model_name}] Download complete in {time.time() - t0:.1f}s! Verifying torch.jit integrity...")
        
        # Verify
        m = torch.jit.load(target_path, map_location="cpu")
        print(f"[{model_name}] Verification SUCCESSFUL! Model ready.")
        return True
    except Exception as e:
        print(f"[{model_name}] Error during download: {e}")
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        return False

def main():
    target_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sapiens_models")
    os.makedirs(target_dir, exist_ok=True)
    
    selected = sys.argv[1:] if len(sys.argv) > 1 else ["pose", "depth", "seg"]
    for key in selected:
        if key in MODELS:
            info = MODELS[key]
            target_file = os.path.join(target_dir, info["filename"])
            success = download_file(info["url"], target_file, info["name"])
            if not success:
                print(f"Failed to download {info['name']}.")

if __name__ == "__main__":
    main()
