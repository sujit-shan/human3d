"""
High-Speed Resumable Sapiens Model Downloader using native curl.exe & torch.jit verification
"""

import os
import sys
import subprocess
import torch

MODELS = [
    {
        "name": "Sapiens-Pose (0.3B Torchscript)",
        "url": "https://huggingface.co/facebook/sapiens-pose-0.3b-torchscript/resolve/main/sapiens_0.3b_goliath_best_goliath_AP_573_torchscript.pt2",
        "filename": "sapiens_0.3b_goliath_best_goliath_AP_573_torchscript.pt2",
        "min_size_bytes": 1200 * 1024 * 1024
    },
    {
        "name": "Sapiens-Depth (0.3B Torchscript)",
        "url": "https://huggingface.co/facebook/sapiens-depth-0.3b-torchscript/resolve/main/sapiens_0.3b_render_people_epoch_100_torchscript.pt2",
        "filename": "sapiens_0.3b_render_people_epoch_100_torchscript.pt2",
        "min_size_bytes": 1150 * 1024 * 1024
    },
    {
        "name": "Sapiens-Seg (0.3B Torchscript)",
        "url": "https://huggingface.co/facebook/sapiens-seg-0.3b-torchscript/resolve/main/sapiens_0.3b_goliath_best_goliath_mIoU_7673_epoch_194_torchscript.pt2",
        "filename": "sapiens_0.3b_goliath_best_goliath_mIoU_7673_epoch_194_torchscript.pt2",
        "min_size_bytes": 1200 * 1024 * 1024
    }
]

def verify_model(filepath):
    if not os.path.exists(filepath):
        return False
    try:
        print(f"Verifying {filepath} ({os.path.getsize(filepath) / (1024*1024):.1f} MB)...", flush=True)
        m = torch.jit.load(filepath, map_location="cpu")
        print("  -> Verification SUCCESS! Model is 100% valid.", flush=True)
        return True
    except Exception as e:
        print(f"  -> Incomplete or corrupt ({e}).", flush=True)
        return False

def main():
    target_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sapiens_models")
    os.makedirs(target_dir, exist_ok=True)

    for item in MODELS:
        dest = os.path.join(target_dir, item["filename"])
        print(f"\n=======================================================")
        print(f" Checking {item['name']}")
        print(f"=======================================================", flush=True)

        if os.path.exists(dest) and os.path.getsize(dest) >= item["min_size_bytes"]:
            if verify_model(dest):
                continue
            else:
                os.remove(dest)

        # Download with curl.exe with auto-resume (-C -)
        print(f"Downloading from {item['url']} to {dest}...", flush=True)
        cmd = [
            "curl.exe",
            "-L",
            "-C", "-",
            "--retry", "20",
            "--retry-delay", "2",
            "--retry-all-errors",
            "--speed-time", "10",
            "--speed-limit", "50000",
            "-o", dest,
            item["url"]
        ]
        
        while True:
            ret = subprocess.run(cmd)
            if os.path.exists(dest) and os.path.getsize(dest) >= item["min_size_bytes"]:
                if verify_model(dest):
                    break
                else:
                    print("Retrying download...")
            else:
                print(f"Current size: {os.path.getsize(dest) / (1024*1024) if os.path.exists(dest) else 0:.1f} MB. Resuming...")

    print("\n🎉 ALL OFFICIAL META SAPIENS MODELS DOWNLOADED AND VERIFIED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
