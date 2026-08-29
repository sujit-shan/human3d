"""
Meta Sapiens-Pose Estimator (Goliath 308 Keypoints & Standard Whole-Body Landmarks)
"""

import os
import cv2
import numpy as np
import torch

# Standard GOLIATH / Sapiens Keypoint Indices for Major Body Landmarks
KEYPOINT_MAP = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
    "head_top": 17,
    "neck": 18,
    "pelvis": 19,
    "left_big_toe": 20,
    "left_small_toe": 21,
    "left_heel": 22,
    "right_big_toe": 23,
    "right_small_toe": 24,
    "right_heel": 25,
}

class SapiensPoseEstimator:
    def __init__(self, checkpoint_path=None, device="cpu", input_size=(1024, 768)):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.input_size = input_size  # (height, width)
        self.model = None
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.load_model(checkpoint_path)

    def load_model(self, checkpoint_path):
        print(f"[Sapiens-Pose] Loading TorchScript model from {checkpoint_path} on {self.device}...")
        try:
            self.model = torch.jit.load(checkpoint_path, map_location=self.device)
            self.model.eval()
            print("[Sapiens-Pose] Model loaded and ready.")
        except Exception as e:
            print(f"[Sapiens-Pose] Failed to load model: {e}")
            self.model = None

    def preprocess(self, img_bgr):
        h_orig, w_orig = img_bgr.shape[:2]
        target_h, target_w = self.input_size
        
        # Resize maintaining aspect ratio with padding
        scale = min(target_w / w_orig, target_h / h_orig)
        new_w, new_h = int(w_orig * scale), int(h_orig * scale)
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        pad_top = (target_h - new_h) // 2
        pad_left = (target_w - new_w) // 2
        padded[pad_top:pad_top+new_h, pad_left:pad_left+new_w] = resized
        
        # Normalize
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm_img = (rgb - self.mean) / self.std
        
        # To Torch Tensor: [1, 3, H, W]
        tensor = torch.from_numpy(norm_img.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)
        meta = {
            "orig_shape": (h_orig, w_orig),
            "scale": scale,
            "pad_top": pad_top,
            "pad_left": pad_left,
            "new_shape": (new_h, new_w)
        }
        return tensor, meta

    def postprocess_heatmaps(self, heatmaps, meta):
        # heatmaps: [1, K, H_hm, W_hm] or [K, H_hm, W_hm]
        if isinstance(heatmaps, torch.Tensor):
            heatmaps = heatmaps.detach().cpu().numpy()
        if heatmaps.ndim == 4:
            heatmaps = heatmaps[0]
            
        num_kpts, hm_h, hm_w = heatmaps.shape
        kpts = np.zeros((num_kpts, 3), dtype=np.float32)  # [x, y, conf]
        
        scale = meta["scale"]
        pad_top = meta["pad_top"]
        pad_left = meta["pad_left"]
        target_h, target_w = self.input_size
        
        for k in range(num_kpts):
            hm = heatmaps[k]
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(hm)
            x_hm, y_hm = max_loc
            
            # Map heatmap coords to padded input coords
            x_pad = (x_hm + 0.5) * (target_w / hm_w)
            y_pad = (y_hm + 0.5) * (target_h / hm_h)
            
            # Map padded coords back to original image coords
            x_orig = (x_pad - pad_left) / scale
            y_orig = (y_pad - pad_top) / scale
            
            kpts[k] = [x_orig, y_orig, max_val]
            
        return kpts

    @torch.inference_mode()
    def predict(self, img_bgr):
        if self.model is None:
            raise RuntimeError("Sapiens-Pose model is not loaded.")
            
        tensor, meta = self.preprocess(img_bgr)
        outputs = self.model(tensor)
        
        # If output is a list or tuple, extract heatmaps tensor
        if isinstance(outputs, (list, tuple)):
            heatmaps = outputs[0]
        elif isinstance(outputs, dict):
            heatmaps = outputs.get("heatmaps", list(outputs.values())[0])
        else:
            heatmaps = outputs
            
        keypoints = self.postprocess_heatmaps(heatmaps, meta)
        
        # Extract named landmarks
        named_joints = {}
        for name, idx in KEYPOINT_MAP.items():
            if idx < len(keypoints):
                named_joints[name] = keypoints[idx]
                
        return {
            "keypoints_308": keypoints,
            "named_joints": named_joints,
            "total_keypoints": len(keypoints)
        }
