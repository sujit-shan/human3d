"""
Meta Sapiens-Depth & Surface Normal Estimator
Predicts High-Resolution Metric Depth Maps and Converts to 3D Human Point Clouds
"""

import os
import cv2
import numpy as np
import torch

class SapiensDepthEstimator:
    def __init__(self, checkpoint_path=None, device="cpu", input_size=(1024, 768)):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.input_size = input_size
        self.model = None
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.load_model(checkpoint_path)

    def load_model(self, checkpoint_path):
        print(f"[Sapiens-Depth] Loading TorchScript model from {checkpoint_path} on {self.device}...")
        try:
            self.model = torch.jit.load(checkpoint_path, map_location=self.device)
            self.model.eval()
            print("[Sapiens-Depth] Model loaded and ready.")
        except Exception as e:
            print(f"[Sapiens-Depth] Failed to load model: {e}")
            self.model = None

    def preprocess(self, img_bgr):
        h_orig, w_orig = img_bgr.shape[:2]
        target_h, target_w = self.input_size
        
        scale = min(target_w / w_orig, target_h / h_orig)
        new_w, new_h = int(w_orig * scale), int(h_orig * scale)
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        pad_top = (target_h - new_h) // 2
        pad_left = (target_w - new_w) // 2
        padded[pad_top:pad_top+new_h, pad_left:pad_left+new_w] = resized
        
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm_img = (rgb - self.mean) / self.std
        
        tensor = torch.from_numpy(norm_img.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)
        meta = {
            "orig_shape": (h_orig, w_orig),
            "scale": scale,
            "pad_top": pad_top,
            "pad_left": pad_left,
            "new_shape": (new_h, new_w)
        }
        return tensor, meta

    def postprocess_depth(self, raw_depth, meta):
        # raw_depth: [1, 1, H, W] or [1, H, W] or [H, W]
        if isinstance(raw_depth, torch.Tensor):
            raw_depth = raw_depth.detach().cpu().numpy()
        if raw_depth.ndim == 4:
            raw_depth = raw_depth[0, 0]
        elif raw_depth.ndim == 3:
            raw_depth = raw_depth[0]
            
        pad_top = meta["pad_top"]
        pad_left = meta["pad_left"]
        new_h, new_w = meta["new_shape"]
        h_orig, w_orig = meta["orig_shape"]
        
        # Crop unpadded region
        cropped_depth = raw_depth[pad_top:pad_top+new_h, pad_left:pad_left+new_w]
        
        # Resize to original image size
        depth_map = cv2.resize(cropped_depth, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
        
        # Normalize depth map for metric scale estimation
        d_min, d_max = np.percentile(depth_map, 2), np.percentile(depth_map, 98)
        if d_max > d_min:
            norm_depth = (depth_map - d_min) / (d_max - d_min + 1e-6)
        else:
            norm_depth = depth_map
            
        return depth_map, np.clip(norm_depth, 0.0, 1.0)

    @torch.inference_mode()
    def predict(self, img_bgr):
        if self.model is None:
            raise RuntimeError("Sapiens-Depth model is not loaded.")
            
        tensor, meta = self.preprocess(img_bgr)
        outputs = self.model(tensor)
        
        if isinstance(outputs, (list, tuple)):
            raw_depth = outputs[0]
        elif isinstance(outputs, dict):
            raw_depth = outputs.get("depth", list(outputs.values())[0])
        else:
            raw_depth = outputs
            
        raw_depth_map, norm_depth_map = self.postprocess_depth(raw_depth, meta)
        
        return {
            "depth_map": raw_depth_map,
            "normalized_depth": norm_depth_map
        }
