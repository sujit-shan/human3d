"""
Meta Sapiens-Seg Estimator (28 Body-Part Anatomical Semantic Segmentation)
"""

import os
import cv2
import numpy as np
import torch

# Official Meta Sapiens 28 Body-Part Vocabulary
SAPIENS_SEG_CLASSES = [
    "Background",        # 0
    "Apparel",           # 1
    "Face_Neck",         # 2
    "Hair",              # 3
    "Left_Foot",         # 4
    "Left_Hand",         # 5
    "Left_Lower_Arm",    # 6
    "Left_Lower_Leg",    # 7
    "Left_Shoe",         # 8
    "Left_Sock",         # 9
    "Left_Upper_Arm",    # 10
    "Left_Upper_Leg",    # 11
    "Lower_Clothing",    # 12
    "Right_Foot",        # 13
    "Right_Hand",        # 14
    "Right_Lower_Arm",   # 15
    "Right_Lower_Leg",   # 16
    "Right_Shoe",        # 17
    "Right_Sock",        # 18
    "Right_Upper_Arm",   # 19
    "Right_Upper_Leg",   # 20
    "Torso",             # 21
    "Upper_Clothing",    # 22
    "Lower_Lip",         # 23
    "Upper_Lip",         # 24
    "Lower_Teeth",       # 25
    "Upper_Teeth",       # 26
    "Tongue"             # 27
]

class SapiensSegEstimator:
    def __init__(self, checkpoint_path=None, device="cpu", input_size=(1024, 768)):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.input_size = input_size
        self.model = None
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.load_model(checkpoint_path)

    def load_model(self, checkpoint_path):
        print(f"[Sapiens-Seg] Loading TorchScript model from {checkpoint_path} on {self.device}...")
        try:
            self.model = torch.jit.load(checkpoint_path, map_location=self.device)
            self.model.eval()
            print("[Sapiens-Seg] Model loaded and ready.")
        except Exception as e:
            print(f"[Sapiens-Seg] Failed to load model: {e}")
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

    def postprocess_seg(self, logits, meta):
        # logits: [1, 28, H, W] or [28, H, W]
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu()
            seg_map = torch.argmax(logits, dim=1 if logits.ndim == 4 else 0).numpy().astype(np.uint8)
        else:
            seg_map = np.argmax(logits, axis=1 if logits.ndim == 4 else 0).astype(np.uint8)
            
        if seg_map.ndim == 3:
            seg_map = seg_map[0]
            
        pad_top = meta["pad_top"]
        pad_left = meta["pad_left"]
        new_h, new_w = meta["new_shape"]
        h_orig, w_orig = meta["orig_shape"]
        
        # Crop unpadded
        cropped_seg = seg_map[pad_top:pad_top+new_h, pad_left:pad_left+new_w]
        # Resize to original
        full_seg = cv2.resize(cropped_seg, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
        
        return full_seg

    @torch.inference_mode()
    def predict(self, img_bgr):
        if self.model is None:
            raise RuntimeError("Sapiens-Seg model is not loaded.")
            
        tensor, meta = self.preprocess(img_bgr)
        outputs = self.model(tensor)
        
        if isinstance(outputs, (list, tuple)):
            logits = outputs[0]
        elif isinstance(outputs, dict):
            logits = outputs.get("seg", list(outputs.values())[0])
        else:
            logits = outputs
            
        seg_map = self.postprocess_seg(logits, meta)
        
        return {
            "seg_map": seg_map,
            "classes": SAPIENS_SEG_CLASSES
        }
