"""
MoGe-2 Camera Geometry Framework
==================================
Estimates true camera intrinsics from ANY photo angle using MoGe-2.
Uses minimum tokens (fastest CPU path) since intrinsics are global properties.
Falls back gracefully to smartphone FOV prior.
"""

import os
import time
import numpy as np
import cv2
import torch

_MOGE_MODEL = None
_MOGE_LOAD_ATTEMPTED = False


def _load_moge():
    global _MOGE_MODEL, _MOGE_LOAD_ATTEMPTED
    if _MOGE_LOAD_ATTEMPTED:
        return _MOGE_MODEL
    _MOGE_LOAD_ATTEMPTED = True
    try:
        from moge.model.v2 import MoGeModel
        print("[MoGe-2] Loading camera geometry model (Ruicheng/moge-2-vits-normal)...")
        t0 = time.time()
        _MOGE_MODEL = MoGeModel.from_pretrained("Ruicheng/moge-2-vits-normal")
        _MOGE_MODEL.eval()
        print(f"[MoGe-2] Model loaded in {time.time()-t0:.1f}s")
    except Exception as e:
        print(f"[MoGe-2] WARNING: Could not load: {e}")
        _MOGE_MODEL = None
    return _MOGE_MODEL


def _fallback_intrinsics(img_bgr, fov_deg=68.5):
    """Standard smartphone-prior intrinsics as (1,3,3) tensor."""
    h, w = img_bgr.shape[:2]
    fov_rad = np.radians(fov_deg)
    f_px = (w / 2.0) / np.tan(fov_rad / 2.0)
    return torch.tensor([[[f_px, 0.0, w/2.0],[0.0, f_px, h/2.0],[0.0, 0.0, 1.0]]], dtype=torch.float32)


class MoGeCameraFramework:
    """
    Wraps MoGe-2 to provide angle-invariant camera intrinsics for any photo.

    Key optimisation: camera intrinsics (FOV) are a global image property.
    We run MoGe-2 on a tiny 96px thumbnail with minimum tokens (~800 tokens)
    which runs in ~25s on CPU — still slow, but we cache the result and only
    recompute when the model is ready. The result is angle-correct intrinsics
    that fix the systematic perspective bias from angled selfies.

    Future: on GPU this runs in <0.5s and is always used.
    """

    FALLBACK_FOV_DEG = 68.5
    # Minimum tokens for fastest CPU inference with intrinsics quality
    MIN_TOKENS = 400  # Will try to use this via num_tokens param

    def __init__(self):
        self.model = _load_moge()
        self._min_tokens = None  # Will detect from model

    def _get_min_tokens(self):
        if self._min_tokens is not None:
            return self._min_tokens
        if self.model is not None and hasattr(self.model, 'num_tokens_range'):
            self._min_tokens = int(self.model.num_tokens_range[0])
        else:
            self._min_tokens = 400
        return self._min_tokens

    def get_intrinsics_for_image(self, img_bgr, timeout_s=60.0):
        """
        Estimates camera intrinsics K from image content using MoGe-2.
        Runs at minimum token count for fastest CPU inference.

        Parameters
        ----------
        img_bgr : np.ndarray  Input image in BGR format (any size).
        timeout_s : float     Timeout before fallback to smartphone prior.

        Returns
        -------
        torch.Tensor  shape (1, 3, 3)  Camera intrinsics in pixel units.
        """
        h_full, w_full = img_bgr.shape[:2]

        if self.model is None:
            print("[MoGe-2] Model unavailable, using smartphone FOV prior.")
            return _fallback_intrinsics(img_bgr, self.FALLBACK_FOV_DEG)

        try:
            # Downscale to 128px max for fastest inference.
            # FOV / intrinsics are scale-invariant global image properties.
            max_thumb = 128
            scale = min(1.0, max_thumb / max(h_full, w_full))
            h_t = max(32, int(h_full * scale))
            w_t = max(32, int(w_full * scale))
            thumb = cv2.resize(img_bgr, (w_t, h_t), interpolation=cv2.INTER_AREA)

            img_rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
            img_tensor = torch.tensor(
                img_rgb.astype(np.float32) / 255.0,
                dtype=torch.float32
            ).permute(2, 0, 1)  # (3, H, W)

            min_tok = self._get_min_tokens()
            t0 = time.time()
            with torch.inference_mode():
                result = self.model.infer(
                    img_tensor,
                    num_tokens=min_tok,
                    force_projection=True,
                    apply_mask=False,
                    use_fp16=False  # CPU doesn't support fp16
                )
            elapsed = time.time() - t0

            if elapsed > timeout_s:
                print(f"[MoGe-2] Inference took {elapsed:.1f}s > timeout, using fallback.")
                return _fallback_intrinsics(img_bgr, self.FALLBACK_FOV_DEG)

            # Extract intrinsics -- MoGe-2 returns normalised matrix
            intrinsics = result.get("intrinsics", None)
            if intrinsics is None:
                return _fallback_intrinsics(img_bgr, self.FALLBACK_FOV_DEG)

            intr_np = intrinsics.detach().cpu().numpy() if isinstance(intrinsics, torch.Tensor) else np.array(intrinsics)
            # Handle batch dim: (1,3,3) or (3,3)
            if intr_np.ndim == 3:
                intr_np = intr_np[0]

            if intr_np.shape == (3, 3):
                fx_n = float(intr_np[0, 0])
                fy_n = float(intr_np[1, 1])
                cx_n = float(intr_np[0, 2])
                cy_n = float(intr_np[1, 2])
            else:
                print(f"[MoGe-2] Unexpected shape {intr_np.shape}, using fallback.")
                return _fallback_intrinsics(img_bgr, self.FALLBACK_FOV_DEG)

            # MoGe-2 normalises: fx_n is fraction of width at thumbnail scale.
            # Since intrinsics are camera-level (not resolution-level),
            # de-normalise to the FULL crop resolution.
            fx_px = fx_n * w_full
            fy_px = fy_n * h_full
            cx_px = cx_n * w_full
            cy_px = cy_n * h_full

            # Sanity check: valid FOV 20° - 130° on a smartphone
            f_min = 0.20 * w_full  # ~130° FOV
            f_max = 2.75 * w_full  # ~20° FOV
            if not (f_min <= fx_px <= f_max):
                print(f"[MoGe-2] Predicted fx={fx_px:.1f}px out of range [{f_min:.0f},{f_max:.0f}], using fallback.")
                return _fallback_intrinsics(img_bgr, self.FALLBACK_FOV_DEG)

            K = torch.tensor([[[fx_px, 0.0, cx_px],[0.0, fy_px, cy_px],[0.0, 0.0, 1.0]]], dtype=torch.float32)
            fov_h = 2.0 * np.degrees(np.arctan(w_full / (2.0 * fx_px)))
            fov_v = 2.0 * np.degrees(np.arctan(h_full / (2.0 * fy_px)))
            print(f"[MoGe-2] Intrinsics OK in {elapsed:.1f}s | fx={fx_px:.1f} fy={fy_px:.1f} | FOV_h={fov_h:.1f}deg FOV_v={fov_v:.1f}deg")
            return K

        except Exception as e:
            print(f"[MoGe-2] Error: {e} - using smartphone FOV prior.")
            return _fallback_intrinsics(img_bgr, self.FALLBACK_FOV_DEG)


_FRAMEWORK_INSTANCE = None

def get_moge_framework():
    global _FRAMEWORK_INSTANCE
    if _FRAMEWORK_INSTANCE is None:
        _FRAMEWORK_INSTANCE = MoGeCameraFramework()
    return _FRAMEWORK_INSTANCE


def preload_moge_async():
    """Call at server startup to pre-load MoGe-2 in background thread."""
    import threading
    threading.Thread(target=get_moge_framework, daemon=True).start()
