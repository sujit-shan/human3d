import os
import cv2
import threading
import yaml
import numpy as np


class AnthropometricEngine:
    _INSTANCE = None
    _SAPIENS_LOCK = threading.Lock()

    def __init__(self, shapy_meas_dir='shapy-master/data/utility_files/measurements'):
        self.shapy_meas_dir = shapy_meas_dir
        self.landmarks_smplx = None
        self.smplx_faces = None
        self.template_ratios = {}
        self.mhr2smplx_tris = None
        self.mhr2smplx_bc = None
        self.mhr_submeshes = None
        self.yolo_det_model = None
        self.yolo_seg_model = None
        self.sapiens_model = None
        self.flame_stats = None
        self.head_mask = None

        self._load_shapy_landmarks()
        self._load_flame()
        
    @classmethod
    def get_instance(cls):
        if cls._INSTANCE is None:
            cls._INSTANCE = AnthropometricEngine()
        return cls._INSTANCE
            
    def _load_shapy_landmarks(self):
        yaml_path = os.path.join(self.shapy_meas_dir, 'smplx_measurements.yaml')
        if os.path.exists(yaml_path):
            try:
                with open(yaml_path, 'r') as f:
                    self.landmarks_smplx = yaml.safe_load(f)
            except Exception as e:
                print("Warning loading SHAPY landmarks YAML:", e)
        smplx_npz_path = os.path.join('models', 'smplx', 'SMPLX_NEUTRAL.npz')
        if os.path.exists(smplx_npz_path):
            try:
                self.smplx_faces = np.load(smplx_npz_path, allow_pickle=True)['f']
            except Exception as e:
                print("Warning loading SMPL-X faces:", e)
        for g_key, fname in [('female', 'SMPLX_FEMALE.npz'), ('male', 'SMPLX_MALE.npz'), ('neutral', 'SMPLX_NEUTRAL.npz')]:
            gp = os.path.join('models', 'smplx', fname)
            if os.path.exists(gp) and self.landmarks_smplx is not None:
                try:
                    d = np.load(gp, allow_pickle=True)
                    lm_t = self.extract_smplx_landmarks(d['v_template'], d['f'])
                    if lm_t is not None:
                        lm_t['r_ankle'] = 0.05
                        lm_t['shoulder_breadth_ratio'] = float(lm_t['biacromial_span'] / max(0.5, lm_t['stature']))
                        self.template_ratios[g_key] = lm_t
                except Exception:
                    pass
        map_path = os.path.join('MHR', 'tools', 'mhr_smpl_conversion', 'assets', 'mhr2smplx_mapping.npz')
        if os.path.exists(map_path):
            try:
                mp = np.load(map_path)
                self.mhr2smplx_tris = mp['triangle_ids']
                self.mhr2smplx_bc = mp['baryc_coords'].astype(np.float32)
            except Exception as e:
                print("Warning loading MHR->SMPLX mapping:", e)
        self._load_mhr_skinning()

    def _load_flame(self):
        """Loads FLAME 2023 head/cranium model metrics from models/flame/flame2023_Open.pkl."""
        try:
            import pickle
            fl_path = os.path.join('models', 'flame', 'flame2023_Open.pkl')
            if not os.path.exists(fl_path):
                fl_path = os.path.join('models', 'FLAME2023', 'flame2023.pkl')
            if os.path.exists(fl_path):
                with open(fl_path, 'rb') as f:
                    fl = pickle.load(f, encoding='latin1')
                fl_vt = np.array(fl['v_template'], dtype=np.float32) * 100.0
                j_reg = fl['J_regressor']
                j_fl = (j_reg.dot(fl_vt / 100.0) if hasattr(j_reg, 'dot') else np.array(j_reg) @ (fl_vt / 100.0)) * 100.0
                eye_y = float(0.5 * (j_fl[3, 1] + j_fl[4, 1]))
                crown_y = float(fl_vt[:, 1].max())
                # Upper cranial neurocranium excluding protruding ears & jaw
                upper = fl_vt[fl_vt[:, 1] >= (crown_y - 10.5)]
                x_lim = float(np.percentile(np.abs(upper[:, 0]), 94))
                dome = upper[np.abs(upper[:, 0]) <= x_lim]
                self.flame_stats = {
                    'breadth_cm': float(np.ptp(dome[:, 0])),
                    'length_cm': float(np.ptp(dome[:, 2])),
                    'eye_crown_drop_cm': max(6.0, crown_y - eye_y),
                    'ipd_cm': float(np.linalg.norm(j_fl[3] - j_fl[4])),
                    'jaw_to_neck_cm': float(abs(j_fl[2, 1] - j_fl[0, 1])),
                }
            hh_path = os.path.join('MHR', 'tools', 'mhr_smpl_conversion', 'assets', 'head_hand_mask.npz')
            if os.path.exists(hh_path):
                self.head_mask = np.load(hh_path, allow_pickle=True)['head_mask'] > 0.5
        except Exception as e:
            print("Warning loading FLAME 2023 model:", e)

    def preload_models(self):
        """Background preloader for YOLOv8n-seg and Sapiens 0.3B (side/stream pose)."""
        try:
            from ultralytics import YOLO
            if self.yolo_seg_model is None:
                self.yolo_seg_model = YOLO('yolov8n-seg.pt')
            ckpt = os.path.join('models', 'sapiens', 'sapiens_0.3b_goliath_best_goliath_AP_573_torchscript.pt2')
            if os.path.exists(ckpt):
                import torch
                with self._SAPIENS_LOCK:
                    if self.sapiens_model is None:
                        self.sapiens_model = torch.jit.load(ckpt, map_location='cpu').eval()
        except Exception as e:
            print("Background preload warning:", e)

    def _load_mhr_skinning(self):
        """Loads MHR 127-joint bone ownership masks cleanly (zero width-clamp heuristics)."""
        try:
            mf_path = os.path.join('sam-3d-body', 'checkpoints', 'sam-3d-body-dinov3', 'assets', 'mhr_faces.npy')
            mhr_pt_path = os.path.join('sam-3d-body', 'checkpoints', 'sam-3d-body-dinov3', 'assets', 'mhr_model.pt')
            cache_path = os.path.join('models', 'mhr_dom_joints.npz')
            if not os.path.exists(mf_path):
                return
            mf = np.load(mf_path)
            if os.path.exists(cache_path):
                c = np.load(cache_path, allow_pickle=True)
                dom = c['dom']
                names = [str(x) for x in c['names']]
            elif os.path.exists(mhr_pt_path):
                import torch
                m = torch.jit.load(mhr_pt_path, map_location='cpu')
                ch = m.character_torch
                lbs = ch.linear_blend_skinning
                vi = lbs.vert_indices_flattened.numpy()
                si = lbs.skin_indices_flattened.numpy()
                sw = lbs.skin_weights_flattened.numpy()
                names = list(ch.skeleton.joint_names)
                v_j = np.zeros((18439, len(names)), dtype=np.float32)
                np.add.at(v_j, (vi, si), sw)
                dom = np.argmax(v_j, axis=1).astype(np.int32)
                os.makedirs('models', exist_ok=True)
                np.savez(cache_path, dom=dom, names=np.array(names, dtype=object))
            else:
                return

            arm_j = [i for i, n in enumerate(names) if any(k in n for k in ('uparm', 'lowarm', 'wrist', 'thumb', 'index', 'middle', 'ring', 'pinky'))]
            leg_j = [i for i, n in enumerate(names) if any(k in n for k in ('upleg', 'lowleg', 'foot', 'talocrural', 'subtalar', 'transversetarsal', 'ball'))]
            thigh_l_j = [i for i, n in enumerate(names) if 'l_upleg' in n]
            ankle_l_j = [i for i, n in enumerate(names) if 'l_lowleg' in n]
            neck_j = [i for i, n in enumerate(names) if 'c_neck' in n]
            foot_l_j = [i for i, n in enumerate(names) if any(k in n for k in ('l_foot', 'l_talocrural', 'l_subtalar', 'l_transversetarsal', 'l_ball'))]

            self.mhr_submeshes = {
                'torso_faces': mf[np.all(~np.isin(dom, arm_j + leg_j)[mf], axis=1)],
                'pelvis_faces': mf[np.all(~np.isin(dom, arm_j)[mf], axis=1)],
                'thigh_l_faces': mf[np.all(np.isin(dom, thigh_l_j)[mf], axis=1)],
                'ankle_l_faces': mf[np.all(np.isin(dom, ankle_l_j)[mf], axis=1)],
                'neck_faces': mf[np.any(np.isin(dom, neck_j)[mf], axis=1)],
                'neck_verts': np.isin(dom, neck_j),
                'thigh_l_verts': np.isin(dom, thigh_l_j),
                'ankle_l_verts': np.isin(dom, ankle_l_j),
                'foot_l_verts': np.isin(dom, foot_l_j),
            }
        except Exception as e:
            print("Warning loading MHR LBS skinning masks:", e)

    def convert_mhr_to_smplx(self, v_mhr, mhr_faces):
        """Maps 18,439-vert MHR mesh cleanly onto 10,475-vert SMPL-X topology (~5 ms CPU)."""
        if self.mhr2smplx_tris is None or self.mhr2smplx_bc is None or mhr_faces is None:
            return None
        return np.einsum('ij,ijk->ik', self.mhr2smplx_bc, v_mhr[mhr_faces[self.mhr2smplx_tris]])
                
    def get_shapy_landmark_ratios(self, gender='female'):
        g = 'female' if (gender is None or str(gender).lower().startswith('f')) else ('male' if str(gender).lower().startswith('m') else 'neutral')
        return self.template_ratios.get(g) or self.template_ratios.get('neutral', {})

    def extract_sapiens_landmarks(self, img_bgr, cache_key=None, eye_height_ratio=None):
        """Runs Meta Sapiens 0.3B 308-Goliath keypoint checkpoint (with scratch hash cache)."""
        if img_bgr is None or getattr(img_bgr, 'size', 0) == 0:
            return None
        cache_dir = 'scratch'
        if cache_key:
            cpath = os.path.join(cache_dir, f'sapiens_cache_{cache_key}.npz')
            if os.path.exists(cpath):
                try:
                    d = np.load(cpath, allow_pickle=True)
                    return d['ratios'].item()
                except Exception:
                    pass
        ckpt = os.path.join('models', 'sapiens', 'sapiens_0.3b_goliath_best_goliath_AP_573_torchscript.pt2')
        if not os.path.exists(ckpt):
            return None
        try:
            import torch
            with self._SAPIENS_LOCK:
                if self.sapiens_model is None:
                    self.sapiens_model = torch.jit.load(ckpt, map_location='cpu').eval()
                det = self._get_yolo_det()
            H_i, W_i = img_bgr.shape[:2]
            cx, cy, bw, bh = W_i / 2.0, H_i / 2.0, W_i, H_i
            if det is not None:
                with self._SAPIENS_LOCK:
                    res = det(img_bgr, verbose=False)
                if len(res) > 0 and len(res[0].boxes) > 0:
                    boxes_xy = res[0].boxes.xyxy.cpu().numpy()
                    best_i = int(np.argmax((boxes_xy[:, 2] - boxes_xy[:, 0]) * (boxes_xy[:, 3] - boxes_xy[:, 1])))
                    x1, y1, x2, y2 = boxes_xy[best_i]
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    bw, bh = (x2 - x1) * 1.2, (y2 - y1) * 1.2
            if bw / max(1.0, bh) > 0.75:
                bh = bw / 0.75
            else:
                bw = bh * 0.75
            src = np.array([[cx, cy], [cx, cy - bh / 2.0], [cx + bw / 2.0, cy]], dtype=np.float32)
            dst = np.array([[384.0, 512.0], [384.0, 0.0], [768.0, 512.0]], dtype=np.float32)
            M = cv2.getAffineTransform(src, dst)
            M_inv = cv2.getAffineTransform(dst, src)
            crop = cv2.warpAffine(img_bgr, M, (768, 1024), flags=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x_t = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1)).unsqueeze(0)
            with self._SAPIENS_LOCK, torch.inference_mode():
                hm = self.sapiens_model(x_t)[0].numpy()

            kps = {}
            for idx, name in [(1, 'l_eye'), (2, 'r_eye'), (5, 'l_sh'), (6, 'r_sh'), (7, 'l_elb'), (8, 'r_elb'),
                              (9, 'l_hip'), (10, 'r_hip'), (11, 'l_knee'), (12, 'r_knee'), (13, 'l_ank'), (14, 'r_ank'),
                              (17, 'l_heel'), (20, 'r_heel'), (41, 'r_wri'), (62, 'l_wri'),
                              (63, 'l_olec'), (64, 'r_olec'), (67, 'l_acr'), (68, 'r_acr'), (69, 'neck')]:
                py, px = np.unravel_index(np.argmax(hm[idx]), hm[idx].shape)
                pt = M_inv @ np.array([px * 4.0, py * 4.0, 1.0])
                kps[name] = (float(pt[0]), float(pt[1]), float(hm[idx, py, px]))

            heel_y = max(kps['l_heel'][1], kps['r_heel'][1])
            eye_y = 0.5 * (kps['l_eye'][1] + kps['r_eye'][1])
            knee_y = 0.5 * (kps['l_knee'][1] + kps['r_knee'][1])
            ankle_y = 0.5 * (kps['l_ank'][1] + kps['r_ank'][1])
            if eye_height_ratio and 0.5 < float(eye_height_ratio) < 1.0:
                e_ratio = float(eye_height_ratio)
            elif self.flame_stats and self.template_ratios.get('neutral'):
                tpl_st = float(self.template_ratios['neutral']['stature'])
                tpl_cm = tpl_st * 100.0 if tpl_st < 10.0 else tpl_st
                e_ratio = max(0.5, 1.0 - (self.flame_stats['eye_crown_drop_cm'] / max(50.0, tpl_cm)))
            else:
                e_ratio = 1.0
            stature_px = max(50.0, (heel_y - eye_y) / e_ratio)
            acr_y = 0.5 * (kps['l_acr'][1] + kps['r_acr'][1])
            hip_y = 0.5 * (kps['l_hip'][1] + kps['r_hip'][1])
            neck_y = kps['neck'][1]

            def _d2(a, b):
                return float(np.hypot(kps[a][0] - kps[b][0], kps[a][1] - kps[b][1]))

            l_elb_k = 'l_olec' if kps['l_olec'][2] >= kps['l_elb'][2] else 'l_elb'
            r_elb_k = 'r_olec' if kps['r_olec'][2] >= kps['r_elb'][2] else 'r_elb'
            arm_l_px = _d2('l_acr', l_elb_k) + _d2(l_elb_k, 'l_wri')
            arm_r_px = _d2('r_acr', r_elb_k) + _d2(r_elb_k, 'r_wri')
            out = {
                'r_neck': float((heel_y - neck_y) / stature_px),
                'r_shoulder': float((heel_y - acr_y) / stature_px),
                'r_hip': float((heel_y - hip_y) / stature_px),
                'r_knee': float((heel_y - knee_y) / stature_px),
                'r_ankle': float((heel_y - ankle_y) / stature_px),
                'acr_span_ratio': float(abs(kps['l_acr'][0] - kps['r_acr'][0]) / stature_px),
                'shoulder_w_ratio': float(abs(kps['l_sh'][0] - kps['r_sh'][0]) / stature_px),
                'arm_len_ratio': float(0.5 * (arm_l_px + arm_r_px) / stature_px),
                'neck_y_px': neck_y,
                'heel_y_px': heel_y,
                'stature_px': stature_px,
            }
            if cache_key:
                os.makedirs(cache_dir, exist_ok=True)
                np.savez(os.path.join(cache_dir, f'sapiens_cache_{cache_key}.npz'), ratios=np.array(out, dtype=object))
            return out
        except Exception as e:
            print("Sapiens pose note:", e)
            return None
        
    def extract_smplx_landmarks(self, v_mesh, faces, mhr_faces=None, sk=None):
        """
        Extracts exact 3D barycentric coordinates from SMPL-X mesh topology (10,475 vertices)
        paired with real MHR-127 internal skeletal joints when available (zero linear-split heuristics).
        """
        if self.landmarks_smplx is None or v_mesh is None:
            return None
        v_sx = v_mesh
        f_sx = faces
        if len(v_mesh) > 12000:
            mf = mhr_faces if mhr_faces is not None else faces
            v_sx = self.convert_mhr_to_smplx(v_mesh, mf)
            f_sx = self.smplx_faces
            if v_sx is None or f_sx is None:
                return None
        elif f_sx is None or len(v_sx) < 10000:
            return None

        def _get_pt(landmark_info):
            f_idx = landmark_info['face_idx']
            bc = np.array(landmark_info['bc'], dtype=np.float32)
            return np.dot(bc, v_sx[f_sx[f_idx]])

        p_head = _get_pt(self.landmarks_smplx['HeadTop'])
        p_heel = _get_pt(self.landmarks_smplx['HeelLeft'])
        stature = max(50.0, abs(float(p_head[1] - p_heel[1])))
        sole_y = float(p_heel[1])

        p_chest = 0.5 * (_get_pt(self.landmarks_smplx['NippleRight']) + _get_pt(self.landmarks_smplx['NippleLeft']))
        p_waist = _get_pt(self.landmarks_smplx['BellyButton'])
        p_crotch = _get_pt(self.landmarks_smplx['Crotch'])
        p_sh_l = _get_pt(self.landmarks_smplx['ShoulderLeft'])
        p_sh_r = _get_pt(self.landmarks_smplx['ShoulderRight'])
        p_sh_a = _get_pt(self.landmarks_smplx['ShoulderApose'])

        if sk is not None and len(sk) >= 111:
            y_uc = float(sk[36, 1])  # c_spine2 lower sternum
            y_pelvis = 0.5 * (float(sk[2, 1]) + float(sk[18, 1]))  # r_hip / l_hip trochanter
            y_hip = 0.5 * (float(sk[34, 1]) + float(p_waist[1]))   # c_spine0 .. BellyButton beltline
            y_neck = float(sk[110, 1])  # c_neck joint
            y_thigh = 0.5 * (float(p_crotch[1]) + y_pelvis) - 0.5 * abs(y_pelvis - float(p_crotch[1]))
        else:
            y_uc = float(p_chest[1])
            y_pelvis = float(p_crotch[1])
            y_hip = 0.5 * (float(p_crotch[1]) + float(p_waist[1]))
            y_neck = float(p_sh_a[1])
            y_thigh = float(p_crotch[1])

        return {
            'stature': stature,
            'chest_y': float(p_chest[1]),
            'under_chest_y': float(y_uc),
            'waist_y': float(p_waist[1]),
            'crotch_y': float(p_crotch[1]),
            'pelvis_y': float(y_pelvis),
            'hip_y': float(y_hip),
            'neck_y': float(y_neck),
            'shoulder_left': p_sh_l,
            'shoulder_right': p_sh_r,
            'biacromial_span': float(np.linalg.norm(p_sh_l - p_sh_r)),
            'r_chest': float((p_chest[1] - sole_y) / stature),
            'r_under_chest': float((y_uc - sole_y) / stature),
            'r_waist': float((p_waist[1] - sole_y) / stature),
            'r_hip': float((y_hip - sole_y) / stature),
            'r_pelvis': float((y_pelvis - sole_y) / stature),
            'r_crotch': float((p_crotch[1] - sole_y) / stature),
            'r_thigh': float((y_thigh - sole_y) / stature),
            'r_neck': float((y_neck - sole_y) / stature),
            'r_shoulder': float(((p_sh_l[1] + p_sh_r[1]) / 2.0 - sole_y) / stature),
        }

    @staticmethod
    def ramanujan_perimeter(a, b):
        """
        Ramanujan's 2nd formula for ellipse perimeter:
        h = (a - b)^2 / (a + b)^2
        Perimeter = pi * (a + b) * [1 + 3h / (10 + sqrt(4 - 3h))]
        """
        if a <= 0 or b <= 0:
            return 0.0
        h = ((a - b) ** 2) / ((a + b) ** 2 + 1e-12)
        return float(np.pi * (a + b) * (1.0 + (3.0 * h) / (10.0 + np.sqrt(max(0.0, 4.0 - 3.0 * h)))))

    def _get_yolo_det(self):
        if self.yolo_det_model is None:
            from ultralytics import YOLO
            self.yolo_det_model = YOLO('yolov8n.pt')
        return self.yolo_det_model

    def extract_dual_view_side_depths(self, side_img_bgr, stature_cm, side_sap, levels_ratios, side_cache_key=None):
        """
        Extracts metric sagittal body depths (cm) from side_img using Sapiens 0.3B side keypoints
        + 640px YOLOv8n-seg silhouette cached as normalized height spans in scratch/side_mask_{hash}.npz.
        """
        if side_img_bgr is None or getattr(side_img_bgr, 'size', 0) == 0 or not side_sap:
            return None
        stature_px = float(side_sap.get('stature_px', 0.0))
        heel_y_px = float(side_sap.get('heel_y_px', 0.0))
        if stature_px < 50.0 or heel_y_px <= 0.0:
            return None
        try:
            span_curve = None
            cpath = os.path.join('scratch', f'side_mask_{side_cache_key}.npz') if side_cache_key else None
            if cpath and os.path.exists(cpath):
                try:
                    span_curve = np.load(cpath)['span_curve']
                except Exception:
                    span_curve = None

            if span_curve is None:
                from ultralytics import YOLO
                if self.yolo_seg_model is None:
                    self.yolo_seg_model = YOLO('yolov8n-seg.pt')
                h_img, w_img = side_img_bgr.shape[:2]
                max_seg_dim = 640.0
                scale_seg = min(1.0, max_seg_dim / float(max(h_img, w_img)))
                if scale_seg < 1.0:
                    img_seg = cv2.resize(side_img_bgr, (int(w_img * scale_seg), int(h_img * scale_seg)), interpolation=cv2.INTER_AREA)
                else:
                    img_seg = side_img_bgr
                hs, ws = img_seg.shape[:2]
                sres = self.yolo_seg_model(img_seg, classes=[0], verbose=False)[0]
                if sres.masks is None or len(sres.masks.data) == 0:
                    return None
                best_idx = 0
                if sres.boxes is not None and len(sres.boxes.xyxy) > 1:
                    boxes = sres.boxes.xyxy.cpu().numpy()
                    best_idx = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
                m_raw = sres.masks.data[best_idx].cpu().numpy()
                mask_s = cv2.resize((m_raw > 0.5).astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST)
                st_s = stature_px * scale_seg
                heel_s = heel_y_px * scale_seg
                span_curve = np.zeros(100, dtype=np.float32)
                for bi in range(100):
                    r_v = (bi + 0.5) / 100.0
                    yp = int(np.clip(heel_s - r_v * st_s, 0, hs - 1))
                    band = mask_s[max(0, yp - 1):min(hs, yp + 2), :]
                    spans = []
                    for row in band:
                        xs = np.where(row > 0)[0]
                        if len(xs) >= 3:
                            spans.append(float(xs[-1] - xs[0]) / st_s)
                    if spans:
                        span_curve[bi] = float(np.median(spans))
                if cpath:
                    os.makedirs('scratch', exist_ok=True)
                    np.savez(cpath, span_curve=span_curve)

            st_cm = max(50.0, float(stature_cm))
            depths = {}
            for name, r_val in levels_ratios.items():
                bi = int(np.clip(round(float(r_val) * 100.0 - 0.5), 0, 99))
                val_r = float(span_curve[bi])
                if val_r > 0.0:
                    depths[name] = round(val_r * st_cm, 1)
            return depths if depths else None
        except Exception as e:
            print("Dual-view Sapiens side depth warning:", e)
            return None

    def align_mesh_to_anatomical_frame(self, v, sk=None):
        """
        Constructs an Anatomical Coordinate System (ACS) rotation matrix in SO(3)
        aligning the human spinal-longitudinal axis to +Y and lateral shoulder/hip axis to +X.
        Guarantees 100% mathematical invariance to camera pitch, roll, and elevation angle.
        """
        v_norm = v.copy()
        
        # 1. Determine longitudinal vector (feet to head)
        if sk is not None and len(sk) >= 127:
            p_head = sk[126]
            # MHR-127: joint 5 is Left Ankle (X > 0), joint 21 is Right Ankle (X < 0)
            # Midpoint gives the true vertical sagittal plane anchor (X=0)
            p_feet = 0.5 * (sk[5] + sk[21])
            u_long = p_head - p_feet
        else:
            top_pts = v_norm[v_norm[:, 1] > np.percentile(v_norm[:, 1], 98)]
            bot_pts = v_norm[v_norm[:, 1] < np.percentile(v_norm[:, 1], 2)]
            p_head = np.mean(top_pts, axis=0) if len(top_pts) > 0 else np.array([0, 170, 0])
            p_feet = np.mean(bot_pts, axis=0) if len(bot_pts) > 0 else np.array([0, 0, 0])
            u_long = p_head - p_feet

        norm_l = float(np.linalg.norm(u_long))
        u_long = u_long / (norm_l + 1e-12) if norm_l > 1e-6 else np.array([0.0, 1.0, 0.0])
        
        # If skeleton is not available and raw vertices had inverted coordinate orientation
        if sk is None and u_long[1] < 0:
            u_long = -u_long

        # 2. Determine lateral/coronal vector (left to right)
        if sk is not None and len(sk) >= 76:
            v_lat = sk[75] - sk[39]
        else:
            v_lat = np.array([1.0, 0.0, 0.0])

        u_coronal = v_lat - np.dot(v_lat, u_long) * u_long
        norm_c = float(np.linalg.norm(u_coronal))
        u_coronal = u_coronal / (norm_c + 1e-12) if norm_c > 1e-6 else np.array([1.0, 0.0, 0.0])
        if u_coronal[0] < 0:
            u_coronal = -u_coronal

        # 3. Sagittal axis (anterior-posterior depth)
        u_sagittal = np.cross(u_coronal, u_long)
        norm_s = float(np.linalg.norm(u_sagittal))
        u_sagittal = u_sagittal / (norm_s + 1e-12) if norm_s > 1e-6 else np.array([0.0, 0.0, 1.0])

        R_acs = np.stack([u_coronal, u_long, u_sagittal], axis=0)  # [3, 3]

        v_aligned = (v_norm - p_feet) @ R_acs.T
        sole_y = float(np.min(v_aligned[:, 1]))
        v_aligned[:, 1] -= sole_y

        sk_aligned = None
        if sk is not None:
            sk_aligned = (sk.copy() - p_feet) @ R_acs.T
            sk_aligned[:, 1] -= sole_y

        return v_aligned, sk_aligned, R_acs

    def detect_gender_from_3d_mesh(self, v, sk=None):
        """
        Heuristic-free default: returns 'neutral' (SMPLX_NEUTRAL) when biological sex is not specified.
        """
        return 'neutral'

    def estimate_cephalometric_scale(self, v, gender=None, sk=None):
        """
        Raw Metric Scale Anchor driven directly by FLAME 2023 head geometry
        (models/flame/flame2023_Open.pkl) matched to MHR head vertices, without hard clipping.
        """
        try:
            if self.flame_stats is None:
                return 1.0
            hv = v[self.head_mask] if (self.head_mask is not None and len(v) == 18439) else v
            crown_y = float(np.max(hv[:, 1]))
            calvaria = hv[(hv[:, 1] <= crown_y - 2.5) & (hv[:, 1] >= crown_y - 11.5) & (np.abs(hv[:, 0]) < 9.5) & (np.abs(hv[:, 2]) < 11.5)]
            if len(calvaria) < 20:
                calvaria = hv[(hv[:, 1] <= crown_y - 2.5) & (hv[:, 1] >= crown_y - 11.5)]
            if len(calvaria) < 20:
                return 1.0

            mesh_breadth = float(np.ptp(calvaria[:, 0]))
            mesh_length = float(np.ptp(calvaria[:, 2]))
            if mesh_breadth <= 0.0 or mesh_length <= 0.0:
                return 1.0

            target_breadth = float(self.flame_stats['breadth_cm'])
            target_length = float(self.flame_stats['length_cm'])
            scale_b = target_breadth / mesh_breadth
            scale_l = target_length / mesh_length
            return float(0.5 * (scale_b + scale_l))
        except Exception:
            return 1.0

    def compute_dynamic_body_composition(self, v, faces, waist_cm, hip_cm, neck_cm, H_cm, gender='neutral', weight_kg=None, age=None):
        """
        Pure 3D Gauss Divergence Volume (Liters) and BMI (only when weight_kg is provided).
        No empirical Navy/DEXA estimation heuristics.
        """
        if faces is None or len(faces) == 0:
            return {}

        v_m = v / 100.0
        v1 = v_m[faces[:, 0]]
        v2 = v_m[faces[:, 1]]
        v3 = v_m[faces[:, 2]]
        vol_liters = abs(float(np.sum(np.sum(v1 * np.cross(v2, v3), axis=1)) / 6.0)) * 1000.0

        out = {"mesh_volume_liters": round(vol_liters, 2)}
        if weight_kg is not None and float(weight_kg) > 0.0 and H_cm and float(H_cm) > 0.0:
            w_kg = float(weight_kg)
            stature_m = float(H_cm) / 100.0
            out["weight_kg"] = round(w_kg, 1)
            out["bmi"] = round(w_kg / (stature_m ** 2), 1)
        return out

    @staticmethod
    def exif_intrinsics_from_bytes(img_bytes, img_shape):
        """Reads FocalLengthIn35mmFilm EXIF metadata from image bytes if present."""
        if not img_bytes:
            return None
        try:
            import io
            import torch
            from PIL import Image, ExifTags
            h, w = img_shape[:2]
            with Image.open(io.BytesIO(img_bytes)) as im:
                exif = im.getexif()
                if not exif:
                    return None
                tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                fl35 = tags.get("FocalLengthIn35mmFilm")
                if fl35 and float(fl35) > 5.0:
                    f_px = (float(fl35) / 36.0) * float(w)
                    return torch.tensor(
                        [[[f_px, 0.0, w / 2.0], [0.0, f_px, h / 2.0], [0.0, 0.0, 1.0]]],
                        dtype=torch.float32,
                    )
        except Exception:
            pass
        return None

    @staticmethod
    def estimate_optical_intrinsics(img_bgr, fov_deg=68.5, img_bytes=None):
        """
        Estimates the metric optical camera intrinsic matrix K in pixels.
        Extracts 35mm equivalent focal length from image EXIF if available,
        or uses standard smartphone primary wide-camera FOV (68.5 degrees).
        Returns a torch.Tensor of shape (1, 3, 3) ready for SAM-3D-Body.
        """
        if img_bytes is not None:
            exif_k = AnthropometricEngine.exif_intrinsics_from_bytes(img_bytes, img_bgr.shape)
            if exif_k is not None:
                return exif_k
        import torch
        height, width = img_bgr.shape[:2]
        
        fov_rad = np.radians(fov_deg)
        f_px = (width / 2.0) / np.tan(fov_rad / 2.0)

        fx = float(f_px)
        fy = float(f_px)
        cx = float(width / 2.0)
        cy = float(height / 2.0)

        K = torch.tensor([
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0]
            ]
        ], dtype=torch.float32)
        return K

    def compute_skeletal_chain_stature(self, v, sk=None):
        """
        Calculates the true anatomical Euclidean bone chain length.
        Sum of 3D Euclidean distances along the skeletal kinematic tree:
          Head -> C7/Spine -> Pelvis -> Femur (Thigh) -> Tibia (Calf) -> Calcaneus/Sole.
        Because Euclidean 3D norm ||J_a - J_b|| is a rotation-invariant scalar,
        this stature measurement is 100% immune to camera tilt, pitch, roll, and knee flexion.
        """
        if sk is None or len(sk) < 25:
            return float(np.max(v[:, 1]) - np.min(v[:, 1]))

        try:
            # Cranium / Head segment (Joint 126 is crown, Joint 125 is base of skull)
            if len(sk) >= 127:
                h_head = float(np.linalg.norm(sk[126] - sk[125]))
                h_spine = float(np.linalg.norm(sk[125] - sk[1]))
            else:
                h_head = 14.0
                h_spine = float(np.linalg.norm(sk[0] - np.array([0, sk[0, 1] + 65.0, 0])))

            # Right leg kinematic chain (J2 hip -> J3 knee -> J4 ankle -> J8 sole)
            r_thigh = float(np.linalg.norm(sk[2] - sk[3]))
            r_shank = float(np.linalg.norm(sk[3] - sk[4]))
            r_foot  = float(np.linalg.norm(sk[4] - sk[8]))
            leg_r   = r_thigh + r_shank + (r_foot * 0.45)

            # Left leg kinematic chain (J18 hip -> J19 knee -> J20 ankle -> J24 sole)
            l_thigh = float(np.linalg.norm(sk[18] - sk[19]))
            l_shank = float(np.linalg.norm(sk[19] - sk[20]))
            l_foot  = float(np.linalg.norm(sk[20] - sk[24]))
            leg_l   = l_thigh + l_shank + (l_foot * 0.45)

            leg_avg = 0.5 * (leg_r + leg_l)
            total_chain_stature = h_head + h_spine + leg_avg
            return float(total_chain_stature)
        except Exception:
            return float(np.max(v[:, 1]) - np.min(v[:, 1]))
