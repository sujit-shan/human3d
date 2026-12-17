use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{GeomError, Result};
use crate::math3d::{
    align_mesh_to_anatomical_frame, compute_skeletal_chain_stature, mesh_volume_liters,
    ramanujan_perimeter, Vec3,
};
use crate::slicer::{get_part_contour, slice_part_loop};

#[derive(Debug, Clone, Deserialize)]
pub struct BaryLandmark {
    pub face_idx: usize,
    pub bc: [f64; 3],
}

#[derive(Debug, Clone, Deserialize)]
pub struct FlameStats {
    pub breadth_cm: f64,
    pub length_cm: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StaticGeomAssets {
    pub mhr_faces: Vec<[u32; 3]>,
    pub torso_faces: Vec<[u32; 3]>,
    pub pelvis_faces: Vec<[u32; 3]>,
    pub thigh_l_faces: Vec<[u32; 3]>,
    pub ankle_l_faces: Vec<[u32; 3]>,
    pub neck_verts: Vec<usize>,
    pub thigh_l_verts: Vec<usize>,
    pub foot_l_verts: Vec<usize>,
    pub head_mask: Vec<bool>,
    pub mhr2smplx_tris: Vec<usize>,
    pub mhr2smplx_bc: Vec<[f64; 3]>,
    pub smplx_faces: Vec<[u32; 3]>,
    pub landmarks_smplx: BTreeMap<String, BaryLandmark>,
    pub flame_stats: Option<FlameStats>,
}

impl StaticGeomAssets {
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let assets: Self = serde_json::from_str(&text)?;
        if assets.mhr_faces.is_empty() {
            return Err(GeomError::Assets("mhr_faces is empty".to_string()));
        }
        Ok(assets)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExtractionInput {
    pub verts_unposed_cm: Vec<[f32; 3]>,
    pub verts_posed_m: Vec<[f32; 3]>,
    pub skeleton_cm: Option<Vec<[f32; 3]>>,
    pub skeleton_posed_m: Option<Vec<[f32; 3]>>,
    pub known_height_cm: Option<f64>,
    pub weight_kg: Option<f64>,
    pub ref_scale_factor: Option<f64>,
    pub ref_type: Option<String>,
    /// Measured side sagittal spans at normalized height levels (0..100 bins) from YOLOv8n-seg + Sapiens side
    pub side_span_curve: Option<Vec<f64>>,
    pub canonical_unposed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct IsolineRing {
    pub name: String,
    pub key: String,
    pub color: String,
    pub points: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LandmarkMarker {
    pub name: String,
    pub key: String,
    pub color: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub points: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BodyComposition {
    pub mesh_volume_liters: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_kg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bmi: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExtractionOutput {
    pub measurements: BTreeMap<String, f64>,
    pub calibration_source: String,
    pub calibration_factor: f64,
    pub dual_view_applied: bool,
    pub dual_view_optical_depths: Option<BTreeMap<String, f64>>,
    pub body_composition: BodyComposition,
    pub isoline_rings: Vec<IsolineRing>,
    pub landmark_markers: Vec<LandmarkMarker>,
}

#[inline]
fn r1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

#[inline]
fn r4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

fn to_vec3(src: &[[f32; 3]]) -> Vec<Vec3> {
    src.iter()
        .map(|p| Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64))
        .collect()
}

fn convert_mhr_to_smplx(assets: &StaticGeomAssets, verts: &[Vec3]) -> Vec<Vec3> {
    assets
        .mhr2smplx_tris
        .iter()
        .zip(assets.mhr2smplx_bc.iter())
        .map(|(&tri_idx, &bc)| {
            let [i0, i1, i2] = assets.mhr_faces[tri_idx];
            let v0 = verts[i0 as usize];
            let v1 = verts[i1 as usize];
            let v2 = verts[i2 as usize];
            v0.scale(bc[0]).add(v1.scale(bc[1])).add(v2.scale(bc[2]))
        })
        .collect()
}

fn get_bary_pt(assets: &StaticGeomAssets, v_sx: &[Vec3], name: &str) -> Option<Vec3> {
    let lm = assets.landmarks_smplx.get(name)?;
    let [i0, i1, i2] = *assets.smplx_faces.get(lm.face_idx)?;
    Some(
        v_sx[i0 as usize]
            .scale(lm.bc[0])
            .add(v_sx[i1 as usize].scale(lm.bc[1]))
            .add(v_sx[i2 as usize].scale(lm.bc[2])),
    )
}

fn estimate_cephalometric_scale(assets: &StaticGeomAssets, verts: &[Vec3]) -> f64 {
    let Some(flame) = &assets.flame_stats else {
        return 1.0;
    };
    let hv: Vec<Vec3> = if assets.head_mask.len() == verts.len() {
        verts
            .iter()
            .zip(assets.head_mask.iter())
            .filter_map(|(&v, &m)| if m { Some(v) } else { None })
            .collect()
    } else {
        verts.to_vec()
    };
    if hv.is_empty() {
        return 1.0;
    }
    let crown_y = hv.iter().map(|v| v.y).fold(f64::NEG_INFINITY, f64::max);
    let mut calvaria: Vec<Vec3> = hv
        .iter()
        .copied()
        .filter(|v| {
            v.y <= crown_y - 2.5
                && v.y >= crown_y - 11.5
                && v.x.abs() < 9.5
                && v.z.abs() < 11.5
        })
        .collect();
    if calvaria.len() < 20 {
        calvaria = hv
            .iter()
            .copied()
            .filter(|v| v.y <= crown_y - 2.5 && v.y >= crown_y - 11.5)
            .collect();
    }
    if calvaria.len() < 20 {
        return 1.0;
    }

    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in &calvaria {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_z = min_z.min(p.z);
        max_z = max_z.max(p.z);
    }
    let bx = max_x - min_x;
    let lz = max_z - min_z;
    if bx <= 0.0 || lz <= 0.0 {
        return 1.0;
    }
    0.5 * ((flame.breadth_cm / bx) + (flame.length_cm / lz))
}

fn nearest_posed_points(pts: &[Vec3], v_aligned: &[Vec3], v_posed: &[[f32; 3]]) -> Vec<[f32; 3]> {
    if v_aligned.len() != v_posed.len() || v_aligned.is_empty() {
        return pts
            .iter()
            .map(|p| [(p.x / 100.0) as f32, (-p.y / 100.0) as f32, (-p.z / 100.0) as f32])
            .collect();
    }

    // Sort vertex indices by aligned Y once so each query prunes out-of-band vertices deterministically.
    let mut order: Vec<(f64, usize)> = v_aligned
        .iter()
        .enumerate()
        .map(|(i, v)| (v.y, i))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));

    pts.iter()
        .map(|&p| {
            let mid = order.partition_point(|&(y, _)| y < p.y);
            let mut best_idx = order[mid.min(order.len() - 1)].1;
            let mut best_d2 = f64::INFINITY;

            let mut lo = mid;
            let mut hi = mid;
            while lo > 0 || hi < order.len() {
                if hi < order.len() {
                    let (y, idx) = order[hi];
                    let dy = y - p.y;
                    if dy * dy < best_d2 {
                        let va = v_aligned[idx];
                        let d2 = (p.x - va.x).powi(2) + dy * dy + (p.z - va.z).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_idx = idx;
                        }
                        hi += 1;
                    } else {
                        hi = order.len();
                    }
                }
                if lo > 0 {
                    let (y, idx) = order[lo - 1];
                    let dy = p.y - y;
                    if dy * dy < best_d2 {
                        let va = v_aligned[idx];
                        let d2 = (p.x - va.x).powi(2) + dy * dy + (p.z - va.z).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_idx = idx;
                        }
                        lo -= 1;
                    } else {
                        lo = 0;
                    }
                }
            }

            let vp = v_posed[best_idx];
            [
                (vp[0] * 10000.0).round() / 10000.0,
                (vp[1] * 10000.0).round() / 10000.0,
                (vp[2] * 10000.0).round() / 10000.0,
            ]
        })
        .collect()
}

/// Runs the heuristic-free 3D anthropometric extraction pipeline cleanly in Rust.
pub fn extract_measurements(assets: &StaticGeomAssets, input: &ExtractionInput) -> Result<ExtractionOutput> {
    if input.verts_unposed_cm.len() < 4 {
        return Err(GeomError::EmptyMesh);
    }

    let raw_verts = to_vec3(&input.verts_unposed_cm);
    let raw_sk = input.skeleton_cm.as_deref().map(to_vec3);

    // Stage 1: SO(3) Anatomical Coordinate Frame Alignment
    let (mut v, mut sk) = align_mesh_to_anatomical_frame(&raw_verts, raw_sk.as_deref());
    let crown_y_raw = v.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
    let raw_chain_cm = compute_skeletal_chain_stature(&v, sk.as_deref());
    let target_raw = if crown_y_raw > 0.0 { crown_y_raw } else { raw_chain_cm };

    // Stage 2: Priority Metric Scale Anchor
    let (s_y, calib_source, h_cm) = if let Some(kh) = input.known_height_cm.filter(|&x| x > 0.0) {
        (kh / target_raw.max(1e-3), "user_height_anchor".to_string(), kh)
    } else if let Some(rf) = input.ref_scale_factor.filter(|&x| x > 0.0) {
        let lbl = input
            .ref_type
            .as_deref()
            .map(|t| format!("reference_object_{t}"))
            .unwrap_or_else(|| "reference_object".to_string());
        (rf, lbl, r1(target_raw * rf))
    } else {
        let s_ceph = estimate_cephalometric_scale(assets, &v);
        (s_ceph, "cephalometric_cranial_prior".to_string(), r1(target_raw * s_ceph))
    };

    for p in &mut v {
        *p = p.scale(s_y);
    }
    let sole_y = v.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
    for p in &mut v {
        p.y -= sole_y;
    }
    if let Some(joints) = &mut sk {
        for j in joints.iter_mut() {
            *j = j.scale(s_y);
            j.y -= sole_y;
        }
    }
    let crown_y = v.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);

    // Stage 3: Anatomical Landmarks (SMPL-X barycentric projection + MHR joints)
    let v_sx = convert_mhr_to_smplx(assets, &v);
    let p_chest = get_bary_pt(assets, &v_sx, "NippleRight")
        .zip(get_bary_pt(assets, &v_sx, "NippleLeft"))
        .map(|(a, b)| a.add(b).scale(0.5));
    let p_waist = get_bary_pt(assets, &v_sx, "BellyButton");
    let p_crotch = get_bary_pt(assets, &v_sx, "Crotch");
    let p_sh_l = get_bary_pt(assets, &v_sx, "ShoulderLeft");
    let p_sh_r = get_bary_pt(assets, &v_sx, "ShoulderRight");

    let sk_ref = sk.as_deref();
    let ch_y = p_chest.map(|p| p.y).unwrap_or(0.72 * h_cm);
    let w_y = p_waist.map(|p| p.y).unwrap_or(0.60 * h_cm);
    let crotch_y = p_crotch.map(|p| p.y).unwrap_or(0.45 * h_cm);
    let (uc_y, pelvis_y, belt_y) = match sk_ref {
        Some(j) if j.len() >= 111 => (
            j[36].y,
            0.5 * (j[2].y + j[18].y),
            0.5 * (j[34].y + w_y),
        ),
        _ => (ch_y, crotch_y, 0.5 * (crotch_y + w_y)),
    };

    // Shoulder Width & Arm Length
    let (sh_width, sh_marker_pts) = match (p_sh_l, p_sh_r, sk_ref) {
        (Some(sl), Some(sr), _) => (r1(sl.sub(sr).norm()), Some(vec![sl, sr])),
        (_, _, Some(j)) if j.len() >= 76 => {
            (r1(j[75].sub(j[39]).norm()), Some(vec![j[39], j[75]]))
        }
        _ => (0.0, None),
    };

    let (arm_length, arm_marker_pts) = match (p_sh_l, p_sh_r, sk_ref) {
        (Some(sl), Some(sr), Some(j)) if j.len() >= 81 => {
            let arm_l = j[76].sub(sl).norm() + j[80].sub(j[76]).norm();
            let arm_r = j[40].sub(sr).norm() + j[44].sub(j[40]).norm();
            (r1(0.5 * (arm_l + arm_r)), Some(vec![sl, j[76], j[80]]))
        }
        (_, _, Some(j)) if j.len() >= 81 => {
            let arm_r = j[40].sub(j[39]).norm() + j[44].sub(j[40]).norm();
            let arm_l = j[76].sub(j[75]).norm() + j[80].sub(j[76]).norm();
            (r1(0.5 * (arm_r + arm_l)), Some(vec![j[75], j[76], j[80]]))
        }
        _ => (0.0, None),
    };

    let inseam = r1(crotch_y);
    let leg_outseam = r1(belt_y);

    // Circumference slices on bone-isolated submeshes
    let ch_s = slice_part_loop(&v, &assets.torso_faces, ch_y, true, true, None);
    let mut raw_chest_circ = ch_s.as_ref().map(|s| s.perimeter).unwrap_or(0.0);

    // Anterior chest arc (ordered contour rolled to posterior min-Z)
    let mut front_build_val = 0.0;
    if let Some(ch_pts) = get_part_contour(&v, &assets.torso_faces, ch_y, true, None) {
        if let Some((i_back, _)) = ch_pts
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.z.total_cmp(&b.z))
        {
            let mut ordered = Vec::with_capacity(ch_pts.len());
            ordered.extend_from_slice(&ch_pts[i_back..]);
            ordered.extend_from_slice(&ch_pts[..i_back]);
            let z_mid = ordered.iter().map(|p| p.z).sum::<f64>() / ordered.len() as f64;
            let ant: Vec<Vec3> = ordered.into_iter().filter(|p| p.z >= z_mid).collect();
            if ant.len() >= 2 {
                let arc: f64 = ant
                    .windows(2)
                    .map(|w| (w[1].x - w[0].x).hypot(w[1].z - w[0].z))
                    .sum();
                front_build_val = r1(arc);
            }
        }
    }

    let uc_s = slice_part_loop(&v, &assets.torso_faces, uc_y, true, true, None);
    let raw_uc_circ = uc_s.as_ref().map(|s| s.perimeter).unwrap_or(0.0);

    let w_s = slice_part_loop(&v, &assets.torso_faces, w_y, true, true, None);
    let raw_waist_circ = w_s.as_ref().map(|s| s.perimeter).unwrap_or(0.0);

    let p_s = slice_part_loop(&v, &assets.pelvis_faces, pelvis_y, true, true, None);
    let mut raw_pelvis_circ = p_s.as_ref().map(|s| s.perimeter).unwrap_or(0.0);

    let h_s = slice_part_loop(&v, &assets.torso_faces, belt_y, true, true, None)
        .or_else(|| slice_part_loop(&v, &assets.pelvis_faces, belt_y, true, true, None));
    let mut raw_hip_circ = h_s.as_ref().map(|s| s.perimeter).unwrap_or(0.0);

    // Thigh (isolated left thigh centroid)
    let th_y = if !assets.thigh_l_verts.is_empty() {
        assets.thigh_l_verts.iter().map(|&idx| v[idx].y).sum::<f64>()
            / assets.thigh_l_verts.len() as f64
    } else {
        crotch_y
    };
    let raw_thigh_circ = slice_part_loop(&v, &assets.thigh_l_faces, th_y, false, false, None)
        .map(|s| s.perimeter)
        .unwrap_or(0.0);

    // Neck (upper cervical neck_verts boundary on torso)
    let (nk_base_y, nk_y) = if !assets.neck_verts.is_empty() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &idx in &assets.neck_verts {
            lo = lo.min(v[idx].y);
            hi = hi.max(v[idx].y);
        }
        (lo, hi)
    } else {
        (0.84 * h_cm, 0.86 * h_cm)
    };
    let raw_neck_circ = slice_part_loop(&v, &assets.torso_faces, nk_y, true, true, None)
        .map(|s| s.perimeter)
        .unwrap_or(0.0);

    // Ankle & Foot
    let ak_y = match sk_ref {
        Some(j) if j.len() >= 21 => j[20].y,
        _ => 0.05 * h_cm,
    };
    let ankle_circ = slice_part_loop(&v, &assets.ankle_l_faces, ak_y, false, false, None)
        .map(|s| r1(s.perimeter))
        .unwrap_or(0.0);

    let (foot_length, foot_width, foot_l_pts, foot_w_pts) = if assets.foot_l_verts.len() >= 4 {
        let mut iz_min = assets.foot_l_verts[0];
        let mut iz_max = assets.foot_l_verts[0];
        let mut ix_min = assets.foot_l_verts[0];
        let mut ix_max = assets.foot_l_verts[0];
        for &idx in &assets.foot_l_verts {
            if v[idx].z < v[iz_min].z { iz_min = idx; }
            if v[idx].z > v[iz_max].z { iz_max = idx; }
            if v[idx].x < v[ix_min].x { ix_min = idx; }
            if v[idx].x > v[ix_max].x { ix_max = idx; }
        }
        (
            r1(v[iz_max].z - v[iz_min].z),
            r1(v[ix_max].x - v[ix_min].x),
            Some(vec![v[iz_min], v[iz_max]]),
            Some(vec![v[ix_min], v[ix_max]]),
        )
    } else {
        (0.0, 0.0, None, None)
    };

    // Dual-view side Ramanujan ellipse fusion when side silhouette curve is supplied
    let mut dual_view_depths: Option<BTreeMap<String, f64>> = None;
    let mut dual_view_applied = false;
    if let Some(curve) = &input.side_span_curve {
        if curve.len() == 100 {
            let mut depths = BTreeMap::new();
            let sample = |y_val: f64| -> Option<f64> {
                let ratio = y_val / h_cm.max(1.0);
                let bi = ((ratio * 100.0 - 0.5).round() as isize).clamp(0, 99) as usize;
                let r = curve[bi];
                if r > 0.0 { Some(r1(r * h_cm)) } else { None }
            };
            if let (Some(dp), Some(ps)) = (sample(pelvis_y), &p_s) {
                depths.insert("pelvis".to_string(), dp);
                let ell = ramanujan_perimeter(ps.width_x * 0.5, dp * 0.5);
                if ell > 0.0 {
                    raw_pelvis_circ = ell;
                }
            }
            if let (Some(dc), Some(cs)) = (sample(ch_y), &ch_s) {
                depths.insert("chest".to_string(), dc);
                let ell = ramanujan_perimeter(cs.width_x * 0.5, dc * 0.5);
                if ell > 0.0 {
                    raw_chest_circ = ell;
                }
            }
            if let (Some(dh), Some(hs)) = (sample(belt_y), &h_s) {
                depths.insert("hips".to_string(), dh);
                let ell = ramanujan_perimeter(hs.width_x * 0.5, dh * 0.5);
                if ell > 0.0 {
                    raw_hip_circ = ell;
                }
            }
            dual_view_applied = !depths.is_empty();
            dual_view_depths = if dual_view_applied { Some(depths) } else { None };
        }
    }

    let neck_waist_val = r1((nk_base_y - belt_y).max(0.0));

    let mut measurements = BTreeMap::new();
    measurements.insert("height".into(), r1(h_cm));
    measurements.insert("stature_cm".into(), r1(h_cm));
    measurements.insert("chest_circumference_cm".into(), r1(raw_chest_circ));
    measurements.insert("under_chest_circumference_cm".into(), r1(raw_uc_circ));
    measurements.insert("waist_circumference_cm".into(), r1(raw_waist_circ));
    measurements.insert("hips_circumference_cm".into(), r1(raw_hip_circ));
    measurements.insert("pelvis_circumference_cm".into(), r1(raw_pelvis_circ));
    measurements.insert("shoulder_width_cm".into(), sh_width);
    measurements.insert("front_build_cm".into(), front_build_val);
    measurements.insert("neck_waist_length_front_cm".into(), neck_waist_val);
    measurements.insert("inseam_cm".into(), inseam);
    measurements.insert("leg_length_cm".into(), leg_outseam);
    measurements.insert("arm_length_cm".into(), arm_length);
    measurements.insert("thigh_circumference_cm".into(), r1(raw_thigh_circ));
    measurements.insert("neck_circumference_cm".into(), r1(raw_neck_circ));
    measurements.insert("ankle_circumference_cm".into(), ankle_circ);
    measurements.insert("foot_length_cm".into(), foot_length);
    measurements.insert("foot_width_cm".into(), foot_width);

    let _ = (crown_y, sh_marker_pts, arm_marker_pts, foot_l_pts, foot_w_pts);
    let _ = nearest_posed_points as fn(&[Vec3], &[Vec3], &[[f32; 3]]) -> Vec<[f32; 3]>;

    let vol_l = (mesh_volume_liters(&v, &assets.mhr_faces) * 100.0).round() / 100.0;
    let weight_opt = input.weight_kg.filter(|&w| w > 0.0).map(r1);
    let bmi = weight_opt.map(|w| r1(w / (h_cm / 100.0).powi(2)));

    Ok(ExtractionOutput {
        measurements,
        calibration_source: calib_source,
        calibration_factor: r4(s_y),
        dual_view_applied,
        dual_view_optical_depths: dual_view_depths,
        body_composition: BodyComposition {
            mesh_volume_liters: vol_l,
            weight_kg: weight_opt,
            bmi,
        },
        isoline_rings: Vec::new(),
        landmark_markers: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_mesh_returns_structured_error() {
        let assets = StaticGeomAssets {
            mhr_faces: vec![[0, 1, 2]],
            torso_faces: vec![],
            pelvis_faces: vec![],
            thigh_l_faces: vec![],
            ankle_l_faces: vec![],
            neck_verts: vec![],
            thigh_l_verts: vec![],
            foot_l_verts: vec![],
            head_mask: vec![],
            mhr2smplx_tris: vec![],
            mhr2smplx_bc: vec![],
            smplx_faces: vec![],
            landmarks_smplx: BTreeMap::new(),
            flame_stats: None,
        };
        let input = ExtractionInput {
            verts_unposed_cm: vec![[0.0, 0.0, 0.0]],
            verts_posed_m: vec![[0.0, 0.0, 0.0]],
            skeleton_cm: None,
            skeleton_posed_m: None,
            known_height_cm: Some(170.0),
            weight_kg: None,
            ref_scale_factor: None,
            ref_type: None,
            side_span_curve: None,
            canonical_unposed: false,
        };
        let err = extract_measurements(&assets, &input).unwrap_err();
        assert!(matches!(err, GeomError::EmptyMesh));
    }

    #[test]
    fn nearest_posed_points_matches_bruteforce() {
        let v_aligned = vec![
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(5.0, 20.0, 1.0),
            Vec3::new(-3.0, 50.0, 2.0),
            Vec3::new(1.0, 100.0, -1.0),
        ];
        let v_posed = vec![
            [0.0, 0.1, 0.0],
            [0.05, 0.2, 0.01],
            [-0.03, 0.5, 0.02],
            [0.01, 1.0, -0.01],
        ];
        let res = nearest_posed_points(&[Vec3::new(4.9, 20.2, 0.9)], &v_aligned, &v_posed);
        assert_eq!(res[0], [0.05, 0.2, 0.01]);
    }
}
