use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }

    #[inline]
    pub fn normalized(self, fallback: Self) -> Self {
        let n = self.norm();
        if n > 1e-6 {
            self.scale(1.0 / n)
        } else {
            fallback
        }
    }
}

/// Aligns vertices and optional skeleton into Anatomical Coordinate System (X=coronal, Y=up, Z=sagittal)
/// with sole shifted to Y = 0.0.
pub fn align_mesh_to_anatomical_frame(
    verts: &[Vec3],
    sk: Option<&[Vec3]>,
) -> (Vec<Vec3>, Option<Vec<Vec3>>) {
    let (p_head, p_feet) = match sk {
        Some(joints) if joints.len() >= 127 => (
            joints[126],
            joints[5].add(joints[21]).scale(0.5),
        ),
        _ => {
            let mut ys: Vec<f64> = verts.iter().map(|v| v.y).collect();
            ys.sort_by(|a, b| a.total_cmp(b));
            let lo_idx = ((ys.len() as f64) * 0.02) as usize;
            let hi_idx = (((ys.len() as f64) * 0.98) as usize).min(ys.len().saturating_sub(1));
            let y_lo = ys[lo_idx];
            let y_hi = ys[hi_idx];
            let top: Vec<Vec3> = verts.iter().copied().filter(|v| v.y > y_hi).collect();
            let bot: Vec<Vec3> = verts.iter().copied().filter(|v| v.y < y_lo).collect();
            let mean = |pts: &[Vec3], fallback: Vec3| -> Vec3 {
                if pts.is_empty() {
                    fallback
                } else {
                    let sum = pts.iter().fold(Vec3::new(0.0, 0.0, 0.0), |acc, p| acc.add(*p));
                    sum.scale(1.0 / pts.len() as f64)
                }
            };
            (mean(&top, Vec3::new(0.0, 170.0, 0.0)), mean(&bot, Vec3::new(0.0, 0.0, 0.0)))
        }
    };

    let mut u_long = p_head.sub(p_feet).normalized(Vec3::new(0.0, 1.0, 0.0));
    if sk.is_none() && u_long.y < 0.0 {
        u_long = u_long.scale(-1.0);
    }

    let v_lat = match sk {
        Some(joints) if joints.len() >= 76 => joints[75].sub(joints[39]),
        _ => Vec3::new(1.0, 0.0, 0.0),
    };
    let proj = u_long.scale(v_lat.dot(u_long));
    let mut u_coronal = v_lat.sub(proj).normalized(Vec3::new(1.0, 0.0, 0.0));
    if u_coronal.x < 0.0 {
        u_coronal = u_coronal.scale(-1.0);
    }
    let u_sagittal = u_coronal.cross(u_long).normalized(Vec3::new(0.0, 0.0, 1.0));

    let rotate = |p: Vec3| -> Vec3 {
        let d = p.sub(p_feet);
        Vec3::new(d.dot(u_coronal), d.dot(u_long), d.dot(u_sagittal))
    };

    let mut v_aligned: Vec<Vec3> = verts.iter().copied().map(rotate).collect();
    let sole_y = v_aligned
        .iter()
        .map(|v| v.y)
        .fold(f64::INFINITY, f64::min);
    for v in &mut v_aligned {
        v.y -= sole_y;
    }

    let sk_aligned = sk.map(|joints| {
        joints
            .iter()
            .copied()
            .map(|j| {
                let mut r = rotate(j);
                r.y -= sole_y;
                r
            })
            .collect()
    });

    (v_aligned, sk_aligned)
}

/// Computes signed closed-mesh volume in liters via the Gauss divergence theorem (vertices in cm).
pub fn mesh_volume_liters(verts_cm: &[Vec3], faces: &[[u32; 3]]) -> f64 {
    let mut sum = 0.0_f64;
    for &[i0, i1, i2] in faces {
        let v1 = verts_cm[i0 as usize].scale(0.01);
        let v2 = verts_cm[i1 as usize].scale(0.01);
        let v3 = verts_cm[i2 as usize].scale(0.01);
        sum += v1.dot(v2.cross(v3));
    }
    (sum / 6.0).abs() * 1000.0
}

/// Ramanujan's 2nd approximation for ellipse perimeter given semi-axes (a, b).
pub fn ramanujan_perimeter(a: f64, b: f64) -> f64 {
    if a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    let h = ((a - b).powi(2)) / ((a + b).powi(2) + 1e-12);
    PI * (a + b) * (1.0 + (3.0 * h) / (10.0 + (4.0 - 3.0 * h).max(0.0).sqrt()))
}

/// Computes MHR skeletal-chain Euclidean stature in cm.
pub fn compute_skeletal_chain_stature(verts_cm: &[Vec3], sk: Option<&[Vec3]>) -> f64 {
    let fallback = || {
        let min_y = verts_cm.iter().map(|v| v.y).fold(f64::INFINITY, f64::min);
        let max_y = verts_cm.iter().map(|v| v.y).fold(f64::NEG_INFINITY, f64::max);
        (max_y - min_y).max(0.0)
    };
    let Some(joints) = sk else {
        return fallback();
    };
    if joints.len() < 25 {
        return fallback();
    }
    let (h_head, h_spine) = if joints.len() >= 127 {
        (
            joints[126].sub(joints[125]).norm(),
            joints[125].sub(joints[1]).norm(),
        )
    } else {
        return fallback();
    };
    let leg_r = joints[2].sub(joints[3]).norm()
        + joints[3].sub(joints[4]).norm()
        + joints[4].sub(joints[8]).norm() * 0.45;
    let leg_l = joints[18].sub(joints[19]).norm()
        + joints[19].sub(joints[20]).norm()
        + joints[20].sub(joints[24]).norm() * 0.45;
    h_head + h_spine + 0.5 * (leg_r + leg_l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramanujan_circle_matches_two_pi_r() {
        let p = ramanujan_perimeter(10.0, 10.0);
        assert!((p - 2.0 * PI * 10.0).abs() < 1e-9);
    }

    #[test]
    fn gauss_volume_unit_cube_is_thousand_liters() {
        // 100cm x 100cm x 100cm cube = 1 m^3 = 1000 L
        let v = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(100.0, 100.0, 0.0),
            Vec3::new(0.0, 100.0, 0.0),
            Vec3::new(0.0, 0.0, 100.0),
            Vec3::new(100.0, 0.0, 100.0),
            Vec3::new(100.0, 100.0, 100.0),
            Vec3::new(0.0, 100.0, 100.0),
        ];
        let f = vec![
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ];
        let vol = mesh_volume_liters(&v, &f);
        assert!((vol - 1000.0).abs() < 1e-6);
    }
}
