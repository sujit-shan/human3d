use std::collections::HashMap;

use crate::hull2d::{convex_hull_perimeter, Point2};
use crate::math3d::Vec3;

#[derive(Debug, Clone)]
pub struct SliceLoopResult {
    pub width_x: f64,
    pub depth_z: f64,
    pub perimeter: f64,
}

#[inline]
fn quant_key(p: Vec3) -> (i64, i64) {
    ((p.x * 1e4).round() as i64, (p.z * 1e4).round() as i64)
}

#[inline]
fn dist_xz(a: Vec3, b: Vec3) -> f64 {
    (a.x - b.x).hypot(a.z - b.z)
}

/// Computes horizontal cross-section loops at `y = y_plane` for triangle soup `(verts, faces)`.
pub fn section_loops(verts: &[Vec3], faces: &[[u32; 3]], y_plane: f64) -> Vec<Vec<Vec3>> {
    const EPS: f64 = 1e-6;
    let mut segments: Vec<(Vec3, Vec3)> = Vec::new();

    for &[i0, i1, i2] in faces {
        let p = [verts[i0 as usize], verts[i1 as usize], verts[i2 as usize]];
        let d: [f64; 3] = [0, 1, 2].map(|k| {
            let diff = p[k].y - y_plane;
            if diff.abs() < EPS { EPS } else { diff }
        });

        let mut hits: Vec<Vec3> = Vec::with_capacity(2);
        for &(a, b) in &[(0usize, 1usize), (1, 2), (2, 0)] {
            if (d[a] > 0.0 && d[b] < 0.0) || (d[a] < 0.0 && d[b] > 0.0) {
                let t = d[a] / (d[a] - d[b]);
                let inter = Vec3::new(
                    p[a].x + t * (p[b].x - p[a].x),
                    y_plane,
                    p[a].z + t * (p[b].z - p[a].z),
                );
                hits.push(inter);
            }
        }
        if hits.len() == 2 && dist_xz(hits[0], hits[1]) > 1e-7 {
            segments.push((hits[0], hits[1]));
        }
    }

    if segments.is_empty() {
        return Vec::new();
    }

    let mut adj: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(segments.len() * 2);
    for (idx, &(a, b)) in segments.iter().enumerate() {
        adj.entry(quant_key(a)).or_default().push(idx);
        adj.entry(quant_key(b)).or_default().push(idx);
    }

    let mut used = vec![false; segments.len()];
    let mut loops: Vec<Vec<Vec3>> = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (a0, b0) = segments[start_idx];
        let mut chain = vec![a0, b0];

        // Extend forward from chain end
        loop {
            let cur = *chain.last().unwrap_or(&b0);
            let k = quant_key(cur);
            let next_seg = adj
                .get(&k)
                .and_then(|list| list.iter().copied().find(|&si| !used[si]));
            let Some(si) = next_seg else { break };
            used[si] = true;
            let (sa, sb) = segments[si];
            let next_pt = if quant_key(sa) == k { sb } else { sa };
            if dist_xz(next_pt, a0) < 1e-4 && chain.len() >= 3 {
                chain.push(a0);
                break;
            }
            chain.push(next_pt);
        }

        // Extend backward if open
        if dist_xz(chain[0], *chain.last().unwrap_or(&chain[0])) >= 1e-4 {
            chain.reverse();
            loop {
                let cur = *chain.last().unwrap_or(&a0);
                let k = quant_key(cur);
                let next_seg = adj
                    .get(&k)
                    .and_then(|list| list.iter().copied().find(|&si| !used[si]));
                let Some(si) = next_seg else { break };
                used[si] = true;
                let (sa, sb) = segments[si];
                let next_pt = if quant_key(sa) == k { sb } else { sa };
                chain.push(next_pt);
            }
            chain.reverse();
        }

        loops.push(chain);
    }

    loops
}

fn path_perimeter(path: &[Vec3]) -> f64 {
    if path.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    for w in path.windows(2) {
        sum += w[1].sub(w[0]).norm();
    }
    if path[0].sub(*path.last().unwrap_or(&path[0])).norm() > 1e-3 {
        sum += path[0].sub(*path.last().unwrap_or(&path[0])).norm();
    }
    sum
}

/// Returns ordered 3D contour points matching `get_part_contour`.
pub fn get_part_contour(
    verts: &[Vec3],
    faces: &[[u32; 3]],
    y_plane: f64,
    require_closed: bool,
    x_sign: Option<f64>,
) -> Option<Vec<Vec3>> {
    let loops = section_loops(verts, faces, y_plane);
    if loops.is_empty() {
        return None;
    }

    let min_pts = if require_closed { 8 } else { 3 };
    let filtered: Vec<&Vec<Vec3>> = loops
        .iter()
        .filter(|path| {
            if path.len() < min_pts {
                return false;
            }
            if require_closed && path[0].sub(*path.last().unwrap_or(&path[0])).norm() >= 2.0 {
                return false;
            }
            if let Some(sign) = x_sign {
                let mean_x = path.iter().map(|p| p.x).sum::<f64>() / path.len() as f64;
                if mean_x * sign <= 0.0 {
                    return false;
                }
            }
            true
        })
        .collect();

    let best = if !filtered.is_empty() {
        filtered.into_iter().max_by_key(|p| p.len())
    } else {
        loops.iter().max_by_key(|p| p.len())
    }?;

    if best.len() >= 3 {
        Some(best.clone())
    } else {
        None
    }
}

/// Slices submesh `(verts, faces)` at `y_plane`, matching `slice_part_loop`.
pub fn slice_part_loop(
    verts: &[Vec3],
    faces: &[[u32; 3]],
    y_plane: f64,
    use_hull: bool,
    require_closed: bool,
    x_sign: Option<f64>,
) -> Option<SliceLoopResult> {
    let loops = section_loops(verts, faces, y_plane);
    if loops.is_empty() {
        return None;
    }

    let min_pts = if require_closed { 8 } else { 4 };
    let mut best_path: Option<&Vec<Vec3>> = None;
    let mut best_perim = -1.0_f64;

    for path in &loops {
        if path.len() < min_pts {
            continue;
        }
        if require_closed && path[0].sub(*path.last().unwrap_or(&path[0])).norm() >= 2.0 {
            continue;
        }
        if let Some(sign) = x_sign {
            let mean_x = path.iter().map(|p| p.x).sum::<f64>() / path.len() as f64;
            if mean_x * sign <= 0.0 {
                continue;
            }
        }
        let perim = path_perimeter(path);
        if perim > best_perim {
            best_perim = perim;
            best_path = Some(path);
        }
    }

    let best = best_path?;
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in best {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_z = min_z.min(p.z);
        max_z = max_z.max(p.z);
    }
    let width_x = (max_x - min_x).max(0.0);
    let depth_z = (max_z - min_z).max(0.0);

    let perimeter = if use_hull && best.len() >= 4 {
        let pts2: Vec<Point2> = best.iter().map(|p| Point2::new(p.x, p.z)).collect();
        let hp = convex_hull_perimeter(&pts2);
        if hp > 0.0 { hp } else { best_perim }
    } else {
        best_perim
    };

    Some(SliceLoopResult {
        width_x,
        depth_z,
        perimeter,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cylinder_mesh(radius: f64, height: f64, segs: usize) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let mut verts = Vec::with_capacity(segs * 2);
        for i in 0..segs {
            let theta = 2.0 * std::f64::consts::PI * (i as f64) / (segs as f64);
            let x = radius * theta.cos();
            let z = radius * theta.sin();
            verts.push(Vec3::new(x, 0.0, z));
            verts.push(Vec3::new(x, height, z));
        }
        let mut faces = Vec::with_capacity(segs * 2);
        for i in 0..segs {
            let next = (i + 1) % segs;
            let b0 = (i * 2) as u32;
            let t0 = (i * 2 + 1) as u32;
            let b1 = (next * 2) as u32;
            let t1 = (next * 2 + 1) as u32;
            faces.push([b0, b1, t0]);
            faces.push([b1, t1, t0]);
        }
        (verts, faces)
    }

    #[test]
    fn cylinder_slice_matches_circumference() {
        let r = 15.0;
        let (verts, faces) = cylinder_mesh(r, 40.0, 64);
        let res = slice_part_loop(&verts, &faces, 20.0, true, true, None)
            .expect("closed loop should slice cleanly");
        let expected = 2.0 * std::f64::consts::PI * r;
        assert!((res.perimeter - expected).abs() < 0.25, "got {}, expected {}", res.perimeter, expected);
        assert!((res.width_x - 2.0 * r).abs() < 0.25);
        assert!((res.depth_z - 2.0 * r).abs() < 0.25);
    }
}
