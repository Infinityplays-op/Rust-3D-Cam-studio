use crate::cam::drop_cutter::{sample_flat_roughing_point, Triangle};
use glam::{DVec2, DVec3};
use rayon::prelude::*;
use rstar::RTree;
use std::collections::HashMap;
use std::fmt::Write;

/// 2D heightfield of minimum safe flat-endmill center Z values (already inflated by tool_r + stock_to_leave)
pub struct RoughingMap {
    pub origin_x: f64,
    pub origin_y: f64,
    pub step: f64,
    pub nx: usize,
    pub ny: usize,
    pub z_values: Vec<f64>,
    pub mesh_min: DVec3,
    pub mesh_max: DVec3,
    pub tool_r: f64,
    pub stock_to_leave: f64,
}

impl RoughingMap {
    pub fn from_rtree(
        tree: &RTree<Triangle>,
        mesh_min: DVec3,
        mesh_max: DVec3,
        grid_step: f64,
        tool_r: f64,
        stock_to_leave: f64,
    ) -> Self {
        let step = grid_step.max(0.05);
        let r_effective = tool_r + stock_to_leave;
        let pad = r_effective + step * 2.0;

        let origin_x = mesh_min.x - pad;
        let origin_y = mesh_min.y - pad;
        let end_x = mesh_max.x + pad;
        let end_y = mesh_max.y + pad;

        let nx = (((end_x - origin_x) / step).ceil() as usize + 1).max(4);
        let ny = (((end_y - origin_y) / step).ceil() as usize + 1).max(4);
        let floor_z = mesh_min.z + stock_to_leave;

        let z_values: Vec<f64> = (0..ny)
            .into_par_iter()
            .flat_map(|iy| {
                let y = origin_y + (iy as f64) * step;
                (0..nx)
                    .map(move |ix| {
                        let x = origin_x + (ix as f64) * step;
                        sample_flat_roughing_point(tree, x, y, r_effective, stock_to_leave, floor_z)
                    })
                    .collect::<Vec<f64>>()
            })
            .collect();

        Self {
            origin_x,
            origin_y,
            step,
            nx,
            ny,
            z_values,
            mesh_min,
            mesh_max,
            tool_r,
            stock_to_leave,
        }
    }

    #[inline]
    pub fn idx(&self, ix: usize, iy: usize) -> usize {
        iy * self.nx + ix
    }

    #[inline]
    pub fn world_pos(&self, ix: usize, iy: usize) -> DVec2 {
        DVec2::new(
            self.origin_x + (ix as f64) * self.step,
            self.origin_y + (iy as f64) * self.step,
        )
    }
}

fn edt_1d(f: &[f64], n: usize) -> Vec<f64> {
    let mut d = vec![0.0; n];
    let mut v = vec![0usize; n];
    let mut z = vec![0.0; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let mut s = ((f[q] + (q * q) as f64) - (f[v[k]] + (v[k] * v[k]) as f64))
            / (2.0 * (q as f64 - v[k] as f64));
        while s <= z[k] {
            k -= 1;
            s = ((f[q] + (q * q) as f64) - (f[v[k]] + (v[k] * v[k]) as f64))
                / (2.0 * (q as f64 - v[k] as f64));
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }

    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let dx = q as f64 - v[k] as f64;
        d[q] = dx * dx + f[v[k]];
    }
    d
}

/// Exact 2D Euclidean Distance Transform in millimeters.
fn compute_distance_field_mm(nx: usize, ny: usize, step: f64, obstacle: &[bool]) -> Vec<f64> {
    const INF: f64 = 1e18;
    let mut grid = vec![INF; nx * ny];
    for i in 0..nx * ny {
        if obstacle[i] {
            grid[i] = 0.0;
        }
    }

    let mut col = vec![0.0; ny];
    for ix in 0..nx {
        for iy in 0..ny {
            col[iy] = grid[iy * nx + ix];
        }
        let d_col = edt_1d(&col, ny);
        for iy in 0..ny {
            grid[iy * nx + ix] = d_col[iy];
        }
    }

    let mut row = vec![0.0; nx];
    for iy in 0..ny {
        let row_start = iy * nx;
        row.copy_from_slice(&grid[row_start..row_start + nx]);
        let d_row = edt_1d(&row, nx);
        for ix in 0..nx {
            grid[row_start + ix] = d_row[ix].sqrt() * step;
        }
    }

    grid
}
/// Extracts closed iso-contours where scalar `field == threshold` using Marching Squares.
fn extract_iso_contours(map: &RoughingMap, field: &[f64], threshold: f64) -> Vec<Vec<DVec2>> {
    let nx = map.nx;
    let ny = map.ny;

    let quant = |p: DVec2| -> (i64, i64) {
        (
            (p.x * 10000.0).round() as i64,
            (p.y * 10000.0).round() as i64,
        )
    };

    let interp = |p0: DVec2, p1: DVec2, v0: f64, v1: f64| -> DVec2 {
        let dv = v1 - v0;
        let t = if dv.abs() < 1e-12 {
            0.5
        } else {
            ((threshold - v0) / dv).clamp(0.0, 1.0)
        };
        p0.lerp(p1, t)
    };

    let mut segments: Vec<(DVec2, DVec2)> = Vec::new();

    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let v00 = field[map.idx(ix, iy)];
            let v10 = field[map.idx(ix + 1, iy)];
            let v11 = field[map.idx(ix + 1, iy + 1)];
            let v01 = field[map.idx(ix, iy + 1)];

            let b0 = if v00 >= threshold { 1 } else { 0 };
            let b1 = if v10 >= threshold { 2 } else { 0 };
            let b2 = if v11 >= threshold { 4 } else { 0 };
            let b3 = if v01 >= threshold { 8 } else { 0 };
            let mask = b0 | b1 | b2 | b3;

            if mask == 0 || mask == 15 {
                continue;
            }

            let p00 = map.world_pos(ix, iy);
            let p10 = map.world_pos(ix + 1, iy);
            let p11 = map.world_pos(ix + 1, iy + 1);
            let p01 = map.world_pos(ix, iy + 1);

            let e_bot = interp(p00, p10, v00, v10);
            let e_right = interp(p10, p11, v10, v11);
            let e_top = interp(p01, p11, v01, v11);
            let e_left = interp(p00, p01, v00, v01);

            match mask {
                1 | 14 => segments.push((e_left, e_bot)),
                2 | 13 => segments.push((e_bot, e_right)),
                3 | 12 => segments.push((e_left, e_right)),
                4 | 11 => segments.push((e_right, e_top)),
                5 => {
                    segments.push((e_left, e_top));
                    segments.push((e_bot, e_right));
                }
                6 | 9 => segments.push((e_bot, e_top)),
                7 | 8 => segments.push((e_left, e_top)),
                10 => {
                    segments.push((e_left, e_bot));
                    segments.push((e_right, e_top));
                }
                _ => {}
            }
        }
    }

    if segments.is_empty() {
        return Vec::new();
    }

    let mut adj: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(segments.len() * 2);
    for (i, &(a, b)) in segments.iter().enumerate() {
        adj.entry(quant(a)).or_default().push(i);
        adj.entry(quant(b)).or_default().push(i);
    }

    let mut used = vec![false; segments.len()];
    let mut contours: Vec<Vec<DVec2>> = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (a, b) = segments[start_idx];
        let mut chain = vec![a, b];

        loop {
            let curr = *chain.last().unwrap();
            let key = quant(curr);
            let mut next_seg = None;
            if let Some(cands) = adj.get(&key) {
                for &si in cands {
                    if !used[si] {
                        next_seg = Some(si);
                        break;
                    }
                }
            }
            let Some(si) = next_seg else { break };
            used[si] = true;
            let (sa, sb) = segments[si];
            if quant(sa) == key {
                chain.push(sb);
            } else {
                chain.push(sa);
            }
        }

        loop {
            let curr = *chain.first().unwrap();
            let key = quant(curr);
            let mut prev_seg = None;
            if let Some(cands) = adj.get(&key) {
                for &si in cands {
                    if !used[si] {
                        prev_seg = Some(si);
                        break;
                    }
                }
            }
            let Some(si) = prev_seg else { break };
            used[si] = true;
            let (sa, sb) = segments[si];
            if quant(sa) == key {
                chain.insert(0, sb);
            } else {
                chain.insert(0, sa);
            }
        }

        if chain.len() >= 4 {
            let perim: f64 = chain.windows(2).map(|w| w[0].distance(w[1])).sum();
            if perim >= map.step * 2.0 {
                let smoothed = smooth_and_decimate(&chain, map.step * 0.15);
                if smoothed.len() >= 4 {
                    contours.push(smoothed);
                }
            }
        }
    }

    contours
}

/// Applies 1 pass of Chaikin corner smoothing + collinear decimation for clean, compact G-code
fn smooth_and_decimate(pts: &[DVec2], tol: f64) -> Vec<DVec2> {
    if pts.len() < 4 {
        return pts.to_vec();
    }
    let closed = pts.first().unwrap().distance(*pts.last().unwrap()) < 1e-3;
    let n = if closed { pts.len() - 1 } else { pts.len() };
    if n < 3 {
        return pts.to_vec();
    }

    let mut smooth = Vec::with_capacity(n * 2 + 1);
    for i in 0..n {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % n];
        if !closed && i == n - 1 {
            break;
        }
        smooth.push(p0.lerp(p1, 0.25));
        smooth.push(p0.lerp(p1, 0.75));
    }
    if closed && !smooth.is_empty() {
        smooth.push(smooth[0]);
    }

    let mut out = Vec::with_capacity(smooth.len());
    out.push(smooth[0]);
    for i in 1..(smooth.len() - 1) {
        let prev = *out.last().unwrap();
        let curr = smooth[i];
        let next = smooth[i + 1];
        let seg = next - prev;
        let len = seg.length();
        let dist = if len < 1e-9 {
            curr.distance(prev)
        } else {
            ((curr.x - prev.x) * seg.y - (curr.y - prev.y) * seg.x).abs() / len
        };
        if dist > tol || curr.distance(prev) > tol * 8.0 {
            out.push(curr);
        }
    }
    out.push(*smooth.last().unwrap());
    out
}
/// Generates multi-level waterline + offset pocket roughing toolpaths directly from the RoughingMap
pub fn generate_waterline_roughing(
    map: &RoughingMap,
    z_top: f64,
    z_bottom: f64,
    stepdown: f64,
    stepover: f64,
    safe_z: f64,
    feed_rate: f64,
    plunge_rate: f64,
) -> (Vec<Vec<DVec3>>, String) {
    let sd = stepdown.max(0.1);
    let so = stepover.max(0.1);

    // Build descending Z slice levels
    let mut z_levels = Vec::new();
    let mut z = z_top - sd;
    while z > z_bottom + 1e-6 {
        z_levels.push(z);
        z -= sd;
    }
    if z_levels
        .last()
        .map_or(true, |&last| (last - z_bottom).abs() > 1e-4)
    {
        z_levels.push(z_bottom);
    }

    // Stock outer XY envelope for the flat endmill center
    let r_eff = map.tool_r + map.stock_to_leave;
    let stock_min_x = map.mesh_min.x - r_eff;
    let stock_max_x = map.mesh_max.x + r_eff;
    let stock_min_y = map.mesh_min.y - r_eff;
    let stock_max_y = map.mesh_max.y + r_eff;

    let mut all_loops_3d: Vec<Vec<DVec3>> = Vec::new();

    for &level_z in &z_levels {
        // 1. Mark obstacles at this Z slice:
        //    - Any cell where safe tool-center Z > level_z (model + stock_to_leave + tool_r)
        //    - Any cell outside the stock XY envelope (keeps cutter inside stock)
        let mut obstacle = vec![false; map.nx * map.ny];
        let mut has_free_cell = false;

        for iy in 0..map.ny {
            let y = map.origin_y + (iy as f64) * map.step;
            let out_y = y < stock_min_y || y > stock_max_y;
            for ix in 0..map.nx {
                let x = map.origin_x + (ix as f64) * map.step;
                let out_x = x < stock_min_x || x > stock_max_x;
                let idx = map.idx(ix, iy);
                if out_x || out_y || map.z_values[idx] > level_z + 1e-6 {
                    obstacle[idx] = true;
                } else {
                    has_free_cell = true;
                }
            }
        }

        if !has_free_cell {
            continue;
        }

        // 2. Compute exact 2D Euclidean distance (in mm) from every cuttable cell to the nearest obstacle
        let dist_mm = compute_distance_field_mm(map.nx, map.ny, map.step, &obstacle);
        let max_dist = dist_mm.iter().copied().fold(0.0_f64, f64::max);
        if max_dist < map.step * 0.5 {
            continue;
        }

        // 3. Extract concentric clearing loops at distance thresholds:
        //    ring 0 starts right along the safe boundary (0.5 * grid_step), then steps inward by `stepover`
        let mut d_thresh = map.step * 0.5;
        let mut level_loops: Vec<Vec<DVec3>> = Vec::new();

        while d_thresh <= max_dist {
            let contours = extract_iso_contours(map, &dist_mm, d_thresh);
            for contour in contours {
                let loop_3d: Vec<DVec3> = contour
                    .into_iter()
                    .map(|p| DVec3::new(p.x, p.y, level_z))
                    .collect();
                level_loops.push(loop_3d);
            }
            d_thresh += so;
        }

        // 4. Nearest-neighbor ordering within this Z level to minimize rapid travel
        let mut ordered = Vec::with_capacity(level_loops.len());
        let mut current_pos = all_loops_3d
            .last()
            .and_then(|l| l.last())
            .map(|p| p.truncate())
            .unwrap_or(DVec2::ZERO);

        while !level_loops.is_empty() {
            let mut best_idx = 0;
            let mut best_dist = f64::INFINITY;
            for (i, lp) in level_loops.iter().enumerate() {
                if let Some(first) = lp.first() {
                    let d = first.truncate().distance_squared(current_pos);
                    if d < best_dist {
                        best_dist = d;
                        best_idx = i;
                    }
                }
            }
            let chosen = level_loops.swap_remove(best_idx);
            if let Some(last) = chosen.last() {
                current_pos = last.truncate();
            }
            ordered.push(chosen);
        }

        all_loops_3d.extend(ordered);
    }

    // 5. Emit G-code
    let mut gcode = String::with_capacity(all_loops_3d.len() * 256);
    let _ = writeln!(gcode, "G21 G90 G17");
    let _ = writeln!(gcode, "G0 Z{:.3}", safe_z);

    for loop_pts in &all_loops_3d {
        let Some(&first) = loop_pts.first() else {
            continue;
        };
        let _ = writeln!(gcode, "G0 X{:.3} Y{:.3}", first.x, first.y);
        let _ = writeln!(gcode, "G1 Z{:.3} F{:.0}", first.z, plunge_rate);
        let _ = writeln!(gcode, "F{:.0}", feed_rate);
        for &pt in loop_pts.iter().skip(1) {
            let _ = writeln!(gcode, "G1 X{:.3} Y{:.3}", pt.x, pt.y);
        }
        let _ = writeln!(gcode, "G0 Z{:.3}", safe_z);
    }

    let _ = writeln!(gcode, "M30");
    (all_loops_3d, gcode)
}
