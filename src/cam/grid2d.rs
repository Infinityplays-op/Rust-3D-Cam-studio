use glam::DVec2;
use std::collections::HashMap;

pub struct Grid2D {
    pub origin_x: f64,
    pub origin_y: f64,
    pub step: f64,
    pub nx: usize,
    pub ny: usize,
}

impl Grid2D {
    pub fn new(min_xy: DVec2, max_xy: DVec2, step: f64, pad: f64) -> Self {
        let s = step.max(0.02);
        let origin_x = min_xy.x - pad;
        let origin_y = min_xy.y - pad;
        let end_x = max_xy.x + pad;
        let end_y = max_xy.y + pad;

        let nx = (((end_x - origin_x) / s).ceil() as usize + 1).max(4);
        let ny = (((end_y - origin_y) / s).ceil() as usize + 1).max(4);

        Self {
            origin_x,
            origin_y,
            step: s,
            nx,
            ny,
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

    /// Rasterizes closed 2D loops using the Even-Odd rule.
    /// Returns an `obstacle` grid where `true` = outside pocket (or inside an island).
    pub fn rasterize_pocket_obstacles(&self, loops: &[Vec<DVec2>]) -> Vec<bool> {
        let mut obstacle = vec![true; self.nx * self.ny];

        let mut edges: Vec<(DVec2, DVec2)> = Vec::new();
        for poly in loops {
            if poly.len() < 3 {
                continue;
            }
            for i in 0..poly.len() {
                let a = poly[i];
                let b = poly[(i + 1) % poly.len()];
                if (a.y - b.y).abs() > 1e-12 {
                    edges.push((a, b));
                }
            }
        }

        let mut x_hits = Vec::new();
        for iy in 0..self.ny {
            let y = self.origin_y + (iy as f64) * self.step;
            x_hits.clear();

            for &(a, b) in &edges {
                if (a.y <= y && b.y > y) || (b.y <= y && a.y > y) {
                    let t = (y - a.y) / (b.y - a.y);
                    x_hits.push(a.x + t * (b.x - a.x));
                }
            }

            x_hits.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

            for pair in x_hits.chunks_exact(2) {
                let x_start = pair[0];
                let x_end = pair[1];
                let ix_min =
                    (((x_start - self.origin_x) / self.step).ceil() as isize).max(0) as usize;
                let ix_max = (((x_end - self.origin_x) / self.step).floor() as isize)
                    .min((self.nx - 1) as isize) as usize;

                for ix in ix_min..=ix_max {
                    let idx = self.idx(ix, iy);
                    obstacle[idx] = false;
                }
            }
        }

        obstacle
    }

    /// Exact 2D Euclidean Distance Transform in millimeters from nearest `obstacle == true`.
    pub fn compute_distance_field_mm(&self, obstacle: &[bool]) -> Vec<f64> {
        const INF: f64 = 1e18;
        let nx = self.nx;
        let ny = self.ny;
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
                grid[row_start + ix] = d_row[ix].sqrt() * self.step;
            }
        }

        grid
    }

    /// Extracts closed iso-contours where scalar `field == threshold` using Marching Squares.
    pub fn extract_iso_contours(&self, field: &[f64], threshold: f64) -> Vec<Vec<DVec2>> {
        let nx = self.nx;
        let ny = self.ny;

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
                let v00 = field[self.idx(ix, iy)];
                let v10 = field[self.idx(ix + 1, iy)];
                let v11 = field[self.idx(ix + 1, iy + 1)];
                let v01 = field[self.idx(ix, iy + 1)];

                let b0 = if v00 >= threshold { 1 } else { 0 };
                let b1 = if v10 >= threshold { 2 } else { 0 };
                let b2 = if v11 >= threshold { 4 } else { 0 };
                let b3 = if v01 >= threshold { 8 } else { 0 };
                let mask = b0 | b1 | b2 | b3;

                if mask == 0 || mask == 15 {
                    continue;
                }

                let p00 = self.world_pos(ix, iy);
                let p10 = self.world_pos(ix + 1, iy);
                let p11 = self.world_pos(ix + 1, iy + 1);
                let p01 = self.world_pos(ix, iy + 1);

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
                if perim >= self.step * 2.0 {
                    let smoothed = smooth_and_decimate(&chain, self.step * 0.15);
                    if smoothed.len() >= 4 {
                        contours.push(smoothed);
                    }
                }
            }
        }

        contours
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
