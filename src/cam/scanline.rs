use glam::DVec3;
use std::fmt::Write;
use three_d::InnerSpace;

fn subdivide_x<F>(
    eval_z: &F,
    y: f64,
    p0: DVec3,
    p1: DVec3,
    tol: f64,
    min_step: f64,
    out: &mut Vec<DVec3>,
) where
    F: Fn(f64, f64) -> f64,
{
    let dx = (p1.x - p0.x).abs();
    if dx > min_step {
        let xm = 0.5 * (p0.x + p1.x);
        let zm = eval_z(xm, y);
        let z_interp = 0.5 * (p0.z + p1.z);

        if (zm - z_interp).abs() > tol {
            let pm = DVec3::new(xm, y, zm);
            subdivide_x(eval_z, y, p0, pm, tol, min_step, out);
            subdivide_x(eval_z, y, pm, p1, tol, min_step, out);
            return;
        }
    }
    out.push(p1);
}

pub fn generate_adaptive_scanline<F>(
    eval_z: &F,
    x_start: f64,
    x_end: f64,
    y: f64,
    coarse_step: f64,
    tol: f64,
    min_step: f64,
) -> Vec<DVec3>
where
    F: Fn(f64, f64) -> f64,
{
    let total_len = (x_end - x_start).abs();
    let steps = (total_len / coarse_step).ceil().max(1.0) as usize;
    let actual_step = (x_end - x_start) / (steps as f64);

    let mut pts = Vec::with_capacity(steps * 2);
    let mut prev = DVec3::new(x_start, y, eval_z(x_start, y));
    pts.push(prev);

    for i in 1..=steps {
        let x = if i == steps {
            x_end
        } else {
            x_start + (i as f64) * actual_step
        };
        let next = DVec3::new(x, y, eval_z(x, y));
        subdivide_x(eval_z, y, prev, next, tol, min_step, &mut pts);
        prev = next;
    }

    pts
}

fn point_segment_distance_3d(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-18 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + t * ab;
    p.distance(proj)
}

pub fn rdp_simplify_3d(points: &[DVec3], epsilon: f64) -> Vec<DVec3> {
    let n = points.len();
    if n <= 2 {
        return points.to_vec();
    }

    let mut keep = vec![false; n];
    if let Some(first) = keep.first_mut() {
        *first = true;
    }
    if let Some(last) = keep.last_mut() {
        *last = true;
    }

    let mut stack = vec![(0usize, n - 1)];

    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }

        let mut max_dist = 0.0;
        let mut max_idx = start;

        let Some(&a) = points.get(start) else {
            continue;
        };
        let Some(&b) = points.get(end) else { continue };

        for i in (start + 1)..end {
            if let Some(&pt) = points.get(i) {
                let d = point_segment_distance_3d(pt, a, b);
                if d > max_dist {
                    max_dist = d;
                    max_idx = i;
                }
            }
        }

        if max_dist > epsilon {
            if let Some(flag) = keep.get_mut(max_idx) {
                *flag = true;
            }
            stack.push((start, max_idx));
            stack.push((max_idx, end));
        }
    }

    points
        .iter()
        .zip(keep.iter())
        .filter_map(|(&p, &k)| if k { Some(p) } else { None })
        .collect()
}

pub fn emit_raster_gcode(
    scanlines: &[Vec<DVec3>],
    safe_z: f64,
    feed_rate: f64,
    plunge_rate: f64,
) -> String {
    let mut gcode = String::with_capacity(scanlines.len() * 256);
    writeln!(gcode, "G21 G90 G17").unwrap();
    writeln!(gcode, "G0 Z{:.3}", safe_z).unwrap();

    let mut last_pt: Option<DVec3> = None;

    for (line_idx, line) in scanlines.iter().enumerate() {
        if line.is_empty() {
            continue;
        }

        let iter: Box<dyn Iterator<Item = &DVec3>> = if line_idx % 2 == 0 {
            Box::new(line.iter())
        } else {
            Box::new(line.iter().rev())
        };

        for (pt_idx, &pt) in iter.enumerate() {
            if line_idx == 0 && pt_idx == 0 {
                writeln!(gcode, "G0 X{:.3} Y{:.3}", pt.x, pt.y).unwrap();
                writeln!(gcode, "G1 Z{:.3} F{:.0}", pt.z, plunge_rate).unwrap();
                writeln!(gcode, "F{:.0}", feed_rate).unwrap();
                last_pt = Some(pt);
                continue;
            }

            if let Some(prev) = last_pt {
                let mut cmd = String::from("G1");
                if (pt.x - prev.x).abs() >= 0.0005 {
                    write!(cmd, " X{:.3}", pt.x).unwrap();
                }
                if (pt.y - prev.y).abs() >= 0.0005 {
                    write!(cmd, " Y{:.3}", pt.y).unwrap();
                }
                if (pt.z - prev.z).abs() >= 0.0005 {
                    write!(cmd, " Z{:.3}", pt.z).unwrap();
                }
                if cmd.len() > 2 {
                    writeln!(gcode, "{}", cmd).unwrap();
                }
            }
            last_pt = Some(pt);
        }
    }

    writeln!(gcode, "G0 Z{:.3}", safe_z).unwrap();
    writeln!(gcode, "M2").unwrap();
    gcode
}
use glam::DVec2;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Generates rotated adaptive + RDP-simplified raster scanlines at `angle_deg` around `center`
pub fn generate_rotated_raster<F>(
    eval_z: &F,
    min_xy: DVec2,
    max_xy: DVec2,
    angle_deg: f64,
    stepover: f64,
    coarse_step: f64,
    tolerance: f64,
    min_step: f64,
    progress: Option<&AtomicUsize>,
) -> Vec<Vec<DVec3>>
where
    F: Fn(f64, f64) -> f64 + Sync,
{
    let center = (min_xy + max_xy) * 0.5;
    let half = (max_xy - min_xy) * 0.5;

    let theta = angle_deg.to_radians();
    let cos_t = theta.cos();
    let sin_t = theta.sin();

    // Unit direction along scanline (u) and perpendicular stepover direction (v)
    let dir_u = DVec2::new(cos_t, sin_t);
    let dir_v = DVec2::new(-sin_t, cos_t);

    // Exact projected half-extents of the XY bounding box along u and v
    let half_u = half.x * cos_t.abs() + half.y * sin_t.abs();
    let half_v = half.x * sin_t.abs() + half.y * cos_t.abs();

    let v_span = (2.0 * half_v).max(stepover);
    let num_lines = (v_span / stepover).ceil() as usize + 1;

    (0..num_lines)
        .into_par_iter()
        .map(|i| {
            let v = (-half_v + (i as f64) * stepover).min(half_v);

            // Clip scanline interval [-half_u, +half_u] tightly to the actual [min_xy, max_xy] stock box
            let line_origin = center + dir_v * v;
            let (u_start, u_end) =
                clip_ray_to_aabb(line_origin, dir_u, min_xy, max_xy, -half_u, half_u);

            let line = if u_end > u_start + 1e-6 {
                let eval_uv = |u: f64, v_val: f64| -> f64 {
                    let world = center + dir_u * u + dir_v * v_val;
                    eval_z(world.x, world.y)
                };

                let raw_uv = generate_adaptive_scanline(
                    &eval_uv,
                    u_start,
                    u_end,
                    v,
                    coarse_step,
                    tolerance,
                    min_step,
                );

                let world_pts: Vec<DVec3> = raw_uv
                    .into_iter()
                    .map(|p| {
                        let w = center + dir_u * p.x + dir_v * p.y;
                        DVec3::new(w.x, w.y, p.z)
                    })
                    .collect();

                rdp_simplify_3d(&world_pts, tolerance)
            } else {
                Vec::new()
            };

            if let Some(counter) = progress {
                counter.fetch_add(1, Ordering::Relaxed);
            }
            line
        })
        .collect()
}

/// Clips a 2D line `origin + u * dir` to `[min_xy, max_xy]` so diagonal passes don't air-cut corners
fn clip_ray_to_aabb(
    origin: DVec2,
    dir: DVec2,
    min_xy: DVec2,
    max_xy: DVec2,
    u_min_init: f64,
    u_max_init: f64,
) -> (f64, f64) {
    let mut t0 = u_min_init;
    let mut t1 = u_max_init;

    for (o, d, bmin, bmax) in [
        (origin.x, dir.x, min_xy.x, max_xy.x),
        (origin.y, dir.y, min_xy.y, max_xy.y),
    ] {
        if d.abs() < 1e-12 {
            if o < bmin || o > bmax {
                return (1.0, 0.0);
            }
        } else {
            let inv_d = 1.0 / d;
            let mut near = (bmin - o) * inv_d;
            let mut far = (bmax - o) * inv_d;
            if near > far {
                std::mem::swap(&mut near, &mut far);
            }
            t0 = t0.max(near);
            t1 = t1.min(far);
            if t0 > t1 {
                return (1.0, 0.0);
            }
        }
    }

    (t0, t1)
}
/// Emits G-code from ordered G1 segments, automatically inserting safe-Z retracts on discontinuities
pub fn emit_multi_pass_gcode(
    g1_segments: &[(three_d::Vec3, three_d::Vec3)],
    _g0_segments: &[(three_d::Vec3, three_d::Vec3)],
    safe_z: f64,
    feed_rate: f64,
    plunge_rate: f64,
) -> String {
    let mut gcode = String::with_capacity(g1_segments.len() * 24);
    writeln!(gcode, "G21 G90 G17").unwrap();
    writeln!(gcode, "G0 Z{:.3}", safe_z).unwrap();

    let mut last_end: Option<three_d::Vec3> = None;

    for &(a, b) in g1_segments {
        // Subtract the +0.02 mm visual viewport Z-lift back out for exact machine coordinates
        let az = (a.z - 0.02) as f64;
        let bz = (b.z - 0.02) as f64;

        let needs_retract = match last_end {
            None => true,
            Some(prev) => (prev - a).magnitude() > 1e-3,
        };

        if needs_retract {
            if last_end.is_some() {
                writeln!(gcode, "G0 Z{:.3}", safe_z).unwrap();
            }
            writeln!(gcode, "G0 X{:.3} Y{:.3}", a.x, a.y).unwrap();
            writeln!(gcode, "G1 Z{:.3} F{:.0}", az, plunge_rate).unwrap();
            writeln!(gcode, "F{:.0}", feed_rate).unwrap();
        }

        writeln!(gcode, "G1 X{:.3} Y{:.3} Z{:.3}", b.x, b.y, bz).unwrap();
        last_end = Some(b);
    }

    writeln!(gcode, "G0 Z{:.3}", safe_z).unwrap();
    writeln!(gcode, "M2").unwrap();
    gcode
}
