use crate::cam::drop_cutter::{drop_ball_triangle, Triangle};
use crate::cam::scanline::{generate_adaptive_scanline, rdp_simplify_3d};
use glam::DVec3;
use rayon::prelude::*;
use rstar::{RTree, RTreeObject, AABB};
use std::f64::consts::PI;
use std::fmt::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use three_d::{vec3, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotaryPattern {
    CircularHelix,
    LengthwiseAxial,
}

#[derive(Clone, Copy, Debug)]
pub struct RotaryTriangle {
    pub v0: DVec3,
    pub v1: DVec3,
    pub v2: DVec3,
    pub tool_r: f64,
}

impl RotaryTriangle {
    pub fn new(v0: DVec3, v1: DVec3, v2: DVec3, tool_r: f64) -> Self {
        Self { v0, v1, v2, tool_r }
    }
}

/// 2D R-tree envelope [X, MaxRadialExtent] along the rotary X-axis padded by cutter radius
impl RTreeObject for RotaryTriangle {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        let min_x = self.v0.x.min(self.v1.x).min(self.v2.x) - self.tool_r;
        let max_x = self.v0.x.max(self.v1.x).max(self.v2.x) + self.tool_r;
        let max_r = self
            .v0
            .y
            .hypot(self.v0.z)
            .max(self.v1.y.hypot(self.v1.z))
            .max(self.v2.y.hypot(self.v2.z))
            + self.tool_r;
        AABB::from_corners([min_x, 0.0], [max_x, max_r])
    }
}

fn rotate_x(v: DVec3, cos_t: f64, sin_t: f64) -> DVec3 {
    DVec3::new(v.x, v.y * cos_t - v.z * sin_t, v.y * sin_t + v.z * cos_t)
}

/// Evaluates exact radial ball-nose tip distance R from the X centerline at (x, theta)
pub fn sample_rotary_point(
    tree: &RTree<RotaryTriangle>,
    x: f64,
    cos_neg_t: f64,
    sin_neg_t: f64,
    tool_r: f64,
    min_radius: f64,
    max_stock_radius: f64,
) -> f64 {
    let mut max_r = min_radius;
    let max_allowed = max_stock_radius + tool_r + 0.01;
    let query = AABB::from_point([x, 0.0]);

    for rtri in tree.locate_in_envelope_intersecting(&query) {
        let rv0 = rotate_x(rtri.v0, cos_neg_t, sin_neg_t);
        let rv1 = rotate_x(rtri.v1, cos_neg_t, sin_neg_t);
        let rv2 = rotate_x(rtri.v2, cos_neg_t, sin_neg_t);

        // Cutter approaches from +Z; ignore triangles on the underside (z < -tool_r)
        if rv0.z < -tool_r && rv1.z < -tool_r && rv2.z < -tool_r {
            continue;
        }

        let tri = Triangle::new(rv0, rv1, rv2, tool_r);
        if let Some(z_tip) = drop_ball_triangle(x, 0.0, tool_r, &tri) {
            if z_tip > max_r && z_tip <= max_allowed {
                max_r = z_tip;
            }
        }
    }

    max_r
}

pub struct RotaryOutput {
    pub gcode: String,
    pub g1_segments: Vec<(Vec3, Vec3)>,
    pub g0_segments: Vec<(Vec3, Vec3)>,
    pub est_seconds: f64,
    pub total_points: usize,
}

pub fn generate_rotary_toolpath(
    raw_tris: &[(DVec3, DVec3, DVec3)],
    x_min: f64,
    x_max: f64,
    max_stock_radius: f64,
    min_core_radius: f64,
    tool_diameter: f64,
    stepover_mm: f64,
    tolerance: f64,
    safe_clearance: f64,
    feed_rate: f64,
    plunge_rate: f64,
    rotary_gcode_mode: usize,
    pattern: RotaryPattern,
    progress: Option<&AtomicUsize>,
) -> RotaryOutput {
    let tool_r = 0.5 * tool_diameter;
    let cutoff_r = (min_core_radius - tool_r).max(0.0);

    let r_tris: Vec<RotaryTriangle> = raw_tris
        .par_iter()
        .filter_map(|&(v0, v1, v2)| {
            let max_tri_r = v0.y.hypot(v0.z).max(v1.y.hypot(v1.z)).max(v2.y.hypot(v2.z));
            if max_tri_r + tool_r >= cutoff_r {
                Some(RotaryTriangle::new(v0, v1, v2, tool_r))
            } else {
                None
            }
        })
        .collect();
    let tree = RTree::bulk_load(r_tris);

    match pattern {
        RotaryPattern::CircularHelix => generate_circular_helix(
            &tree,
            x_min,
            x_max,
            max_stock_radius,
            min_core_radius,
            tool_diameter,
            stepover_mm,
            tolerance,
            safe_clearance,
            feed_rate,
            plunge_rate,
            rotary_gcode_mode,
            progress,
        ),
        RotaryPattern::LengthwiseAxial => generate_lengthwise_axial(
            &tree,
            x_min,
            x_max,
            max_stock_radius,
            min_core_radius,
            tool_diameter,
            stepover_mm,
            tolerance,
            safe_clearance,
            feed_rate,
            plunge_rate,
            rotary_gcode_mode,
            progress,
        ),
    }
}

fn generate_circular_helix(
    tree: &RTree<RotaryTriangle>,
    x_min: f64,
    x_max: f64,
    max_stock_radius: f64,
    min_core_radius: f64,
    tool_diameter: f64,
    stepover_mm: f64,
    _tolerance: f64,
    safe_clearance: f64,
    feed_rate: f64,
    plunge_rate: f64,
    rotary_gcode_mode: usize,
    progress: Option<&AtomicUsize>,
) -> RotaryOutput {
    let tool_r = 0.5 * tool_diameter;
    let pitch = stepover_mm.max(0.05);
    let span_x = (x_max - x_min).max(0.0);
    let num_turns = (span_x / pitch).ceil().max(1.0).min(2000.0) as usize;
    let actual_pitch = if num_turns > 0 {
        span_x / (num_turns as f64)
    } else {
        0.0
    };

    let ref_r = max_stock_radius.max(tool_r).max(1.0);
    let circumference = 2.0 * PI * ref_r;
    let samples_per_rev = (circumference / (tool_diameter * 0.2).max(0.1))
        .ceil()
        .max(120.0)
        .min(720.0) as usize;

    let turns: Vec<Vec<(f64, f64, f64)>> = (0..num_turns)
        .into_par_iter()
        .map(|turn_idx| {
            let base_deg = (turn_idx as f64) * 360.0;
            let base_x = x_min + (turn_idx as f64) * actual_pitch;

            let mut pts: Vec<(f64, f64, f64)> = Vec::with_capacity(samples_per_rev + 1);
            for s in 0..=samples_per_rev {
                let frac = (s as f64) / (samples_per_rev as f64);
                let angle_deg = base_deg + frac * 360.0;
                let x = (base_x + frac * actual_pitch).clamp(x_min, x_max);
                let theta = angle_deg.to_radians();
                let r = sample_rotary_point(
                    tree,
                    x,
                    (-theta).cos(),
                    (-theta).sin(),
                    tool_r,
                    min_core_radius,
                    max_stock_radius,
                );
                pts.push((x, angle_deg, r));
            }

            if let Some(counter) = progress {
                counter.fetch_add(1, Ordering::Relaxed);
            }
            pts
        })
        .collect();

    let rotary_val = |deg: f64| -> f64 {
        match rotary_gcode_mode {
            1 => deg,
            2 => deg.to_radians() * max_stock_radius.max(1.0),
            _ => deg,
        }
    };
    let axis_letter = if rotary_gcode_mode == 0 { 'A' } else { 'Y' };

    let safe_r = max_stock_radius + safe_clearance;
    let mut gcode = String::with_capacity(turns.len() * 512);
    writeln!(gcode, "G21 G90 G17").unwrap();
    writeln!(gcode, "G0 Z{:.3}", safe_r).unwrap();
    writeln!(gcode, "G0 {}0.000", axis_letter).unwrap();

    let mut g1_segments = Vec::new();
    let mut g0_segments = Vec::new();
    let mut total_dist = 0.0;
    let mut total_points = 0;

    let polar_to_vis = |x: f64, angle_deg: f64, r: f64| -> Vec3 {
        let t = angle_deg.to_radians();
        let vis_r = r + 0.05;
        vec3(
            x as f32,
            -(vis_r * t.sin()) as f32,
            (vis_r * t.cos()) as f32,
        )
    };

    let mut prev_vis: Option<Vec3> = None;
    let mut prev_xar: Option<(f64, f64, f64)> = None;

    for (turn_idx, pts) in turns.iter().enumerate() {
        for (pt_idx, &(x, angle_deg, r)) in pts.iter().enumerate() {
            if turn_idx > 0 && pt_idx == 0 {
                continue;
            }

            total_points += 1;
            let vis = polar_to_vis(x, angle_deg, r);
            let rot_coord = rotary_val(angle_deg);

            if prev_xar.is_none() {
                writeln!(gcode, "G0 X{:.3} {}{:.3}", x, axis_letter, rot_coord).unwrap();
                writeln!(gcode, "G1 Z{:.3} F{:.0}", r, plunge_rate).unwrap();
                let safe_vis = polar_to_vis(x, angle_deg, safe_r);
                g0_segments.push((safe_vis, vis));
            } else if let Some((px, pa, pr)) = prev_xar {
                let dx = x - px;
                let dr = r - pr;
                let d_deg = (angle_deg - pa).abs();
                let avg_r = 0.5 * (r + pr);
                let da_arc = (angle_deg - pa).to_radians() * avg_r;
                let seg_mm = (dx * dx + dr * dr + da_arc * da_arc).sqrt();
                total_dist += seg_mm;

                let cmd_feed = if rotary_gcode_mode == 2 || seg_mm < 1e-6 {
                    feed_rate
                } else {
                    let gcode_delta = (dx * dx + dr * dr + d_deg * d_deg).sqrt();
                    let time_min = seg_mm / feed_rate.max(1.0);
                    (gcode_delta / time_min.max(1e-6)).clamp(30.0, 24000.0)
                };

                writeln!(
                    gcode,
                    "G1 X{:.3} {}{:.3} Z{:.3} F{:.0}",
                    x, axis_letter, rot_coord, r, cmd_feed
                )
                .unwrap();

                if let Some(pv) = prev_vis {
                    g1_segments.push((pv, vis));
                }
            }

            prev_vis = Some(vis);
            prev_xar = Some((x, angle_deg, r));
        }
    }

    if let Some((lx, la, _)) = prev_xar {
        writeln!(gcode, "G0 Z{:.3}", safe_r).unwrap();
        if let Some(pv) = prev_vis {
            g0_segments.push((pv, polar_to_vis(lx, la, safe_r)));
        }
    }
    writeln!(gcode, "M2").unwrap();

    let est_seconds = (total_dist / feed_rate.max(1.0)) * 60.0;

    RotaryOutput {
        gcode,
        g1_segments,
        g0_segments,
        est_seconds,
        total_points,
    }
}

fn generate_lengthwise_axial(
    tree: &RTree<RotaryTriangle>,
    x_min: f64,
    x_max: f64,
    max_stock_radius: f64,
    min_core_radius: f64,
    tool_diameter: f64,
    arc_stepover_mm: f64,
    tolerance: f64,
    safe_clearance: f64,
    feed_rate: f64,
    plunge_rate: f64,
    rotary_gcode_mode: usize,
    progress: Option<&AtomicUsize>,
) -> RotaryOutput {
    let tool_r = 0.5 * tool_diameter;
    let ref_r = max_stock_radius.max(tool_r).max(1.0);
    let circumference = 2.0 * PI * ref_r;
    let num_passes = (circumference / arc_stepover_mm.max(0.05))
        .ceil()
        .max(8.0)
        .min(2000.0) as usize;
    let deg_step = 360.0 / (num_passes as f64);
    let coarse_step = (tool_diameter * 0.75).max(0.4);
    let min_step = 0.05;
    let passes: Vec<(f64, Vec<(f64, f64)>)> = (0..num_passes)
        .into_par_iter()
        .map(|i| {
            let angle_deg = (i as f64) * deg_step;
            let theta = angle_deg.to_radians();
            let cos_neg = (-theta).cos();
            let sin_neg = (-theta).sin();
            let eval_r = |x: f64, _y: f64| -> f64 {
                sample_rotary_point(
                    tree,
                    x,
                    cos_neg,
                    sin_neg,
                    tool_r,
                    min_core_radius,
                    max_stock_radius,
                )
            };
            let raw_line = generate_adaptive_scanline(
                &eval_r,
                x_min,
                x_max,
                0.0,
                coarse_step,
                tolerance,
                min_step,
            );
            let simplified = rdp_simplify_3d(&raw_line, tolerance);
            let xr_pts: Vec<(f64, f64)> = simplified.into_iter().map(|p| (p.x, p.z)).collect();
            if let Some(counter) = progress {
                counter.fetch_add(1, Ordering::Relaxed);
            }
            (angle_deg, xr_pts)
        })
        .collect();
    let rotary_val = |deg: f64| -> f64 {
        match rotary_gcode_mode {
            1 => deg,
            2 => deg.to_radians() * max_stock_radius.max(1.0),
            _ => deg,
        }
    };
    let axis_letter = if rotary_gcode_mode == 0 { 'A' } else { 'Y' };
    let safe_r = max_stock_radius + safe_clearance;
    let mut gcode = String::with_capacity(passes.len() * 256);
    writeln!(gcode, "G21 G90 G17").unwrap();
    writeln!(gcode, "G0 Z{:.3}", safe_r).unwrap();
    writeln!(gcode, "G0 {}0.000", axis_letter).unwrap();
    let mut g1_segments = Vec::new();
    let mut g0_segments = Vec::new();
    let mut total_dist = 0.0;
    let mut total_points = 0;
    let polar_to_vis = |x: f64, angle_deg: f64, r: f64| -> Vec3 {
        let t = angle_deg.to_radians();
        let vis_r = r + 0.05;
        vec3(
            x as f32,
            -(vis_r * t.sin()) as f32,
            (vis_r * t.cos()) as f32,
        )
    };
    let mut prev_vis: Option<Vec3> = None;
    let mut prev_xr: Option<(f64, f64, f64)> = None;
    for (pass_idx, (angle_deg, pts)) in passes.iter().enumerate() {
        if pts.is_empty() {
            continue;
        }
        let ordered: Vec<(f64, f64)> = if pass_idx % 2 == 0 {
            pts.clone()
        } else {
            pts.iter().rev().copied().collect()
        };
        let rot_coord = rotary_val(*angle_deg);
        for (pt_idx, &(x, r)) in ordered.iter().enumerate() {
            total_points += 1;
            let vis = polar_to_vis(x, *angle_deg, r);
            if pass_idx == 0 && pt_idx == 0 {
                writeln!(gcode, "G0 X{:.3} {}{:.3}", x, axis_letter, rot_coord).unwrap();
                writeln!(gcode, "G1 Z{:.3} F{:.0}", r, plunge_rate).unwrap();
                writeln!(gcode, "F{:.0}", feed_rate).unwrap();
                let safe_vis = polar_to_vis(x, *angle_deg, safe_r);
                g0_segments.push((safe_vis, vis));
            } else if pt_idx == 0 {
                let deg_per_mm = 180.0 / (PI * r.max(1.0));
                let idx_feed = if rotary_gcode_mode == 2 {
                    feed_rate
                } else {
                    (feed_rate * deg_per_mm).clamp(60.0, 12000.0)
                };
                writeln!(
                    gcode,
                    "G1 {}{:.3} Z{:.3} F{:.0}",
                    axis_letter, rot_coord, r, idx_feed
                )
                .unwrap();
                writeln!(gcode, "F{:.0}", feed_rate).unwrap();
                if let Some(pv) = prev_vis {
                    g1_segments.push((pv, vis));
                }
            } else {
                writeln!(gcode, "G1 X{:.3} Z{:.3}", x, r).unwrap();
                if let Some(pv) = prev_vis {
                    g1_segments.push((pv, vis));
                }
            }
            if let Some((px, pa, pr)) = prev_xr {
                let dx = x - px;
                let dr = r - pr;
                let da_arc = ((angle_deg - pa).to_radians()) * (0.5 * (r + pr));
                total_dist += (dx * dx + dr * dr + da_arc * da_arc).sqrt();
            }
            prev_vis = Some(vis);
            prev_xr = Some((x, *angle_deg, r));
        }
    }
    if let Some((lx, la, _)) = prev_xr {
        writeln!(gcode, "G0 Z{:.3}", safe_r).unwrap();
        if let Some(pv) = prev_vis {
            g0_segments.push((pv, polar_to_vis(lx, la, safe_r)));
        }
    }
    writeln!(gcode, "M2").unwrap();
    let est_seconds = (total_dist / feed_rate.max(1.0)) * 60.0;
    RotaryOutput {
        gcode,
        g1_segments,
        g0_segments,
        est_seconds,
        total_points,
    }
}
