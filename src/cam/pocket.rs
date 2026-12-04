use crate::cam::grid2d::Grid2D;
use crate::cam::XyOrigin;
use glam::{DVec2, DVec3};
use std::f64::consts::PI;
use std::fmt::Write;
use std::fs;
use std::path::Path;
use three_d::{vec3, Vec3};

#[derive(Clone, Debug)]
pub struct LoadedVector2D {
    pub loops: Vec<Vec<DVec2>>,
    pub min: DVec2,
    pub max: DVec2,
}

impl LoadedVector2D {
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();

        let mut raw_loops = match ext.as_str() {
            "svg" => parse_svg_loops(path)?,
            "dxf" => parse_dxf_loops(path)?,
            _ => return Err("Unsupported 2D format (use .svg or .dxf)".into()),
        };
        // 1. Remove duplicate closing vertices so Even-Odd edge parity is exact
        for lp in &mut raw_loops {
            while lp.len() > 2 && lp.first().unwrap().distance(*lp.last().unwrap()) < 1e-5 {
                lp.pop();
            }
        }
        raw_loops.retain(|lp| lp.len() >= 3);

        if raw_loops.is_empty() {
            return Err("No closed 2D shapes found in file.".into());
        }

        let mut min = DVec2::splat(f64::INFINITY);
        let mut max = DVec2::splat(f64::NEG_INFINITY);
        for lp in &raw_loops {
            for &p in lp {
                min = min.min(p);
                max = max.max(p);
            }
        }

        Ok(Self {
            loops: raw_loops,
            min,
            max,
        })
    }

    pub fn aligned_to(&self, xy: XyOrigin) -> Self {
        let offset = match xy {
            XyOrigin::BottomLeft => self.min,
            XyOrigin::Center => 0.5 * (self.min + self.max),
        };

        let loops = self
            .loops
            .iter()
            .map(|lp| lp.iter().map(|&p| p - offset).collect())
            .collect();

        Self {
            loops,
            min: self.min - offset,
            max: self.max - offset,
        }
    }

    /// Generates 3D line segments on Z=0 so the 3D viewport displays the imported pocket outline
    pub fn preview_segments(&self) -> Vec<(Vec3, Vec3)> {
        let mut segs = Vec::new();
        for lp in &self.loops {
            if lp.len() < 2 {
                continue;
            }
            for i in 0..lp.len() {
                let a = lp[i];
                let b = lp[(i + 1) % lp.len()];
                segs.push((
                    vec3(a.x as f32, a.y as f32, 0.0),
                    vec3(b.x as f32, b.y as f32, 0.0),
                ));
            }
        }
        segs
    }
}

fn parse_svg_loops(path: &Path) -> Result<Vec<Vec<DVec2>>, String> {
    let raw_bytes = fs::read(path).map_err(|e| format!("Failed to read SVG: {e}"))?;
    let svg_text = String::from_utf8_lossy(&raw_bytes);

    let opt = usvg::Options::default();
    let tree = usvg::Tree::from_data(&raw_bytes, &opt).map_err(|e| format!("Invalid SVG: {e}"))?;

    // Inkscape uses 96 DPI CSS pixels internally unless viewBox is already in mm (1 user unit = 1 mm).
    // Check if the SVG root explicitly specifies "mm" on width/height; if so, usvg already scaled
    // tree.size() to 96 DPI pixels, so multiplying abs_transform points by (25.4 / 96.0) restores exact mm!
    let is_mm_doc = svg_text.contains("mm\"") || svg_text.contains("mm'");
    let unit_scale = if is_mm_doc { 25.4 / 96.0 } else { 1.0 };

    let doc_h = (tree.size().height() as f64) * unit_scale;
    let mut loops = Vec::new();

    fn map_pt(
        pt: usvg::tiny_skia_path::Point,
        ts: usvg::Transform,
        scale: f64,
        doc_h: f64,
    ) -> DVec2 {
        let mut p = pt;
        ts.map_point(&mut p);
        let x = (p.x as f64) * scale;
        let y = doc_h - (p.y as f64) * scale;
        DVec2::new(x, y)
    }

    fn collect_group(group: &usvg::Group, scale: f64, doc_h: f64, out: &mut Vec<Vec<DVec2>>) {
        for node in group.children() {
            match node {
                usvg::Node::Group(g) => collect_group(g, scale, doc_h, out),
                usvg::Node::Path(p) => {
                    let ts = p.abs_transform();
                    let mut current: Vec<DVec2> = Vec::new();
                    let mut last_pt = DVec2::ZERO;

                    for seg in p.data().segments() {
                        match seg {
                            usvg::tiny_skia_path::PathSegment::MoveTo(pt) => {
                                if current.len() >= 3 {
                                    out.push(std::mem::take(&mut current));
                                } else {
                                    current.clear();
                                }
                                let v = map_pt(pt, ts, scale, doc_h);
                                current.push(v);
                                last_pt = v;
                            }
                            usvg::tiny_skia_path::PathSegment::LineTo(pt) => {
                                let v = map_pt(pt, ts, scale, doc_h);
                                current.push(v);
                                last_pt = v;
                            }
                            usvg::tiny_skia_path::PathSegment::QuadTo(p1, p2) => {
                                let c1 = map_pt(p1, ts, scale, doc_h);
                                let c2 = map_pt(p2, ts, scale, doc_h);
                                for step in 1..=12 {
                                    let t = (step as f64) / 12.0;
                                    let mt = 1.0 - t;
                                    let v =
                                        last_pt * (mt * mt) + c1 * (2.0 * mt * t) + c2 * (t * t);
                                    current.push(v);
                                }
                                last_pt = c2;
                            }
                            usvg::tiny_skia_path::PathSegment::CubicTo(p1, p2, p3) => {
                                let c1 = map_pt(p1, ts, scale, doc_h);
                                let c2 = map_pt(p2, ts, scale, doc_h);
                                let c3 = map_pt(p3, ts, scale, doc_h);
                                for step in 1..=16 {
                                    let t = (step as f64) / 16.0;
                                    let mt = 1.0 - t;
                                    let v = last_pt * (mt * mt * mt)
                                        + c1 * (3.0 * mt * mt * t)
                                        + c2 * (3.0 * mt * t * t)
                                        + c3 * (t * t * t);
                                    current.push(v);
                                }
                                last_pt = c3;
                            }
                            usvg::tiny_skia_path::PathSegment::Close => {
                                if current.len() >= 3 {
                                    out.push(std::mem::take(&mut current));
                                }
                                current.clear();
                            }
                        }
                    }
                    if current.len() >= 3 {
                        out.push(current);
                    }
                }
                _ => {}
            }
        }
    }

    collect_group(tree.root(), unit_scale, doc_h, &mut loops);
    Ok(loops)
}

fn parse_dxf_loops(path: &Path) -> Result<Vec<Vec<DVec2>>, String> {
    let drawing = dxf::Drawing::load_file(path).map_err(|e| format!("Invalid DXF: {e}"))?;
    let mut loops: Vec<Vec<DVec2>> = Vec::new();
    let mut open_segs: Vec<(DVec2, DVec2)> = Vec::new();

    for entity in drawing.entities() {
        match &entity.specific {
            dxf::entities::EntityType::LwPolyline(poly) => {
                let pts: Vec<DVec2> = poly.vertices.iter().map(|v| DVec2::new(v.x, v.y)).collect();
                if pts.len() >= 3 {
                    loops.push(pts);
                }
            }
            dxf::entities::EntityType::Polyline(poly) => {
                let pts: Vec<DVec2> = poly
                    .vertices()
                    .map(|v| DVec2::new(v.location.x, v.location.y))
                    .collect();
                if pts.len() >= 3 {
                    loops.push(pts);
                }
            }
            dxf::entities::EntityType::Circle(c) => {
                let center = DVec2::new(c.center.x, c.center.y);
                let r = c.radius;
                let segs = 64;
                let pts = (0..segs)
                    .map(|i| {
                        let a = 2.0 * PI * (i as f64) / (segs as f64);
                        center + DVec2::new(r * a.cos(), r * a.sin())
                    })
                    .collect();
                loops.push(pts);
            }
            dxf::entities::EntityType::Line(l) => {
                open_segs.push((DVec2::new(l.p1.x, l.p1.y), DVec2::new(l.p2.x, l.p2.y)));
            }
            dxf::entities::EntityType::Arc(arc) => {
                let center = DVec2::new(arc.center.x, arc.center.y);
                let r = arc.radius;
                let a0 = arc.start_angle.to_radians();
                let mut a1 = arc.end_angle.to_radians();
                if a1 < a0 {
                    a1 += 2.0 * PI;
                }
                let steps = (((a1 - a0) / (PI / 24.0)).ceil() as usize).max(4);
                let mut prev = center + DVec2::new(r * a0.cos(), r * a0.sin());
                for i in 1..=steps {
                    let a = a0 + (a1 - a0) * (i as f64) / (steps as f64);
                    let curr = center + DVec2::new(r * a.cos(), r * a.sin());
                    open_segs.push((prev, curr));
                    prev = curr;
                }
            }
            _ => {}
        }
    }

    // Stitch loose LINE / ARC segments into closed loops
    let mut used = vec![false; open_segs.len()];
    for i in 0..open_segs.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut chain = vec![open_segs[i].0, open_segs[i].1];
        loop {
            let tail = *chain.last().unwrap();
            let mut found = None;
            for (j, &(a, b)) in open_segs.iter().enumerate() {
                if used[j] {
                    continue;
                }
                if a.distance(tail) < 1e-3 {
                    found = Some((j, b));
                    break;
                } else if b.distance(tail) < 1e-3 {
                    found = Some((j, a));
                    break;
                }
            }
            if let Some((j, next_pt)) = found {
                used[j] = true;
                chain.push(next_pt);
            } else {
                break;
            }
        }
        if chain.len() >= 3 && chain.first().unwrap().distance(*chain.last().unwrap()) < 1e-2 {
            chain.pop();
            if chain.len() >= 3 {
                loops.push(chain);
            }
        }
    }
    Ok(loops)
}
pub fn generate_2d_pocket_toolpath(
    vec2d: &LoadedVector2D,
    tool_diameter: f64,
    stepover: f64,
    target_depth: f64,
    stepdown: f64,
    grid_step: f64,
    safe_z: f64,
    feed_rate: f64,
    plunge_rate: f64,
) -> (Vec<Vec<DVec3>>, String) {
    let tool_r = 0.5 * tool_diameter;
    let so = stepover.max(0.05);
    let sd = stepdown.max(0.05);
    let depth = target_depth.abs().max(0.01);
    let grid = Grid2D::new(vec2d.min, vec2d.max, grid_step, grid_step * 3.0);
    let obstacle = grid.rasterize_pocket_obstacles(&vec2d.loops);
    let dist_mm = grid.compute_distance_field_mm(&obstacle);
    let max_dist = dist_mm.iter().copied().fold(0.0_f64, f64::max);
    // Extract single-layer 2D offset contours starting at tool_r inward from pocket walls
    let mut layer_contours: Vec<Vec<DVec2>> = Vec::new();
    let mut d_thresh = tool_r;
    while d_thresh <= max_dist {
        let mut contours = grid.extract_iso_contours(&dist_mm, d_thresh);
        layer_contours.append(&mut contours);
        d_thresh += so;
    }
    // Nearest-neighbor ordering for the 2D layer
    let mut ordered_2d = Vec::with_capacity(layer_contours.len());
    let mut current_pos = DVec2::ZERO;
    while !layer_contours.is_empty() {
        let mut best_idx = 0;
        let mut best_dist = f64::INFINITY;
        for (i, lp) in layer_contours.iter().enumerate() {
            if let Some(&first) = lp.first() {
                let d = first.distance_squared(current_pos);
                if d < best_dist {
                    best_dist = d;
                    best_idx = i;
                }
            }
        }
        let chosen = layer_contours.swap_remove(best_idx);
        if let Some(&last) = chosen.last() {
            current_pos = last;
        }
        ordered_2d.push(chosen);
    }
    // Build descending Z passes from 0.0 down to -depth
    let mut z_levels = Vec::new();
    let mut z = -sd;
    while z > -depth + 1e-6 {
        z_levels.push(z);
        z -= sd;
    }
    if z_levels
        .last()
        .map_or(true, |&last| (last + depth).abs() > 1e-4)
    {
        z_levels.push(-depth);
    }
    let mut all_loops_3d: Vec<Vec<DVec3>> = Vec::new();
    for &level_z in &z_levels {
        for lp in &ordered_2d {
            let loop_3d: Vec<DVec3> = lp.iter().map(|p| DVec3::new(p.x, p.y, level_z)).collect();
            all_loops_3d.push(loop_3d);
        }
    }
    // Emit G-code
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
