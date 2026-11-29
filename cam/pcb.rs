use crate::cam::grid2d::Grid2D;
use crate::cam::XyOrigin;
use glam::{DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt::Write;
use std::fs;
use std::path::Path;
use three_d::{vec3, Vec3};

pub type Loop2D = Vec<DVec2>;
pub type Loop3D = Vec<DVec3>;
pub type Seg3D = (Vec3, Vec3);

#[derive(Clone, Debug)]
enum CopperPrimitive {
    Circle {
        center: DVec2,
        radius: f64,
    },
    Rect {
        center: DVec2,
        half_w: f64,
        half_h: f64,
    },
    Capsule {
        a: DVec2,
        b: DVec2,
        radius: f64,
    },
    Polygon {
        pts: Loop2D,
    },
}

impl CopperPrimitive {
    fn bounds(&self) -> (DVec2, DVec2) {
        match self {
            CopperPrimitive::Circle { center, radius } => {
                let r = DVec2::splat(*radius);
                (*center - r, *center + r)
            }
            CopperPrimitive::Rect {
                center,
                half_w,
                half_h,
            } => {
                let h = DVec2::new(*half_w, *half_h);
                (*center - h, *center + h)
            }
            CopperPrimitive::Capsule { a, b, radius } => {
                let r = DVec2::splat(*radius);
                (a.min(*b) - r, a.max(*b) + r)
            }
            CopperPrimitive::Polygon { pts } => {
                let mut min = DVec2::splat(f64::INFINITY);
                let mut max = DVec2::splat(f64::NEG_INFINITY);
                for &p in pts {
                    min = min.min(p);
                    max = max.max(p);
                }
                (min, max)
            }
        }
    }

    fn shift_and_mirror(&self, offset: DVec2, mirror_x: bool, max_x: f64) -> Self {
        let map_p = |p: DVec2| -> DVec2 {
            let x = if mirror_x { max_x - p.x } else { p.x };
            DVec2::new(x, p.y) - offset
        };
        match self {
            CopperPrimitive::Circle { center, radius } => CopperPrimitive::Circle {
                center: map_p(*center),
                radius: *radius,
            },
            CopperPrimitive::Rect {
                center,
                half_w,
                half_h,
            } => CopperPrimitive::Rect {
                center: map_p(*center),
                half_w: *half_w,
                half_h: *half_h,
            },
            CopperPrimitive::Capsule { a, b, radius } => CopperPrimitive::Capsule {
                a: map_p(*a),
                b: map_p(*b),
                radius: *radius,
            },
            CopperPrimitive::Polygon { pts } => CopperPrimitive::Polygon {
                pts: pts.iter().map(|&p| map_p(p)).collect(),
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoadedPcbCopper {
    primitives: Vec<CopperPrimitive>,
    pub raw_min: DVec2,
    pub raw_max: DVec2,
    pub min: DVec2,
    pub max: DVec2,
}

impl LoadedPcbCopper {
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();

        let primitives = match ext.as_str() {
            "svg" => parse_svg_copper(path)?,
            "gbr" | "gtl" | "gbl" | "gm1" | "gko" => parse_gerber_copper(path)?,
            _ => return Err("Use a KiCad Gerber (.gbr/.gtl/.gbl) or Inkscape .svg file.".into()),
        };

        if primitives.is_empty() {
            return Err("No copper traces or pads found in file.".into());
        }

        let mut raw_min = DVec2::splat(f64::INFINITY);
        let mut raw_max = DVec2::splat(f64::NEG_INFINITY);
        for prim in &primitives {
            let (pmin, pmax) = prim.bounds();
            raw_min = raw_min.min(pmin);
            raw_max = raw_max.max(pmax);
        }

        Ok(Self {
            primitives,
            raw_min,
            raw_max,
            min: raw_min,
            max: raw_max,
        })
    }

    pub fn aligned_to(&self, xy: XyOrigin, mirror_x: bool) -> Self {
        let min_x = if mirror_x { 0.0 } else { self.raw_min.x };
        let max_x = if mirror_x {
            self.raw_max.x - self.raw_min.x
        } else {
            self.raw_max.x
        };
        let min_y = self.raw_min.y;
        let max_y = self.raw_max.y;

        let offset = match xy {
            XyOrigin::BottomLeft => DVec2::new(min_x, min_y),
            XyOrigin::Center => DVec2::new(0.5 * (min_x + max_x), 0.5 * (min_y + max_y)),
        };

        let primitives = self
            .primitives
            .iter()
            .map(|p| p.shift_and_mirror(offset, mirror_x, self.raw_max.x))
            .collect();

        let new_min = DVec2::new(min_x, min_y) - offset;
        let new_max = DVec2::new(max_x, max_y) - offset;

        Self {
            primitives,
            raw_min: self.raw_min,
            raw_max: self.raw_max,
            min: new_min,
            max: new_max,
        }
    }

    pub fn preview_segments(&self) -> Vec<Seg3D> {
        let mut segs = Vec::new();
        for prim in &self.primitives {
            match prim {
                CopperPrimitive::Capsule { a, b, .. } => {
                    segs.push((
                        vec3(a.x as f32, a.y as f32, 0.0),
                        vec3(b.x as f32, b.y as f32, 0.0),
                    ));
                }
                CopperPrimitive::Circle { center, radius } => {
                    let steps = 16;
                    for i in 0..steps {
                        let a0 = 2.0 * PI * (i as f64) / (steps as f64);
                        let a1 = 2.0 * PI * ((i + 1) as f64) / (steps as f64);
                        let p0 = *center + DVec2::new(radius * a0.cos(), radius * a0.sin());
                        let p1 = *center + DVec2::new(radius * a1.cos(), radius * a1.sin());
                        segs.push((
                            vec3(p0.x as f32, p0.y as f32, 0.0),
                            vec3(p1.x as f32, p1.y as f32, 0.0),
                        ));
                    }
                }
                CopperPrimitive::Rect {
                    center,
                    half_w,
                    half_h,
                } => {
                    let c0 = *center + DVec2::new(-half_w, -half_h);
                    let c1 = *center + DVec2::new(*half_w, -half_h);
                    let c2 = *center + DVec2::new(*half_w, *half_h);
                    let c3 = *center + DVec2::new(-half_w, *half_h);
                    for (p0, p1) in [(c0, c1), (c1, c2), (c2, c3), (c3, c0)] {
                        segs.push((
                            vec3(p0.x as f32, p0.y as f32, 0.0),
                            vec3(p1.x as f32, p1.y as f32, 0.0),
                        ));
                    }
                }
                CopperPrimitive::Polygon { pts } => {
                    for i in 0..pts.len() {
                        if let (Some(&p0), Some(&p1)) = (pts.get(i), pts.get((i + 1) % pts.len())) {
                            segs.push((
                                vec3(p0.x as f32, p0.y as f32, 0.0),
                                vec3(p1.x as f32, p1.y as f32, 0.0),
                            ));
                        }
                    }
                }
            }
        }
        segs
    }
}

#[derive(Clone, Copy, Debug)]
enum ApertureShape {
    Circle(f64),
    Rect(f64, f64),
    Obround(f64, f64),
}
fn eval_macro_expr(expr: &str, args: &[f64]) -> f64 {
    let mut s = expr.trim().replace('x', "*").replace('X', "*");
    for i in (1..=args.len()).rev() {
        let token = format!("${}", i);
        if let Some(&val) = args.get(i - 1) {
            if s.contains(&token) {
                s = s.replace(&token, &format!("({:.8})", val));
            }
        }
    }
    eval_simple_math(&s).unwrap_or(0.0)
}

fn eval_simple_math(expr: &str) -> Option<f64> {
    let s = expr.trim();
    if s.is_empty() {
        return None;
    }
    if s.starts_with('(') && s.ends_with(')') {
        let mut depth = 0;
        let mut fully_wrapped = true;
        for (idx, ch) in s.char_indices() {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
                if depth == 0 && idx + ch.len_utf8() < s.len() {
                    fully_wrapped = false;
                    break;
                }
            }
        }
        if fully_wrapped {
            return eval_simple_math(s.get(1..s.len() - 1).unwrap_or(""));
        }
    }

    let mut depth = 0;
    let bytes = s.as_bytes();
    for i in (1..bytes.len()).rev() {
        match bytes.get(i).copied() {
            Some(b')') => depth += 1,
            Some(b'(') => depth -= 1,
            Some(b'+') if depth == 0 => {
                let lhs = eval_simple_math(s.get(..i).unwrap_or(""))?;
                let rhs = eval_simple_math(s.get(i + 1..).unwrap_or(""))?;
                return Some(lhs + rhs);
            }
            Some(b'-') if depth == 0 => {
                let prev = s
                    .get(..i)
                    .unwrap_or("")
                    .trim_end()
                    .as_bytes()
                    .last()
                    .copied();
                if !matches!(
                    prev,
                    Some(b'*') | Some(b'/') | Some(b'+') | Some(b'-') | None
                ) {
                    let lhs = eval_simple_math(s.get(..i).unwrap_or(""))?;
                    let rhs = eval_simple_math(s.get(i + 1..).unwrap_or(""))?;
                    return Some(lhs - rhs);
                }
            }
            _ => {}
        }
    }

    depth = 0;
    for i in (1..bytes.len()).rev() {
        match bytes.get(i).copied() {
            Some(b')') => depth += 1,
            Some(b'(') => depth -= 1,
            Some(b'*') if depth == 0 => {
                let lhs = eval_simple_math(s.get(..i).unwrap_or(""))?;
                let rhs = eval_simple_math(s.get(i + 1..).unwrap_or(""))?;
                return Some(lhs * rhs);
            }
            Some(b'/') if depth == 0 => {
                let lhs = eval_simple_math(s.get(..i).unwrap_or(""))?;
                let rhs = eval_simple_math(s.get(i + 1..).unwrap_or(""))?;
                return if rhs.abs() > 1e-12 {
                    Some(lhs / rhs)
                } else {
                    Some(0.0)
                };
            }
            _ => {}
        }
    }

    let parsed: Result<f64, _> = s.parse();
    parsed.ok()
}

fn resolve_macro_bounds(macro_body: &str, args: &[f64]) -> (f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for block in macro_body.split('*') {
        let b = block.trim();
        if b.is_empty() || b.starts_with('0') || b.starts_with('$') {
            continue;
        }
        let parts: Vec<&str> = b.split(',').collect();
        let prim_res: Result<i32, _> = parts.first().unwrap_or(&"").trim().parse();
        let prim_code = prim_res.unwrap_or(-1);
        match prim_code {
            1 if parts.len() >= 5 => {
                let r = 0.5 * eval_macro_expr(parts.get(2).unwrap_or(&"0"), args).abs();
                let cx = eval_macro_expr(parts.get(3).unwrap_or(&"0"), args);
                let cy = eval_macro_expr(parts.get(4).unwrap_or(&"0"), args);
                min_x = min_x.min(cx - r);
                max_x = max_x.max(cx + r);
                min_y = min_y.min(cy - r);
                max_y = max_y.max(cy + r);
            }
            4 if parts.len() >= 5 => {
                let n_verts = eval_macro_expr(parts.get(2).unwrap_or(&"0"), args).round() as usize;
                let rot_deg = parts
                    .get(3 + (n_verts + 1) * 2)
                    .map(|s| eval_macro_expr(s, args))
                    .unwrap_or(0.0);
                let (sin_r, cos_r) = rot_deg.to_radians().sin_cos();
                for v in 0..=n_verts {
                    let xi = 3 + v * 2;
                    let yi = xi + 1;
                    if let (Some(&xs), Some(&ys)) = (parts.get(xi), parts.get(yi)) {
                        let px = eval_macro_expr(xs, args);
                        let py = eval_macro_expr(ys, args);
                        let rx = px * cos_r - py * sin_r;
                        let ry = px * sin_r + py * cos_r;
                        min_x = min_x.min(rx);
                        max_x = max_x.max(rx);
                        min_y = min_y.min(ry);
                        max_y = max_y.max(ry);
                    }
                }
            }
            20 | 2 if parts.len() >= 7 => {
                let half_w = 0.5 * eval_macro_expr(parts.get(2).unwrap_or(&"0"), args).abs();
                let x1 = eval_macro_expr(parts.get(3).unwrap_or(&"0"), args);
                let y1 = eval_macro_expr(parts.get(4).unwrap_or(&"0"), args);
                let x2 = eval_macro_expr(parts.get(5).unwrap_or(&"0"), args);
                let y2 = eval_macro_expr(parts.get(6).unwrap_or(&"0"), args);
                min_x = min_x.min(x1.min(x2) - half_w);
                max_x = max_x.max(x1.max(x2) + half_w);
                min_y = min_y.min(y1.min(y2) - half_w);
                max_y = max_y.max(y1.max(y2) + half_w);
            }
            21 if parts.len() >= 6 => {
                let hw = 0.5 * eval_macro_expr(parts.get(2).unwrap_or(&"0"), args).abs();
                let hh = 0.5 * eval_macro_expr(parts.get(3).unwrap_or(&"0"), args).abs();
                let cx = eval_macro_expr(parts.get(4).unwrap_or(&"0"), args);
                let cy = eval_macro_expr(parts.get(5).unwrap_or(&"0"), args);
                let rot_deg = parts
                    .get(6)
                    .map(|s| eval_macro_expr(s, args))
                    .unwrap_or(0.0);
                let (sin_r, cos_r) = rot_deg.to_radians().sin_cos();
                for (dx, dy) in [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)] {
                    let rx = cx + dx * cos_r - dy * sin_r;
                    let ry = cy + dx * sin_r + dy * cos_r;
                    min_x = min_x.min(rx);
                    max_x = max_x.max(rx);
                    min_y = min_y.min(ry);
                    max_y = max_y.max(ry);
                }
            }
            _ => {}
        }
    }

    if min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite() {
        ((max_x - min_x).max(0.05), (max_y - min_y).max(0.05))
    } else {
        (0.4, 0.4)
    }
}

fn parse_gerber_copper(path: &Path) -> Result<Vec<CopperPrimitive>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Failed to read Gerber: {e}"))?;

    let mut is_inch = false;
    let mut x_dec: usize = 6;
    let mut y_dec: usize = 6;
    let mut macros: HashMap<String, String> = HashMap::new();
    let mut apertures: HashMap<i32, ApertureShape> = HashMap::new();
    let mut current_ap: i32 = 10;
    let mut cur_x: f64 = 0.0;
    let mut cur_y: f64 = 0.0;
    let mut primitives: Vec<CopperPrimitive> = Vec::new();
    let mut region_mode = false;
    let mut region_pts: Loop2D = Vec::new();

    let mut in_ext_block = false;
    let mut ext_buf = String::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if in_ext_block || line.starts_with('%') {
            if !in_ext_block {
                ext_buf.clear();
                let after_open = line.trim_start_matches('%');
                if let Some(before_close) = after_open.strip_suffix('%') {
                    ext_buf.push_str(before_close);
                } else {
                    ext_buf.push_str(after_open);
                    in_ext_block = true;
                    continue;
                }
            } else if let Some(before_close) = line.strip_suffix('%') {
                ext_buf.push_str(before_close);
                in_ext_block = false;
            } else {
                ext_buf.push_str(line);
                continue;
            }

            let clean = ext_buf.trim().trim_end_matches('*');
            if clean == "MOIN" {
                is_inch = true;
            } else if clean == "MOMM" {
                is_inch = false;
            } else if let Some(fs_spec) = clean.strip_prefix("FSLA") {
                if let Some(x_pos) = fs_spec.find('X') {
                    if let Some(d_char) = fs_spec.chars().nth(x_pos + 2) {
                        x_dec = d_char.to_digit(10).unwrap_or(6) as usize;
                    }
                }
                if let Some(y_pos) = fs_spec.find('Y') {
                    if let Some(d_char) = fs_spec.chars().nth(y_pos + 2) {
                        y_dec = d_char.to_digit(10).unwrap_or(6) as usize;
                    }
                }
            } else if let Some(am_spec) = clean.strip_prefix("AM") {
                if let Some((name, body)) = am_spec.split_once('*') {
                    macros.insert(name.trim().to_string(), body.to_string());
                }
            } else if let Some(add_spec) = clean.strip_prefix("ADD") {
                let digits_end = add_spec
                    .find(|c: char| !c.is_ascii_digit())
                    .unwrap_or(add_spec.len());
                let code_res: Result<i32, _> = add_spec.get(..digits_end).unwrap_or("").parse();
                if let Ok(code) = code_res {
                    let rest = add_spec.get(digits_end..).unwrap_or("");
                    let unit_mul = if is_inch { 25.4 } else { 1.0 };
                    if let Some(params_str) = rest.strip_prefix("C,") {
                        let first_param = params_str.split('X').next().unwrap_or("0");
                        let dia_val: f64 = first_param.parse().unwrap_or(0.0);
                        apertures.insert(code, ApertureShape::Circle(dia_val * unit_mul));
                    } else if let Some(params_str) = rest.strip_prefix("R,") {
                        let mut parts = params_str.split('X');
                        let w_val: f64 = parts.next().unwrap_or("0").parse().unwrap_or(0.0);
                        let h_val: f64 = parts.next().unwrap_or("0").parse().unwrap_or(w_val);
                        apertures.insert(
                            code,
                            ApertureShape::Rect(w_val * unit_mul, h_val * unit_mul),
                        );
                    } else if let Some(params_str) = rest.strip_prefix("O,") {
                        let mut parts = params_str.split('X');
                        let w_val: f64 = parts.next().unwrap_or("0").parse().unwrap_or(0.0);
                        let h_val: f64 = parts.next().unwrap_or("0").parse().unwrap_or(w_val);
                        apertures.insert(
                            code,
                            ApertureShape::Obround(w_val * unit_mul, h_val * unit_mul),
                        );
                    } else if let Some(params_str) = rest.strip_prefix("P,") {
                        let first_param = params_str.split('X').next().unwrap_or("0");
                        let dia_val: f64 = first_param.parse().unwrap_or(0.0);
                        apertures.insert(code, ApertureShape::Circle(dia_val * unit_mul));
                    } else {
                        let (macro_name, params_str) = rest.split_once(',').unwrap_or((rest, ""));
                        let mut args: Vec<f64> = Vec::new();
                        if !params_str.is_empty() {
                            for p in params_str.split('X') {
                                let val_res: Result<f64, _> = p.trim().parse();
                                args.push(val_res.unwrap_or(0.0));
                            }
                        }
                        if let Some(body) = macros.get(macro_name.trim()) {
                            let (w_val, h_val) = resolve_macro_bounds(body, &args);
                            apertures.insert(
                                code,
                                ApertureShape::Rect(w_val * unit_mul, h_val * unit_mul),
                            );
                        }
                    }
                }
            }
            continue;
        }

        for cmd in line.split('*') {
            let c = cmd.trim();
            if c.is_empty() || c.starts_with("G04") {
                continue;
            }
            if c == "G36" {
                region_mode = true;
                region_pts.clear();
                continue;
            }
            if c == "G37" {
                if region_pts.len() >= 3 {
                    primitives.push(CopperPrimitive::Polygon {
                        pts: std::mem::take(&mut region_pts),
                    });
                }
                region_mode = false;
                continue;
            }
            if let Some(d_str) = c.strip_prefix('D') {
                let d_res: Result<i32, _> = d_str.parse();
                if let Ok(d_code) = d_res {
                    if d_code >= 10 {
                        current_ap = d_code;
                        continue;
                    }
                }
            }
            if let Some(d_str) = c.strip_prefix("G54D") {
                let d_res: Result<i32, _> = d_str.parse();
                if let Ok(d_code) = d_res {
                    current_ap = d_code;
                    continue;
                }
            }

            let unit_mul = if is_inch { 25.4 } else { 1.0 };
            let mut next_x = cur_x;
            let mut next_y = cur_y;
            let mut op_d = 0;

            if let Some(x_idx) = c.find('X') {
                let tail = c.get(x_idx + 1..).unwrap_or("");
                let end = tail
                    .find(|ch: char| ch != '-' && ch != '+' && !ch.is_ascii_digit())
                    .unwrap_or(tail.len());
                let raw_res: Result<f64, _> = tail.get(..end).unwrap_or("").parse();
                if let Ok(raw_v) = raw_res {
                    next_x = (raw_v / 10_f64.powi(x_dec as i32)) * unit_mul;
                }
            }
            if let Some(y_idx) = c.find('Y') {
                let tail = c.get(y_idx + 1..).unwrap_or("");
                let end = tail
                    .find(|ch: char| ch != '-' && ch != '+' && !ch.is_ascii_digit())
                    .unwrap_or(tail.len());
                let raw_res: Result<f64, _> = tail.get(..end).unwrap_or("").parse();
                if let Ok(raw_v) = raw_res {
                    next_y = (raw_v / 10_f64.powi(y_dec as i32)) * unit_mul;
                }
            }
            if c.ends_with("D01") || c.ends_with("D1") {
                op_d = 1;
            } else if c.ends_with("D02") || c.ends_with("D2") {
                op_d = 2;
            } else if c.ends_with("D03") || c.ends_with("D3") {
                op_d = 3;
            }

            let p0 = DVec2::new(cur_x, cur_y);
            let p1 = DVec2::new(next_x, next_y);

            if region_mode {
                if op_d == 2 {
                    if region_pts.len() >= 3 {
                        primitives.push(CopperPrimitive::Polygon {
                            pts: std::mem::take(&mut region_pts),
                        });
                    }
                    region_pts.clear();
                    region_pts.push(p1);
                } else if op_d == 1 {
                    if region_pts.is_empty() {
                        region_pts.push(p0);
                    }
                    region_pts.push(p1);
                }
            } else {
                let ap = apertures
                    .get(&current_ap)
                    .copied()
                    .unwrap_or(ApertureShape::Circle(0.2));
                match op_d {
                    1 => {
                        let r = match ap {
                            ApertureShape::Circle(d) => 0.5 * d,
                            ApertureShape::Rect(w, h) | ApertureShape::Obround(w, h) => {
                                0.5 * w.min(h)
                            }
                        };
                        primitives.push(CopperPrimitive::Capsule {
                            a: p0,
                            b: p1,
                            radius: r.max(0.02),
                        });
                    }
                    3 => match ap {
                        ApertureShape::Circle(d) => {
                            primitives.push(CopperPrimitive::Circle {
                                center: p1,
                                radius: (0.5 * d).max(0.02),
                            });
                        }
                        ApertureShape::Rect(w, h) => {
                            primitives.push(CopperPrimitive::Rect {
                                center: p1,
                                half_w: (0.5 * w).max(0.02),
                                half_h: (0.5 * h).max(0.02),
                            });
                        }
                        ApertureShape::Obround(w, h) => {
                            if w >= h {
                                let r = (0.5 * h).max(0.02);
                                let half_span = (0.5 * (w - h)).max(0.0);
                                primitives.push(CopperPrimitive::Capsule {
                                    a: p1 - DVec2::new(half_span, 0.0),
                                    b: p1 + DVec2::new(half_span, 0.0),
                                    radius: r,
                                });
                            } else {
                                let r = (0.5 * w).max(0.02);
                                let half_span = (0.5 * (h - w)).max(0.0);
                                primitives.push(CopperPrimitive::Capsule {
                                    a: p1 - DVec2::new(0.0, half_span),
                                    b: p1 + DVec2::new(0.0, half_span),
                                    radius: r,
                                });
                            }
                        }
                    },
                    _ => {}
                }
            }
            cur_x = next_x;
            cur_y = next_y;
        }
    }
    Ok(primitives)
}

fn parse_svg_copper(path: &Path) -> Result<Vec<CopperPrimitive>, String> {
    let raw_bytes = fs::read(path).map_err(|e| format!("Failed to read SVG: {e}"))?;
    let svg_text = String::from_utf8_lossy(&raw_bytes);
    let opt = usvg::Options::default();
    let tree = usvg::Tree::from_data(&raw_bytes, &opt).map_err(|e| format!("Invalid SVG: {e}"))?;
    let is_mm_doc = svg_text.contains(r#"mm""#) || svg_text.contains("mm'");
    let unit_scale = if is_mm_doc { 25.4 / 96.0 } else { 1.0 };
    let doc_h = (tree.size().height() as f64) * unit_scale;
    let mut primitives: Vec<CopperPrimitive> = Vec::new();
    fn map_pt(
        pt: usvg::tiny_skia_path::Point,
        ts: usvg::Transform,
        scale: f64,
        doc_h: f64,
    ) -> DVec2 {
        let mut p = pt;
        ts.map_point(&mut p);
        DVec2::new((p.x as f64) * scale, doc_h - (p.y as f64) * scale)
    }
    fn collect(group: &usvg::Group, scale: f64, doc_h: f64, out: &mut Vec<CopperPrimitive>) {
        for node in group.children() {
            match node {
                usvg::Node::Group(g) => collect(g, scale, doc_h, out),
                usvg::Node::Path(p) => {
                    let ts = p.abs_transform();
                    let stroke_r = p
                        .stroke()
                        .map(|s| 0.5 * (s.width().get() as f64) * scale)
                        .unwrap_or(0.0);
                    let has_fill = p.fill().is_some();
                    let mut current: Loop2D = Vec::new();
                    let mut last_pt = DVec2::ZERO;
                    for seg in p.data().segments() {
                        match seg {
                            usvg::tiny_skia_path::PathSegment::MoveTo(pt) => {
                                flush_svg_path(&mut current, has_fill, stroke_r, out);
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
                                for step in 1..=10 {
                                    let t = (step as f64) / 10.0;
                                    let mt = 1.0 - t;
                                    current.push(
                                        last_pt * (mt * mt) + c1 * (2.0 * mt * t) + c2 * (t * t),
                                    );
                                }
                                last_pt = c2;
                            }
                            usvg::tiny_skia_path::PathSegment::CubicTo(p1, p2, p3) => {
                                let c1 = map_pt(p1, ts, scale, doc_h);
                                let c2 = map_pt(p2, ts, scale, doc_h);
                                let c3 = map_pt(p3, ts, scale, doc_h);
                                for step in 1..=14 {
                                    let t = (step as f64) / 14.0;
                                    let mt = 1.0 - t;
                                    current.push(
                                        last_pt * (mt * mt * mt)
                                            + c1 * (3.0 * mt * mt * t)
                                            + c2 * (3.0 * mt * t * t)
                                            + c3 * (t * t * t),
                                    );
                                }
                                last_pt = c3;
                            }
                            usvg::tiny_skia_path::PathSegment::Close => {
                                if has_fill && current.len() >= 3 {
                                    out.push(CopperPrimitive::Polygon {
                                        pts: std::mem::take(&mut current),
                                    });
                                } else {
                                    flush_svg_path(&mut current, false, stroke_r, out);
                                }
                            }
                        }
                    }
                    flush_svg_path(&mut current, has_fill, stroke_r, out);
                }
                _ => {}
            }
        }
    }
    fn flush_svg_path(
        pts: &mut Loop2D,
        has_fill: bool,
        stroke_r: f64,
        out: &mut Vec<CopperPrimitive>,
    ) {
        if pts.len() >= 3 && has_fill {
            out.push(CopperPrimitive::Polygon {
                pts: std::mem::take(pts),
            });
            return;
        }
        if pts.len() >= 2 && stroke_r > 1e-4 {
            for w in pts.windows(2) {
                if let (Some(&a), Some(&b)) = (w.first(), w.get(1)) {
                    out.push(CopperPrimitive::Capsule {
                        a,
                        b,
                        radius: stroke_r,
                    });
                }
            }
        }
        pts.clear();
    }
    collect(tree.root(), unit_scale, doc_h, &mut primitives);
    Ok(primitives)
}

pub fn effective_vbit_width(tip_dia: f64, angle_deg: f64, cut_depth: f64) -> f64 {
    let half_rad = (0.5 * angle_deg.clamp(5.0, 120.0)).to_radians();
    tip_dia.max(0.01) + 2.0 * cut_depth.abs() * half_rad.tan()
}
pub fn generate_pcb_isolation_toolpath(
    pcb: &LoadedPcbCopper,
    tip_dia: f64,
    v_angle_deg: f64,
    cut_depth: f64,
    num_passes: usize,
    pass_overlap: f64,
    grid_step: f64,
    safe_z: f64,
    feed_rate: f64,
    plunge_rate: f64,
) -> (Vec<Loop3D>, String) {
    let cut_width = effective_vbit_width(tip_dia, v_angle_deg, cut_depth);
    let tool_r = 0.5 * cut_width;
    let passes = num_passes.clamp(1, 10);
    let step_offset = (cut_width * (1.0 - pass_overlap.clamp(0.05, 0.8))).max(0.02);
    let pad_margin = tool_r + (passes as f64) * step_offset + grid_step * 4.0;
    let grid = Grid2D::new(pcb.min, pcb.max, grid_step.clamp(0.015, 0.1), pad_margin);
    let mut copper_mask = vec![false; grid.nx * grid.ny];
    let mut polys: Vec<Loop2D> = Vec::new();
    for prim in &pcb.primitives {
        match prim {
            CopperPrimitive::Circle { center, radius } => {
                let ix0 = (((center.x - radius - grid.origin_x) / grid.step).floor() as isize)
                    .max(0) as usize;
                let ix1 = (((center.x + radius - grid.origin_x) / grid.step).ceil() as isize)
                    .min((grid.nx - 1) as isize) as usize;
                let iy0 = (((center.y - radius - grid.origin_y) / grid.step).floor() as isize)
                    .max(0) as usize;
                let iy1 = (((center.y + radius - grid.origin_y) / grid.step).ceil() as isize)
                    .min((grid.ny - 1) as isize) as usize;
                let r2 = radius * radius;
                for iy in iy0..=iy1 {
                    let y = grid.origin_y + (iy as f64) * grid.step;
                    for ix in ix0..=ix1 {
                        let x = grid.origin_x + (ix as f64) * grid.step;
                        let dx = x - center.x;
                        let dy = y - center.y;
                        if dx * dx + dy * dy <= r2 {
                            let idx = grid.idx(ix, iy);
                            if let Some(cell) = copper_mask.get_mut(idx) {
                                *cell = true;
                            }
                        }
                    }
                }
            }
            CopperPrimitive::Rect {
                center,
                half_w,
                half_h,
            } => {
                let ix0 = (((center.x - half_w - grid.origin_x) / grid.step).floor() as isize)
                    .max(0) as usize;
                let ix1 = (((center.x + half_w - grid.origin_x) / grid.step).ceil() as isize)
                    .min((grid.nx - 1) as isize) as usize;
                let iy0 = (((center.y - half_h - grid.origin_y) / grid.step).floor() as isize)
                    .max(0) as usize;
                let iy1 = (((center.y + half_h - grid.origin_y) / grid.step).ceil() as isize)
                    .min((grid.ny - 1) as isize) as usize;
                for iy in iy0..=iy1 {
                    for ix in ix0..=ix1 {
                        let idx = grid.idx(ix, iy);
                        if let Some(cell) = copper_mask.get_mut(idx) {
                            *cell = true;
                        }
                    }
                }
            }
            CopperPrimitive::Capsule { a, b, radius } => {
                let min_p = a.min(*b) - DVec2::splat(*radius);
                let max_p = a.max(*b) + DVec2::splat(*radius);
                let ix0 =
                    (((min_p.x - grid.origin_x) / grid.step).floor() as isize).max(0) as usize;
                let ix1 = (((max_p.x - grid.origin_x) / grid.step).ceil() as isize)
                    .min((grid.nx - 1) as isize) as usize;
                let iy0 =
                    (((min_p.y - grid.origin_y) / grid.step).floor() as isize).max(0) as usize;
                let iy1 = (((max_p.y - grid.origin_y) / grid.step).ceil() as isize)
                    .min((grid.ny - 1) as isize) as usize;
                let ab = *b - *a;
                let len_sq = ab.length_squared();
                let r2 = radius * radius;
                for iy in iy0..=iy1 {
                    let y = grid.origin_y + (iy as f64) * grid.step;
                    for ix in ix0..=ix1 {
                        let p = DVec2::new(grid.origin_x + (ix as f64) * grid.step, y);
                        let t = if len_sq < 1e-12 {
                            0.0
                        } else {
                            ((p - *a).dot(ab) / len_sq).clamp(0.0, 1.0)
                        };
                        let proj = *a + ab * t;
                        if p.distance_squared(proj) <= r2 {
                            let idx = grid.idx(ix, iy);
                            if let Some(cell) = copper_mask.get_mut(idx) {
                                *cell = true;
                            }
                        }
                    }
                }
            }
            CopperPrimitive::Polygon { pts } => {
                polys.push(pts.clone());
            }
        }
    }
    if !polys.is_empty() {
        let poly_outside = grid.rasterize_pocket_obstacles(&polys);
        for (cell, &outside) in copper_mask.iter_mut().zip(poly_outside.iter()) {
            if !outside {
                *cell = true;
            }
        }
    }
    let dist_from_copper = grid.compute_distance_field_mm(&copper_mask);
    let depth_z = -cut_depth.abs().max(0.01);
    let mut all_loops_2d: Vec<Loop2D> = Vec::new();
    for pass in 0..passes {
        let thresh = tool_r + (pass as f64) * step_offset;
        let mut contours = grid.extract_iso_contours(&dist_from_copper, thresh);
        all_loops_2d.append(&mut contours);
    }
    let mut ordered_3d: Vec<Loop3D> = Vec::with_capacity(all_loops_2d.len());
    let mut cur_pos = DVec2::ZERO;
    while !all_loops_2d.is_empty() {
        let mut best_idx = 0;
        let mut best_dist = f64::INFINITY;
        for (i, lp) in all_loops_2d.iter().enumerate() {
            if let Some(&first) = lp.first() {
                let d = first.distance_squared(cur_pos);
                if d < best_dist {
                    best_dist = d;
                    best_idx = i;
                }
            }
        }
        let chosen = all_loops_2d.swap_remove(best_idx);
        if let Some(&last) = chosen.last() {
            cur_pos = last;
        }
        ordered_3d.push(
            chosen
                .into_iter()
                .map(|p| DVec3::new(p.x, p.y, depth_z))
                .collect(),
        );
    }
    let mut gcode = String::with_capacity(ordered_3d.len() * 256);
    let _ = writeln!(gcode, "G21 G90 G17");
    let _ = writeln!(gcode, "G0 Z{:.3}", safe_z);
    for loop_pts in &ordered_3d {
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
    (ordered_3d, gcode)
}
pub fn generate_pcb_cutout_toolpath(
    pcb: &LoadedPcbCopper,
    endmill_dia: f64,
    board_thickness: f64,
    stepdown: f64,
    grid_step: f64,
    safe_z: f64,
    feed_rate: f64,
    plunge_rate: f64,
) -> (Vec<Loop3D>, String) {
    let tool_r = 0.5 * endmill_dia.max(0.1);
    let sd = stepdown.max(0.05);
    let depth = board_thickness.abs().max(0.1);
    let pad = tool_r + grid_step * 4.0;
    let grid = Grid2D::new(pcb.min, pcb.max, grid_step.clamp(0.03, 0.15), pad);
    let mut polys: Vec<Loop2D> = Vec::new();
    for prim in &pcb.primitives {
        if let CopperPrimitive::Polygon { pts } = prim {
            if pts.len() >= 3 {
                polys.push(pts.clone());
            }
        }
    }
    if polys.is_empty() {
        polys.push(vec![
            DVec2::new(pcb.min.x, pcb.min.y),
            DVec2::new(pcb.max.x, pcb.min.y),
            DVec2::new(pcb.max.x, pcb.max.y),
            DVec2::new(pcb.min.x, pcb.max.y),
        ]);
    }
    let outside_board = grid.rasterize_pocket_obstacles(&polys);
    let mut inside_board = vec![false; grid.nx * grid.ny];
    for (dst, &out) in inside_board.iter_mut().zip(outside_board.iter()) {
        *dst = !out;
    }
    let dist_outside = grid.compute_distance_field_mm(&inside_board);
    let cutout_loops = grid.extract_iso_contours(&dist_outside, tool_r);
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
    let mut all_loops_3d: Vec<Loop3D> = Vec::new();
    for &lz in &z_levels {
        for lp in &cutout_loops {
            all_loops_3d.push(lp.iter().map(|p| DVec3::new(p.x, p.y, lz)).collect());
        }
    }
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
#[derive(Clone, Debug)]
pub struct DrillHole {
    pub pos: DVec2,
    pub tool_num: i32,
    pub diameter_mm: f64,
}
#[derive(Clone, Debug)]
pub struct LoadedDrillFile {
    pub holes: Vec<DrillHole>,
    pub tools: Vec<(i32, f64)>,
    pub raw_min: DVec2,
    pub raw_max: DVec2,
    pub min: DVec2,
    pub max: DVec2,
}
impl LoadedDrillFile {
    pub fn from_excellon_path(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("Failed to read DRL: {e}"))?;
        let mut is_inch = false;
        let mut tool_diameters: HashMap<i32, f64> = HashMap::new();
        let mut current_tool: i32 = 1;
        let mut holes: Vec<DrillHole> = Vec::new();
        let mut last_x = 0.0;
        let mut last_y = 0.0;
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with(';') {
                continue;
            }
            if line.starts_with("INCH") {
                is_inch = true;
                continue;
            }
            if line.starts_with("METRIC") {
                is_inch = false;
                continue;
            }
            let unit_mul = if is_inch { 25.4 } else { 1.0 };
            if line.starts_with('T') && line.contains('C') {
                if let Some(c_idx) = line.find('C') {
                    let t_part = line.get(1..c_idx).unwrap_or("");
                    let t_digits: String =
                        t_part.chars().take_while(|c| c.is_ascii_digit()).collect();
                    let d_part = line.get(c_idx + 1..).unwrap_or("");
                    let d_str: String = d_part
                        .chars()
                        .take_while(|c| c.is_ascii_digit() || *c == '.')
                        .collect();
                    let t_res: Result<i32, _> = t_digits.parse();
                    let d_res: Result<f64, _> = d_str.parse();
                    if let (Ok(t_num), Ok(dia)) = (t_res, d_res) {
                        tool_diameters.insert(t_num, dia * unit_mul);
                    }
                }
                continue;
            }
            if line.starts_with('T') && !line.contains('X') && !line.contains('Y') {
                let digits: String = line
                    .chars()
                    .skip(1)
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                let t_res: Result<i32, _> = digits.parse();
                if let Ok(t_num) = t_res {
                    if t_num > 0 {
                        current_tool = t_num;
                    }
                }
                continue;
            }
            if line.contains('X') || line.contains('Y') {
                let mut x_val = last_x;
                let mut y_val = last_y;
                if let Some(x_idx) = line.find('X') {
                    let tail = line.get(x_idx + 1..).unwrap_or("");
                    let num_str: String = tail
                        .chars()
                        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == '+')
                        .collect();
                    if let Some(v) = parse_excellon_coord(&num_str, is_inch) {
                        x_val = v * unit_mul;
                    }
                }
                if let Some(y_idx) = line.find('Y') {
                    let tail = line.get(y_idx + 1..).unwrap_or("");
                    let num_str: String = tail
                        .chars()
                        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == '+')
                        .collect();
                    if let Some(v) = parse_excellon_coord(&num_str, is_inch) {
                        y_val = v * unit_mul;
                    }
                }
                last_x = x_val;
                last_y = y_val;
                let dia = tool_diameters.get(&current_tool).copied().unwrap_or(0.8);
                holes.push(DrillHole {
                    pos: DVec2::new(x_val, y_val),
                    tool_num: current_tool,
                    diameter_mm: dia,
                });
            }
        }
        if holes.is_empty() {
            return Err("No drill coordinates found in Excellon file.".into());
        }
        let mut raw_min = DVec2::splat(f64::INFINITY);
        let mut raw_max = DVec2::splat(f64::NEG_INFINITY);
        for h in &holes {
            raw_min = raw_min.min(h.pos);
            raw_max = raw_max.max(h.pos);
        }
        let mut tools: Vec<(i32, f64)> = tool_diameters.into_iter().collect();
        tools.sort_by_key(|&(t, _)| t);
        Ok(Self {
            holes,
            tools,
            raw_min,
            raw_max,
            min: raw_min,
            max: raw_max,
        })
    }
    pub fn aligned_to(
        &self,
        xy: XyOrigin,
        mirror_x: bool,
        ref_bounds: Option<(DVec2, DVec2)>,
    ) -> Self {
        let (bmin, bmax) = ref_bounds.unwrap_or((self.raw_min, self.raw_max));
        let min_x = if mirror_x { 0.0 } else { bmin.x };
        let max_x = if mirror_x { bmax.x - bmin.x } else { bmax.x };
        let offset = match xy {
            XyOrigin::BottomLeft => DVec2::new(min_x, bmin.y),
            XyOrigin::Center => DVec2::new(0.5 * (min_x + max_x), 0.5 * (bmin.y + bmax.y)),
        };
        let holes = self
            .holes
            .iter()
            .map(|h| {
                let x = if mirror_x { bmax.x - h.pos.x } else { h.pos.x };
                DrillHole {
                    pos: DVec2::new(x, h.pos.y) - offset,
                    tool_num: h.tool_num,
                    diameter_mm: h.diameter_mm,
                }
            })
            .collect();
        Self {
            holes,
            tools: self.tools.clone(),
            raw_min: self.raw_min,
            raw_max: self.raw_max,
            min: DVec2::new(min_x, bmin.y) - offset,
            max: DVec2::new(max_x, bmax.y) - offset,
        }
    }
    pub fn preview_segments(&self) -> Vec<Seg3D> {
        let mut segs = Vec::new();
        for h in &self.holes {
            let r = (0.5 * h.diameter_mm).max(0.25) as f32;
            let cx = h.pos.x as f32;
            let cy = h.pos.y as f32;
            segs.push((vec3(cx - r, cy, 0.0), vec3(cx + r, cy, 0.0)));
            segs.push((vec3(cx, cy - r, 0.0), vec3(cx, cy + r, 0.0)));
        }
        segs
    }
}
fn parse_excellon_coord(s: &str, is_inch: bool) -> Option<f64> {
    if s.is_empty() {
        return None;
    }
    if s.contains('.') {
        s.parse().ok()
    } else {
        let raw_res: Result<f64, _> = s.parse();
        let raw = raw_res.ok()?;
        let scale = if is_inch { 1e-4 } else { 1e-3 };
        Some(raw * scale)
    }
}
pub fn generate_drill_toolpath(
    drl: &LoadedDrillFile,
    filter_tool: Option<i32>,
    drill_depth: f64,
    peck_depth: f64,
    safe_z: f64,
    plunge_rate: f64,
) -> (Vec<Seg3D>, Vec<Seg3D>, String, usize) {
    let mut pending: Vec<DVec2> = drl
        .holes
        .iter()
        .filter(|h| filter_tool.map_or(true, |t| h.tool_num == t))
        .map(|h| h.pos)
        .collect();
    let mut ordered = Vec::with_capacity(pending.len());
    let mut cur = DVec2::ZERO;
    while !pending.is_empty() {
        let mut best_i = 0;
        let mut best_d = f64::INFINITY;
        for (i, &p) in pending.iter().enumerate() {
            let d = p.distance_squared(cur);
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        let chosen = pending.swap_remove(best_i);
        cur = chosen;
        ordered.push(chosen);
    }
    let target_z = -drill_depth.abs().max(0.1);
    let peck = peck_depth.abs().max(0.1);
    let mut g1_segments: Vec<Seg3D> = Vec::new();
    let mut g0_segments: Vec<Seg3D> = Vec::new();
    let mut gcode = String::with_capacity(ordered.len() * 128);
    let _ = writeln!(gcode, "G21 G90 G17");
    let _ = writeln!(gcode, "G0 Z{:.3}", safe_z);
    for &pt in &ordered {
        let x = pt.x as f32;
        let y = pt.y as f32;
        let sz = safe_z as f32;
        let _ = writeln!(gcode, "G0 X{:.3} Y{:.3}", pt.x, pt.y);
        g0_segments.push((vec3(x, y, sz), vec3(x, y, 0.2)));
        let mut cur_z = 0.0;
        while cur_z > target_z + 1e-6 {
            let next_z = (cur_z - peck).max(target_z);
            let _ = writeln!(gcode, "G1 Z{:.3} F{:.0}", next_z, plunge_rate);
            g1_segments.push((vec3(x, y, cur_z as f32), vec3(x, y, next_z as f32)));
            if next_z > target_z + 1e-6 {
                let _ = writeln!(gcode, "G0 Z0.500");
                let _ = writeln!(gcode, "G0 Z{:.3}", next_z + 0.15);
            }
            cur_z = next_z;
        }
        let _ = writeln!(gcode, "G0 Z{:.3}", safe_z);
        g0_segments.push((vec3(x, y, target_z as f32), vec3(x, y, sz)));
    }
    let _ = writeln!(gcode, "M30");
    let count = ordered.len();
    (g1_segments, g0_segments, gcode, count)
}
