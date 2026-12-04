use glam::{DVec2, DVec3};
use rstar::{RTree, RTreeObject, AABB};

#[derive(Clone, Copy, Debug)]
pub struct Triangle {
    pub v0: DVec3,
    pub v1: DVec3,
    pub v2: DVec3,
    pub normal: DVec3,
    pub tool_r: f64,
}

impl Triangle {
    pub fn new(v0: DVec3, v1: DVec3, v2: DVec3, tool_r: f64) -> Self {
        let normal = (v1 - v0).cross(v2 - v0).normalize_or_zero();
        Self {
            v0,
            v1,
            v2,
            normal,
            tool_r,
        }
    }
}

impl RTreeObject for Triangle {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        let min_x = self.v0.x.min(self.v1.x).min(self.v2.x) - self.tool_r;
        let min_y = self.v0.y.min(self.v1.y).min(self.v2.y) - self.tool_r;
        let max_x = self.v0.x.max(self.v1.x).max(self.v2.x) + self.tool_r;
        let max_y = self.v0.y.max(self.v1.y).max(self.v2.y) + self.tool_r;
        AABB::from_corners([min_x, min_y], [max_x, max_y])
    }
}

/// Evaluates the exact 3D ball-nose tip Z at (xc, yc) against a single triangle
pub fn drop_ball_triangle(xc: f64, yc: f64, r: f64, tri: &Triangle) -> Option<f64> {
    if tri.normal.z <= 1e-9 {
        return None;
    }

    let mut max_tip = f64::NEG_INFINITY;
    let r2 = r * r;

    // 1. VERTEX CHECKS: sphere center (xc, yc, z_c) at distance r above vertex v
    for v in [tri.v0, tri.v1, tri.v2] {
        let dx = xc - v.x;
        let dy = yc - v.y;
        let d2 = dx * dx + dy * dy;
        if d2 <= r2 {
            let tip = v.z + (r2 - d2).max(0.0).sqrt() - r;
            if tip > max_tip {
                max_tip = tip;
            }
        }
    }

    // 2. FACE CHECK: contact point on triangle plane is C - r * normal
    let cx = xc - r * tri.normal.x;
    let cy = yc - r * tri.normal.y;
    if point_in_triangle_2d(
        DVec2::new(cx, cy),
        tri.v0.truncate(),
        tri.v1.truncate(),
        tri.v2.truncate(),
    ) {
        let z_contact = tri.v0.z
            - (tri.normal.x * (cx - tri.v0.x) + tri.normal.y * (cy - tri.v0.y)) / tri.normal.z;
        let tip = z_contact + r * tri.normal.z - r;
        if tip > max_tip {
            max_tip = tip;
        }
    }

    // 3. TRUE 3D EDGE CHECKS: solve | (xc, yc, z_c) - (A + t*E) |^2 = r^2 for maximum z_c
    for (a, b) in [(tri.v0, tri.v1), (tri.v1, tri.v2), (tri.v2, tri.v0)] {
        let e = b - a;
        let len_sq = e.length_squared();
        if len_sq < 1e-18 {
            continue;
        }

        // Vector from edge start A to vertical line (xc, yc, 0)
        let m = DVec3::new(xc - a.x, yc - a.y, -a.z);

        // Closest approach of vertical line (xc, yc, z_c) to 3D line A + t*E:
        // Orthogonal basis in XY perpendicular to (ex, ey) and normal to E
        let exy_sq = e.x * e.x + e.y * e.y;
        if exy_sq < 1e-18 {
            // Purely vertical edge: handled by vertex checks
            continue;
        }

        // Horizontal distance squared from (xc, yc) to the infinite XY line of the edge
        let cross_xy = m.x * e.y - m.y * e.x;
        let d_perp_xy_sq = (cross_xy * cross_xy) / exy_sq;
        if d_perp_xy_sq > r2 {
            continue;
        }

        // Solve quadratic in z_c for minimum distance from (xc, yc, z_c) to 3D line A + t*E == r:
        // t(z_c) = (m.x*e.x + m.y*e.y + (z_c - a.z)*e.z) / len_sq
        // Distance^2(z_c) = |m + (0,0,z_c)|^2 - ((m + (0,0,z_c)) . E)^2 / len_sq = r^2
        let m_dot_e = m.x * e.x + m.y * e.y + m.z * e.z;
        let m_sq = m.x * m.x + m.y * m.y + m.z * m.z;

        // Quadratic A_q * z_c^2 + B_q * z_c + C_q = 0
        let a_q = exy_sq / len_sq; // 1 - e.z^2 / len_sq
        let b_q = 2.0 * (m.z - (m_dot_e * e.z) / len_sq);
        let c_q = m_sq - (m_dot_e * m_dot_e) / len_sq - r2;

        let disc = b_q * b_q - 4.0 * a_q * c_q;
        if disc < 0.0 {
            continue;
        }

        let z_c = (-b_q + disc.sqrt()) / (2.0 * a_q);
        let t = (m.x * e.x + m.y * e.y + (z_c - a.z) * e.z) / len_sq;
        if (0.0..=1.0).contains(&t) {
            let tip = z_c - r;
            if tip > max_tip {
                max_tip = tip;
            }
        }
    }

    if max_tip.is_finite() {
        Some(max_tip)
    } else {
        None
    }
}

fn drop_ball_edge(xc: f64, yc: f64, r: f64, a: DVec3, b: DVec3) -> Option<f64> {
    let p0 = DVec3::new(a.x - xc, a.y - yc, a.z);
    let d = b - a;
    let l_xy2 = d.x * d.x + d.y * d.y;
    let l2 = l_xy2 + d.z * d.z;

    if l2 < 1e-18 {
        return None;
    }

    if d.z.abs() < 1e-12 {
        if l_xy2 < 1e-18 {
            return None;
        }
        let t = -(p0.x * d.x + p0.y * d.y) / l_xy2;
        if t > 0.0 && t < 1.0 {
            let cx = p0.x + t * d.x;
            let cy = p0.y + t * d.y;
            let dist2 = cx * cx + cy * cy;
            if dist2 <= r * r {
                return Some(p0.z + (r * r - dist2).sqrt());
            }
        }
        return None;
    }

    if l_xy2 < 1e-18 {
        return None;
    }

    let k = p0.x * d.x + p0.y * d.y - p0.z * d.z;
    let m = p0.x * p0.x + p0.y * p0.y + p0.z * p0.z - r * r;

    let a_coef = l_xy2 / l2;
    let b_coef = 2.0 * ((d.z * k) / l2 - p0.z);
    let c_coef = m - (k * k) / l2;

    let disc = b_coef * b_coef - 4.0 * a_coef * c_coef;
    if disc < 0.0 {
        return None;
    }

    let zc = (-b_coef + disc.sqrt()) / (2.0 * a_coef);
    let t = (d.z * zc - k) / l2;

    if t > 0.0 && t < 1.0 {
        Some(zc)
    } else {
        None
    }
}

fn point_in_triangle_2d(p: DVec2, a: DVec2, b: DVec2, c: DVec2) -> bool {
    let v0 = c - a;
    let v1 = b - a;
    let v2 = p - a;

    let dot00 = v0.dot(v0);
    let dot01 = v0.dot(v1);
    let dot02 = v0.dot(v2);
    let dot11 = v1.dot(v1);
    let dot12 = v1.dot(v2);

    let denom = dot00 * dot11 - dot01 * dot01;
    if denom.abs() < 1e-18 {
        return false;
    }

    let inv_denom = 1.0 / denom;
    let u = (dot11 * dot02 - dot01 * dot12) * inv_denom;
    let v = (dot00 * dot12 - dot01 * dot02) * inv_denom;

    u >= -1e-9 && v >= -1e-9 && (u + v) <= 1.0 + 1e-9
}

pub fn sample_toolpath_point(
    tree: &RTree<Triangle>,
    xc: f64,
    yc: f64,
    r: f64,
    floor_z: f64,
) -> f64 {
    let mut max_tip = floor_z;
    let query_box = AABB::from_point([xc, yc]);
    for tri in tree.locate_in_envelope_intersecting(&query_box) {
        if let Some(z) = drop_ball_triangle(xc, yc, r, tri) {
            if z > max_tip {
                max_tip = z;
            }
        }
    }
    max_tip
}
/// Evaluates the exact flat-endmill tip Z at (xc, yc) against a single triangle
pub fn drop_flat_triangle(xc: f64, yc: f64, r: f64, tri: &Triangle) -> Option<f64> {
    if tri.normal.z <= 1e-9 {
        return None;
    }

    let mut max_z = f64::NEG_INFINITY;
    let r2 = r * r;

    // 1. VERTEX CHECKS (vertex inside tool disk of radius r)
    for v in [tri.v0, tri.v1, tri.v2] {
        let dx = v.x - xc;
        let dy = v.y - yc;
        if dx * dx + dy * dy <= r2 && v.z > max_z {
            max_z = v.z;
        }
    }

    // 2. FACE CHECK (tool center directly over triangle interior)
    if point_in_triangle_2d(
        DVec2::new(xc, yc),
        tri.v0.truncate(),
        tri.v1.truncate(),
        tri.v2.truncate(),
    ) {
        let z_plane = tri.v0.z
            - (tri.normal.x * (xc - tri.v0.x) + tri.normal.y * (yc - tri.v0.y)) / tri.normal.z;
        if z_plane > max_z {
            max_z = z_plane;
        }
    }

    // 3. EDGE CHECKS (2D circle-segment intersection gives highest Z on edge inside disk)
    for (a, b) in [(tri.v0, tri.v1), (tri.v1, tri.v2), (tri.v2, tri.v0)] {
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let fx = a.x - xc;
        let fy = a.y - yc;

        let qa = dx * dx + dy * dy;
        if qa < 1e-18 {
            continue;
        }
        let qb = 2.0 * (fx * dx + fy * dy);
        let qc = fx * fx + fy * fy - r2;

        let disc = qb * qb - 4.0 * qa * qc;
        if disc < 0.0 {
            continue;
        }

        let sqrt_disc = disc.sqrt();
        for t in [
            (-qb - sqrt_disc) / (2.0 * qa),
            (-qb + sqrt_disc) / (2.0 * qa),
        ] {
            if (0.0..=1.0).contains(&t) {
                let z_edge = a.z + t * (b.z - a.z);
                if z_edge > max_z {
                    max_z = z_edge;
                }
            }
        }
    }

    if max_z.is_finite() {
        Some(max_z)
    } else {
        None
    }
}

/// Query the R-tree for flat-endmill roughing height + stock_to_leave at (xc, yc)
pub fn sample_flat_roughing_point(
    tree: &RTree<Triangle>,
    xc: f64,
    yc: f64,
    r_effective: f64,
    stock_to_leave: f64,
    floor_z: f64,
) -> f64 {
    let mut max_tip = floor_z;
    let query_box = AABB::from_point([xc, yc]);
    for tri in tree.locate_in_envelope_intersecting(&query_box) {
        if let Some(z) = drop_flat_triangle(xc, yc, r_effective, tri) {
            let z_with_stock = z + stock_to_leave;
            if z_with_stock > max_tip {
                max_tip = z_with_stock;
            }
        }
    }
    max_tip
}
