pub mod drop_cutter;
pub mod grid2d;
pub mod pcb;
pub mod pocket;
pub mod rotary;
pub mod scanline;
pub mod waterline;

use glam::DVec3;
use std::{fs::File, io::BufReader, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XyOrigin {
    BottomLeft,
    Center,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZOrigin {
    StockTop,
    BedBottom,
}

#[derive(Clone, Debug)]
pub struct LoadedMesh {
    pub raw_tris: Vec<(DVec3, DVec3, DVec3)>,
    pub gpu_positions: Vec<(f32, f32, f32)>,
    pub gpu_normals: Vec<(f32, f32, f32)>,
    pub min: DVec3,
    pub max: DVec3,
}

impl LoadedMesh {
    pub fn from_stl_path(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open STL: {e}"))?;
        let mut reader = BufReader::new(file);
        let stl = stl_io::read_stl(&mut reader).map_err(|e| format!("Invalid STL: {e}"))?;

        if stl.faces.is_empty() {
            return Err("STL file contains 0 triangles.".into());
        }

        let mut raw_tris = Vec::with_capacity(stl.faces.len());
        let mut gpu_positions = Vec::with_capacity(stl.faces.len() * 3);
        let mut gpu_normals = Vec::with_capacity(stl.faces.len() * 3);

        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);

        for face in &stl.faces {
            let i0 = *face.vertices.first().unwrap_or(&0);
            let i1 = *face.vertices.get(1).unwrap_or(&0);
            let i2 = *face.vertices.get(2).unwrap_or(&0);

            let zero = stl_io::Vector::new([0.0, 0.0, 0.0]);
            let v0_raw = stl.vertices.get(i0).copied().unwrap_or(zero);
            let v1_raw = stl.vertices.get(i1).copied().unwrap_or(zero);
            let v2_raw = stl.vertices.get(i2).copied().unwrap_or(zero);

            let a0: [f32; 3] = v0_raw.into();
            let a1: [f32; 3] = v1_raw.into();
            let a2: [f32; 3] = v2_raw.into();

            let v0 = DVec3::new(
                *a0.first().unwrap_or(&0.0) as f64,
                *a0.get(1).unwrap_or(&0.0) as f64,
                *a0.get(2).unwrap_or(&0.0) as f64,
            );
            let v1 = DVec3::new(
                *a1.first().unwrap_or(&0.0) as f64,
                *a1.get(1).unwrap_or(&0.0) as f64,
                *a1.get(2).unwrap_or(&0.0) as f64,
            );
            let v2 = DVec3::new(
                *a2.first().unwrap_or(&0.0) as f64,
                *a2.get(1).unwrap_or(&0.0) as f64,
                *a2.get(2).unwrap_or(&0.0) as f64,
            );

            for v in [v0, v1, v2] {
                min = min.min(v);
                max = max.max(v);
            }

            let n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
            let nf = (n.x as f32, n.y as f32, n.z as f32);

            raw_tris.push((v0, v1, v2));
            for v in [v0, v1, v2] {
                gpu_positions.push((v.x as f32, v.y as f32, v.z as f32));
                gpu_normals.push(nf);
            }
        }

        Ok(Self {
            raw_tris,
            gpu_positions,
            gpu_normals,
            min,
            max,
        })
    }

    pub fn aligned_to(&self, xy: XyOrigin, z: ZOrigin) -> Self {
        let offset_x = match xy {
            XyOrigin::BottomLeft => self.min.x,
            XyOrigin::Center => 0.5 * (self.min.x + self.max.x),
        };
        let offset_y = match xy {
            XyOrigin::BottomLeft => self.min.y,
            XyOrigin::Center => 0.5 * (self.min.y + self.max.y),
        };
        let offset_z = match z {
            ZOrigin::StockTop => self.max.z,
            ZOrigin::BedBottom => self.min.z,
        };

        let shift = DVec3::new(offset_x, offset_y, offset_z);
        let shift_f32 = (offset_x as f32, offset_y as f32, offset_z as f32);

        let raw_tris = self
            .raw_tris
            .iter()
            .map(|&(v0, v1, v2)| (v0 - shift, v1 - shift, v2 - shift))
            .collect();

        let gpu_positions = self
            .gpu_positions
            .iter()
            .map(|&(x, y, z)| (x - shift_f32.0, y - shift_f32.1, z - shift_f32.2))
            .collect();

        Self {
            raw_tris,
            gpu_positions,
            gpu_normals: self.gpu_normals.clone(),
            min: self.min - shift,
            max: self.max - shift,
        }
    }

    /// Aligns the chosen model axis (0=X, 1=Y, 2=Z) onto the X rotary spindle at Y=0, Z=0
    pub fn aligned_for_rotary(&self, rotary_axis: usize, x_centered: bool) -> (Self, f64) {
        let remap = |v: DVec3| -> DVec3 {
            match rotary_axis {
                1 => DVec3::new(v.y, v.z, v.x), // Y becomes X spindle
                2 => DVec3::new(v.z, v.x, v.y), // Z (vertical model) becomes X spindle
                _ => v,                         // X is already spindle
            }
        };

        let mut r_min = DVec3::splat(f64::INFINITY);
        let mut r_max = DVec3::splat(f64::NEG_INFINITY);

        let remapped_tris: Vec<(DVec3, DVec3, DVec3)> = self
            .raw_tris
            .iter()
            .map(|&(v0, v1, v2)| {
                let a = remap(v0);
                let b = remap(v1);
                let c = remap(v2);
                for v in [a, b, c] {
                    r_min = r_min.min(v);
                    r_max = r_max.max(v);
                }
                (a, b, c)
            })
            .collect();

        let offset_x = if x_centered {
            0.5 * (r_min.x + r_max.x)
        } else {
            r_min.x
        };
        let offset_y = 0.5 * (r_min.y + r_max.y);
        let offset_z = 0.5 * (r_min.z + r_max.z);
        let shift = DVec3::new(offset_x, offset_y, offset_z);

        let mut max_r: f64 = 0.0;
        let mut gpu_positions = Vec::with_capacity(remapped_tris.len() * 3);
        let mut gpu_normals = Vec::with_capacity(remapped_tris.len() * 3);

        let raw_tris: Vec<(DVec3, DVec3, DVec3)> = remapped_tris
            .into_iter()
            .map(|(v0, v1, v2)| {
                let a = v0 - shift;
                let b = v1 - shift;
                let c = v2 - shift;
                for v in [a, b, c] {
                    max_r = max_r.max(v.y.hypot(v.z));
                    gpu_positions.push((v.x as f32, v.y as f32, v.z as f32));
                }
                let n = (b - a).cross(c - a).normalize_or_zero();
                let nf = (n.x as f32, n.y as f32, n.z as f32);
                gpu_normals.push(nf);
                gpu_normals.push(nf);
                gpu_normals.push(nf);
                (a, b, c)
            })
            .collect();

        (
            Self {
                raw_tris,
                gpu_positions,
                gpu_normals,
                min: r_min - shift,
                max: r_max - shift,
            },
            max_r,
        )
    }
}
