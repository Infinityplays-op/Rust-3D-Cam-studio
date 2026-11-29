use crate::cam::{
    drop_cutter::{sample_toolpath_point, Triangle},
    pcb::{
        effective_vbit_width, generate_drill_toolpath, generate_pcb_cutout_toolpath,
        generate_pcb_isolation_toolpath, LoadedDrillFile, LoadedPcbCopper,
    },
    pocket::{generate_2d_pocket_toolpath, LoadedVector2D},
    rotary::{generate_rotary_toolpath, RotaryPattern},
    scanline::{emit_multi_pass_gcode, generate_rotated_raster},
    waterline::{generate_waterline_roughing, RoughingMap},
    LoadedMesh, XyOrigin, ZOrigin,
};
use crate::sender::GrblController;
use crate::viewport::CamViewport3D;
use eframe::{egui, egui_glow};
use glam::DVec3;
use rayon::prelude::*;
use rstar::RTree;
use std::{
    fs,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver},
        Arc, Mutex,
    },
    time::Duration,
};
use three_d::{vec3, InnerSpace, Modifiers, MouseButton, PhysicalPoint, Vec3, Viewport};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperationMode {
    Finishing,
    WaterlineRoughing,
    Rotary4Axis,
    Pocket2D,
    PcbTraceIsolation,
    PcbBoardCutout,
    HoleDrilling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterPattern {
    Parallel0,
    Diagonal45,
    CrossHatch0And90,
}

#[derive(Clone, Debug)]
pub struct CamParams {
    pub mode: OperationMode,
    pub raster_pattern: RasterPattern,
    pub xy_origin: XyOrigin,
    pub z_origin: ZOrigin,
    pub tool_diameter: f64,
    pub stepover: f64,
    pub tolerance: f64,
    pub stepdown: f64,
    pub rough_stepover: f64,
    pub stock_to_leave: f64,
    pub rough_grid_step: f64,
    pub pocket_depth: f64,
    pub pcb_v_angle: f64,
    pub pcb_cut_depth: f64,
    pub pcb_passes: usize,
    pub pcb_mirror_x: bool,
    pub drill_depth: f64,
    pub drill_peck: f64,
    pub drill_filter_tool: i32,
    pub rotary_min_radius: f64,
    pub rotary_axis: usize,
    pub rotary_gcode_mode: usize,
    pub rotary_pattern: RotaryPattern,
    pub feed_rate: f64,
    pub plunge_rate: f64,
    pub safe_z: f64,
}

impl Default for CamParams {
    fn default() -> Self {
        Self {
            mode: OperationMode::Finishing,
            raster_pattern: RasterPattern::Parallel0,
            xy_origin: XyOrigin::BottomLeft,
            z_origin: ZOrigin::StockTop,
            tool_diameter: 3.175,
            stepover: 0.25,
            tolerance: 0.005,
            stepdown: 1.5,
            rough_stepover: 2.5,
            stock_to_leave: 0.4,
            rough_grid_step: 0.35,
            pocket_depth: 3.0,
            pcb_v_angle: 30.0,
            pcb_cut_depth: 0.08,
            pcb_passes: 2,
            pcb_mirror_x: false,
            drill_depth: 1.8,
            drill_peck: 0.6,
            drill_filter_tool: 0,
            rotary_min_radius: 2.0,
            rotary_axis: 2,
            rotary_gcode_mode: 0,
            rotary_pattern: RotaryPattern::CircularHelix,
            feed_rate: 1800.0,
            plunge_rate: 600.0,
            safe_z: 5.0,
        }
    }
}

impl CamParams {
    pub fn scallop_height(&self) -> f64 {
        let r = 0.5 * self.tool_diameter;
        let half_s = 0.5 * self.stepover;
        if half_s >= r {
            r
        } else {
            r - (r * r - half_s * half_s).sqrt()
        }
    }
}

pub struct ToolpathResult {
    pub gcode: String,
    pub default_filename: String,
    pub g1_segments: Vec<(Vec3, Vec3)>,
    pub g0_segments: Vec<(Vec3, Vec3)>,
    pub est_seconds: f64,
    pub total_points: usize,
}

pub struct ReliefCamApp {
    params: CamParams,
    raw_mesh: Option<LoadedMesh>,
    mesh: Option<Arc<LoadedMesh>>,
    raw_vec2d: Option<LoadedVector2D>,
    vec2d: Option<Arc<LoadedVector2D>>,
    raw_pcb: Option<LoadedPcbCopper>,
    pcb: Option<Arc<LoadedPcbCopper>>,
    raw_drl: Option<LoadedDrillFile>,
    drl: Option<Arc<LoadedDrillFile>>,
    status_msg: String,
    is_generating: bool,
    progress: Arc<AtomicUsize>,
    total_steps: usize,
    result_rx: Option<Receiver<ToolpathResult>>,
    last_result: Option<ToolpathResult>,
    sim_progress: f32,
    is_playing: bool,
    viewport_3d: Arc<Mutex<CamViewport3D>>,
    controller: GrblController,
    available_ports: Vec<String>,
    selected_port: String,
    baud_rate: u32,
    jog_step: f64,
    jog_feed: f64,
}

impl ReliefCamApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let gl = cc
            .gl
            .clone()
            .expect("eframe must be initialized with Renderer::Glow");

        let ports = GrblController::list_ports();
        let default_port = ports.first().cloned().unwrap_or_default();

        Self {
            params: CamParams::default(),
            raw_mesh: None,
            mesh: None,
            raw_vec2d: None,
            vec2d: None,
            raw_pcb: None,
            pcb: None,
            raw_drl: None,
            drl: None,
            status_msg: "Load an STL mesh, SVG/DXF, or PCB Gerber/DRL file to begin.".into(),
            is_generating: false,
            progress: Arc::new(AtomicUsize::new(0)),
            total_steps: 0,
            result_rx: None,
            last_result: None,
            sim_progress: 1.0,
            is_playing: false,
            viewport_3d: Arc::new(Mutex::new(CamViewport3D::new(gl))),
            controller: GrblController::default(),
            available_ports: ports,
            selected_port: default_port,
            baud_rate: 115200,
            jog_step: 1.0,
            jog_feed: 1200.0,
        }
    }

    fn apply_origin_alignment(&mut self) {
        // Keep PCB and Drill files aligned to the same board origin when both are loaded
        let shared_pcb_bounds = self.raw_pcb.as_ref().map(|p| (p.raw_min, p.raw_max));

        if let Some(raw_pcb) = &self.raw_pcb {
            let aligned = raw_pcb.aligned_to(self.params.xy_origin, self.params.pcb_mirror_x);
            self.pcb = Some(Arc::new(aligned));
        }

        if let Some(raw_drl) = &self.raw_drl {
            let aligned = raw_drl.aligned_to(
                self.params.xy_origin,
                self.params.pcb_mirror_x,
                shared_pcb_bounds,
            );
            self.drl = Some(Arc::new(aligned));
        }

        match self.params.mode {
            OperationMode::Pocket2D => {
                if let Some(raw2d) = &self.raw_vec2d {
                    let aligned2d = raw2d.aligned_to(self.params.xy_origin);
                    let preview = aligned2d.preview_segments();
                    {
                        let mut vp = self.viewport_3d.lock().unwrap();
                        vp.set_stl_mesh(Vec::new(), Vec::new());
                        vp.set_toolpaths(&preview, &[]);
                    }
                    self.params.safe_z = 5.0;
                    self.last_result = None;
                    self.vec2d = Some(Arc::new(aligned2d));
                }
            }
            OperationMode::PcbTraceIsolation | OperationMode::PcbBoardCutout => {
                if let Some(pcb) = &self.pcb {
                    let mut preview = pcb.preview_segments();
                    let mut drill_marks = Vec::new();
                    if let Some(drl) = &self.drl {
                        drill_marks = drl.preview_segments();
                    }
                    {
                        let mut vp = self.viewport_3d.lock().unwrap();
                        vp.set_stl_mesh(Vec::new(), Vec::new());
                        vp.set_toolpaths(&preview, &drill_marks);
                    }
                    preview.clear();
                    self.params.safe_z = 2.0;
                    self.last_result = None;
                }
            }
            OperationMode::HoleDrilling => {
                let mut pcb_preview = Vec::new();
                if let Some(pcb) = &self.pcb {
                    pcb_preview = pcb.preview_segments();
                }
                if let Some(drl) = &self.drl {
                    let drill_marks = drl.preview_segments();
                    let mut vp = self.viewport_3d.lock().unwrap();
                    vp.set_stl_mesh(Vec::new(), Vec::new());
                    vp.set_toolpaths(&pcb_preview, &drill_marks);
                    self.params.safe_z = 2.0;
                    self.last_result = None;
                }
            }
            OperationMode::Finishing
            | OperationMode::WaterlineRoughing
            | OperationMode::Rotary4Axis => {
                let Some(raw) = &self.raw_mesh else { return };
                let aligned = if self.params.mode == OperationMode::Rotary4Axis {
                    let (rot_mesh, _) = raw.aligned_for_rotary(
                        self.params.rotary_axis,
                        self.params.xy_origin == XyOrigin::Center,
                    );
                    rot_mesh
                } else {
                    raw.aligned_to(self.params.xy_origin, self.params.z_origin)
                };

                let positions: Vec<Vec3> = aligned
                    .gpu_positions
                    .iter()
                    .map(|&(x, y, z)| vec3(x, y, z))
                    .collect();
                let normals: Vec<Vec3> = aligned
                    .gpu_normals
                    .iter()
                    .map(|&(nx, ny, nz)| vec3(nx, ny, nz))
                    .collect();

                {
                    let mut vp = self.viewport_3d.lock().unwrap();
                    vp.set_stl_mesh(positions, normals);
                    vp.set_toolpaths(&[], &[]);
                }

                self.params.safe_z = aligned.max.z + 5.0;
                self.last_result = None;
                self.mesh = Some(Arc::new(aligned));
            }
        }
    }

    fn load_stl_dialog(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("STL Mesh", &["stl", "STL"])
            .pick_file()
        else {
            return;
        };

        match LoadedMesh::from_stl_path(&path) {
            Ok(loaded) => {
                let size = loaded.max - loaded.min;
                self.status_msg = format!(
                    "Loaded {} tris ({:.1} x {:.1} x {:.1} mm)",
                    loaded.raw_tris.len(),
                    size.x,
                    size.y,
                    size.z
                );
                self.raw_mesh = Some(loaded);
                if matches!(
                    self.params.mode,
                    OperationMode::Pocket2D
                        | OperationMode::PcbTraceIsolation
                        | OperationMode::PcbBoardCutout
                        | OperationMode::HoleDrilling
                ) {
                    self.params.mode = OperationMode::Finishing;
                }
                self.apply_origin_alignment();
            }
            Err(err) => {
                self.status_msg = err;
            }
        }
    }
    fn load_2d_dialog(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("2D Vector (SVG / DXF)", &["svg", "SVG", "dxf", "DXF"])
            .pick_file()
        else {
            return;
        };
        match LoadedVector2D::from_path(&path) {
            Ok(loaded) => {
                let size = loaded.max - loaded.min;
                self.status_msg = format!(
                    "Loaded {} 2D loops ({:.1} x {:.1} mm)",
                    loaded.loops.len(),
                    size.x,
                    size.y
                );
                self.raw_vec2d = Some(loaded);
                self.params.mode = OperationMode::Pocket2D;
                self.apply_origin_alignment();
            }
            Err(err) => {
                self.status_msg = err;
            }
        }
    }
    fn load_pcb_dialog(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter(
                "PCB Gerber / SVG",
                &["gbr", "GBR", "gtl", "gbl", "gm1", "gko", "svg", "SVG"],
            )
            .pick_file()
        else {
            return;
        };
        match LoadedPcbCopper::from_path(&path) {
            Ok(loaded) => {
                let size = loaded.raw_max - loaded.raw_min;
                self.status_msg = format!("Loaded PCB ({:.1} x {:.1} mm)", size.x, size.y);
                self.raw_pcb = Some(loaded);
                self.params.mode = OperationMode::PcbTraceIsolation;
                self.params.tool_diameter = 0.2;
                self.params.feed_rate = 400.0;
                self.params.plunge_rate = 150.0;
                self.params.safe_z = 2.0;
                self.apply_origin_alignment();
            }
            Err(err) => {
                self.status_msg = err;
            }
        }
    }
    fn load_drl_dialog(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Excellon Drill File", &["drl", "DRL", "xln", "txt"])
            .pick_file()
        else {
            return;
        };
        match LoadedDrillFile::from_excellon_path(&path) {
            Ok(loaded) => {
                self.status_msg = format!(
                    "Loaded {} drill holes ({} tools)",
                    loaded.holes.len(),
                    loaded.tools.len()
                );
                self.raw_drl = Some(loaded);
                self.params.drill_filter_tool = 0;
                self.params.mode = OperationMode::HoleDrilling;
                self.params.plunge_rate = 200.0;
                self.params.safe_z = 2.0;
                self.apply_origin_alignment();
            }
            Err(err) => {
                self.status_msg = err;
            }
        }
    }
    fn start_generation(&mut self) {
        let params = self.params.clone();
        let tool_r = 0.5 * params.tool_diameter;
        let progress = Arc::clone(&self.progress);
        progress.store(0, Ordering::Relaxed);
        self.is_generating = true;
        let (tx, rx) = mpsc::channel();
        self.result_rx = Some(rx);
        match params.mode {
            OperationMode::Finishing => {
                let Some(mesh) = &self.mesh else {
                    self.is_generating = false;
                    return;
                };
                let mesh = Arc::clone(mesh);
                let floor_z = mesh.min.z;
                let angles: Vec<f64> = match params.raster_pattern {
                    RasterPattern::Parallel0 => vec![0.0],
                    RasterPattern::Diagonal45 => vec![45.0],
                    RasterPattern::CrossHatch0And90 => vec![0.0, 90.0],
                };
                let half = (mesh.max.truncate() - mesh.min.truncate()) * 0.5;
                let total_est_lines: usize = angles
                    .iter()
                    .map(|deg| {
                        let t = deg.to_radians();
                        let hv = half.x * t.sin().abs() + half.y * t.cos().abs();
                        ((2.0 * hv).max(params.stepover) / params.stepover).ceil() as usize + 1
                    })
                    .sum();
                self.total_steps = total_est_lines;
                self.status_msg = "Generating finishing toolpath...".into();
                std::thread::spawn(move || {
                    let triangles: Vec<Triangle> = mesh
                        .raw_tris
                        .par_iter()
                        .map(|&(v0, v1, v2)| Triangle::new(v0, v1, v2, tool_r))
                        .collect();
                    let tree = RTree::bulk_load(triangles);
                    let coarse_step = (params.tool_diameter * 0.5).max(0.25);
                    let min_step = 0.02;
                    let min_xy = mesh.min.truncate();
                    let max_xy = mesh.max.truncate();
                    let eval_z = |x: f64, y_val: f64| -> f64 {
                        sample_toolpath_point(&tree, x, y_val, tool_r, floor_z)
                    };
                    let mut g1_segments = Vec::new();
                    let mut g0_segments = Vec::new();
                    let mut total_g1_dist = 0.0;
                    let mut total_points = 0;
                    for &angle_deg in &angles {
                        let mut pass_lines = generate_rotated_raster(
                            &eval_z,
                            min_xy,
                            max_xy,
                            angle_deg,
                            params.stepover,
                            coarse_step,
                            params.tolerance,
                            min_step,
                            Some(&progress),
                        );
                        for (i, line) in pass_lines.iter_mut().enumerate() {
                            if i % 2 == 1 {
                                line.reverse();
                            }
                        }
                        let mut prev_pt: Option<DVec3> = None;
                        for line in &pass_lines {
                            for &pt in line {
                                total_points += 1;
                                let vis_pt = vec3(pt.x as f32, pt.y as f32, (pt.z + 0.02) as f32);
                                if let Some(prev) = prev_pt {
                                    let vis_prev =
                                        vec3(prev.x as f32, prev.y as f32, (prev.z + 0.02) as f32);
                                    g1_segments.push((vis_prev, vis_pt));
                                    total_g1_dist += pt.distance(prev);
                                } else {
                                    let safe_pt =
                                        vec3(pt.x as f32, pt.y as f32, params.safe_z as f32);
                                    g0_segments.push((safe_pt, vis_pt));
                                }
                                prev_pt = Some(pt);
                            }
                        }
                        if let Some(last) = prev_pt {
                            let vis_last =
                                vec3(last.x as f32, last.y as f32, (last.z + 0.02) as f32);
                            let safe_end = vec3(last.x as f32, last.y as f32, params.safe_z as f32);
                            g0_segments.push((vis_last, safe_end));
                        }
                    }
                    let gcode = emit_multi_pass_gcode(
                        &g1_segments,
                        &g0_segments,
                        params.safe_z,
                        params.feed_rate,
                        params.plunge_rate,
                    );
                    let est_seconds = (total_g1_dist / params.feed_rate.max(1.0)) * 60.0;
                    let _ = tx.send(ToolpathResult {
                        gcode,
                        default_filename: "relief_finish.nc".into(),
                        g1_segments,
                        g0_segments,
                        est_seconds,
                        total_points,
                    });
                });
            }
            OperationMode::WaterlineRoughing => {
                let Some(mesh) = &self.mesh else {
                    self.is_generating = false;
                    return;
                };
                let mesh = Arc::clone(mesh);
                self.total_steps = 2;
                self.status_msg = "Computing roughing Z-map & pocket clearing...".into();
                std::thread::spawn(move || {
                    let r_eff = tool_r + params.stock_to_leave;
                    let triangles: Vec<Triangle> = mesh
                        .raw_tris
                        .par_iter()
                        .map(|&(v0, v1, v2)| Triangle::new(v0, v1, v2, r_eff))
                        .collect();
                    let tree = RTree::bulk_load(triangles);
                    let rough_map = RoughingMap::from_rtree(
                        &tree,
                        mesh.min,
                        mesh.max,
                        params.rough_grid_step,
                        tool_r,
                        params.stock_to_leave,
                    );
                    progress.store(1, Ordering::Relaxed);
                    let z_top = mesh.max.z + params.stock_to_leave;
                    let z_bottom = mesh.min.z + params.stock_to_leave;
                    let (loops_3d, gcode) = generate_waterline_roughing(
                        &rough_map,
                        z_top,
                        z_bottom,
                        params.stepdown,
                        params.rough_stepover,
                        params.safe_z,
                        params.feed_rate,
                        params.plunge_rate,
                    );
                    progress.store(2, Ordering::Relaxed);
                    let (g1_segments, g0_segments, total_g1_dist, total_points) =
                        loops_to_segments(&loops_3d, params.safe_z, 0.02);
                    let est_seconds = (total_g1_dist / params.feed_rate.max(1.0)) * 60.0;
                    let _ = tx.send(ToolpathResult {
                        gcode,
                        default_filename: "relief_roughing.nc".into(),
                        g1_segments,
                        g0_segments,
                        est_seconds,
                        total_points,
                    });
                });
            }
            OperationMode::Rotary4Axis => {
                let Some(mesh) = &self.mesh else {
                    self.is_generating = false;
                    return;
                };
                let mesh = Arc::clone(mesh);
                let max_r = mesh
                    .raw_tris
                    .iter()
                    .flat_map(|&(a, b, c)| [a, b, c])
                    .map(|v| v.y.hypot(v.z))
                    .fold(0.0_f64, f64::max);

                let est_steps = match params.rotary_pattern {
                    RotaryPattern::CircularHelix => {
                        let span_x = (mesh.max.x - mesh.min.x).max(0.0);
                        (span_x / params.stepover.max(0.05))
                            .ceil()
                            .max(1.0)
                            .min(2000.0) as usize
                    }
                    RotaryPattern::LengthwiseAxial => {
                        let ref_r = max_r.max(0.5 * params.tool_diameter).max(1.0);
                        let raw_passes = ((2.0 * std::f64::consts::PI * ref_r)
                            / params.stepover.max(0.05))
                        .ceil();
                        raw_passes.max(8.0).min(2000.0) as usize
                    }
                };
                self.total_steps = est_steps;
                self.status_msg = match params.rotary_pattern {
                    RotaryPattern::CircularHelix => {
                        format!("Generating {} circular rotary turns...", est_steps)
                    }
                    RotaryPattern::LengthwiseAxial => {
                        format!("Generating {} lengthwise rotary passes...", est_steps)
                    }
                };
                std::thread::spawn(move || {
                    let out = generate_rotary_toolpath(
                        &mesh.raw_tris,
                        mesh.min.x,
                        mesh.max.x,
                        max_r,
                        params.rotary_min_radius,
                        params.tool_diameter,
                        params.stepover,
                        params.tolerance,
                        5.0,
                        params.feed_rate,
                        params.plunge_rate,
                        params.rotary_gcode_mode,
                        params.rotary_pattern,
                        Some(&progress),
                    );
                    let _ = tx.send(ToolpathResult {
                        gcode: out.gcode,
                        default_filename: "relief_rotary_4axis.nc".into(),
                        g1_segments: out.g1_segments,
                        g0_segments: out.g0_segments,
                        est_seconds: out.est_seconds,
                        total_points: out.total_points,
                    });
                });
            }

            OperationMode::Pocket2D => {
                let Some(vec2d) = &self.vec2d else {
                    self.is_generating = false;
                    return;
                };
                let vec2d = Arc::clone(vec2d);
                self.total_steps = 1;
                self.status_msg = "Generating 2D pocket toolpath...".into();
                std::thread::spawn(move || {
                    let (loops_3d, gcode) = generate_2d_pocket_toolpath(
                        &vec2d,
                        params.tool_diameter,
                        params.rough_stepover,
                        params.pocket_depth,
                        params.stepdown,
                        params.rough_grid_step.min(0.15),
                        params.safe_z,
                        params.feed_rate,
                        params.plunge_rate,
                    );
                    progress.store(1, Ordering::Relaxed);
                    let (g1_segments, g0_segments, total_g1_dist, total_points) =
                        loops_to_segments(&loops_3d, params.safe_z, 0.0);
                    let est_seconds = (total_g1_dist / params.feed_rate.max(1.0)) * 60.0;
                    let _ = tx.send(ToolpathResult {
                        gcode,
                        default_filename: "pocket_2d.nc".into(),
                        g1_segments,
                        g0_segments,
                        est_seconds,
                        total_points,
                    });
                });
            }
            OperationMode::PcbTraceIsolation => {
                let Some(pcb) = &self.pcb else {
                    self.is_generating = false;
                    return;
                };
                let pcb = Arc::clone(pcb);
                self.total_steps = 1;
                self.status_msg = "Generating PCB trace isolation paths...".into();
                std::thread::spawn(move || {
                    let (loops_3d, gcode) = generate_pcb_isolation_toolpath(
                        &pcb,
                        params.tool_diameter,
                        params.pcb_v_angle,
                        params.pcb_cut_depth,
                        params.pcb_passes,
                        0.3,
                        0.025,
                        params.safe_z,
                        params.feed_rate,
                        params.plunge_rate,
                    );
                    progress.store(1, Ordering::Relaxed);
                    let (g1_segments, g0_segments, total_g1_dist, total_points) =
                        loops_to_segments(&loops_3d, params.safe_z, 0.0);
                    let est_seconds = (total_g1_dist / params.feed_rate.max(1.0)) * 60.0;
                    let _ = tx.send(ToolpathResult {
                        gcode,
                        default_filename: "pcb_isolation.nc".into(),
                        g1_segments,
                        g0_segments,
                        est_seconds,
                        total_points,
                    });
                });
            }
            OperationMode::PcbBoardCutout => {
                let Some(pcb) = &self.pcb else {
                    self.is_generating = false;
                    return;
                };
                let pcb = Arc::clone(pcb);
                self.total_steps = 1;
                self.status_msg = "Generating PCB board edge cutout...".into();
                std::thread::spawn(move || {
                    let (loops_3d, gcode) = generate_pcb_cutout_toolpath(
                        &pcb,
                        params.tool_diameter,
                        params.drill_depth,
                        params.stepdown,
                        0.05,
                        params.safe_z,
                        params.feed_rate,
                        params.plunge_rate,
                    );
                    progress.store(1, Ordering::Relaxed);
                    let (g1_segments, g0_segments, total_g1_dist, total_points) =
                        loops_to_segments(&loops_3d, params.safe_z, 0.0);
                    let est_seconds = (total_g1_dist / params.feed_rate.max(1.0)) * 60.0;
                    let _ = tx.send(ToolpathResult {
                        gcode,
                        default_filename: "pcb_cutout.nc".into(),
                        g1_segments,
                        g0_segments,
                        est_seconds,
                        total_points,
                    });
                });
            }
            OperationMode::HoleDrilling => {
                let Some(drl) = &self.drl else {
                    self.is_generating = false;
                    return;
                };
                let drl = Arc::clone(drl);
                let filter_tool = if params.drill_filter_tool > 0 {
                    Some(params.drill_filter_tool)
                } else {
                    None
                };
                self.total_steps = 1;
                self.status_msg = "Generating peck-drilling toolpath...".into();
                std::thread::spawn(move || {
                    let (g1_segments, g0_segments, gcode, hole_count) = generate_drill_toolpath(
                        &drl,
                        filter_tool,
                        params.drill_depth,
                        params.drill_peck,
                        params.safe_z,
                        params.plunge_rate,
                    );
                    progress.store(1, Ordering::Relaxed);
                    let total_dist: f64 = g1_segments
                        .iter()
                        .map(|&(a, b)| (b - a).magnitude() as f64)
                        .sum();
                    let est_seconds = (total_dist / params.plunge_rate.max(1.0)) * 60.0;
                    let _ = tx.send(ToolpathResult {
                        gcode,
                        default_filename: "pcb_drill.nc".into(),
                        g1_segments,
                        g0_segments,
                        est_seconds,
                        total_points: hole_count,
                    });
                });
            }
        }
    }
    fn export_gcode_dialog(&mut self) {
        let Some(res) = &self.last_result else { return };
        let Some(path) = rfd::FileDialog::new()
            .set_file_name(&res.default_filename)
            .add_filter("G-Code", &["nc", "gcode", "tap"])
            .save_file()
        else {
            return;
        };
        match fs::write(&path, &res.gcode) {
            Ok(_) => self.status_msg = format!("Exported G-code to {}", path.display()),
            Err(e) => self.status_msg = format!("Export failed: {e}"),
        }
    }
}
fn loops_to_segments(
    loops_3d: &[Vec<DVec3>],
    safe_z: f64,
    vis_z_lift: f64,
) -> (Vec<(Vec3, Vec3)>, Vec<(Vec3, Vec3)>, f64, usize) {
    let mut g1_segments = Vec::new();
    let mut g0_segments = Vec::new();
    let mut total_g1_dist = 0.0;
    let mut total_points = 0;
    for loop_pts in loops_3d {
        let Some(&first) = loop_pts.first() else {
            continue;
        };
        let safe_start = vec3(first.x as f32, first.y as f32, safe_z as f32);
        let vis_first = vec3(
            first.x as f32,
            first.y as f32,
            (first.z + vis_z_lift) as f32,
        );
        g0_segments.push((safe_start, vis_first));
        total_points += 1;
        let mut prev = first;
        for &pt in loop_pts.iter().skip(1) {
            let vis_prev = vec3(prev.x as f32, prev.y as f32, (prev.z + vis_z_lift) as f32);
            let vis_curr = vec3(pt.x as f32, pt.y as f32, (pt.z + vis_z_lift) as f32);
            g1_segments.push((vis_prev, vis_curr));
            total_g1_dist += pt.distance(prev);
            total_points += 1;
            prev = pt;
        }
        let vis_last = vec3(prev.x as f32, prev.y as f32, (prev.z + vis_z_lift) as f32);
        let safe_end = vec3(prev.x as f32, prev.y as f32, safe_z as f32);
        g0_segments.push((vis_last, safe_end));
    }
    (g1_segments, g0_segments, total_g1_dist, total_points)
}
impl eframe::App for ReliefCamApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(rx) = &self.result_rx {
            if let Ok(res) = rx.try_recv() {
                {
                    let mut vp = self.viewport_3d.lock().unwrap();
                    vp.set_toolpaths(&res.g1_segments, &res.g0_segments);
                    vp.set_scrub_progress(1.0, self.params.tool_diameter);
                }
                let mins = (res.est_seconds / 60.0).floor() as u64;
                let secs = (res.est_seconds % 60.0).round() as u64;
                self.status_msg = format!(
                    "Done: {} pts | Est. Time: {}m {:02}s",
                    res.total_points, mins, secs
                );
                self.last_result = Some(res);
                self.sim_progress = 1.0;
                self.is_playing = false;
                self.is_generating = false;
                self.result_rx = None;
            }
        }
        if self.is_generating {
            ctx.request_repaint();
        }
        if self.controller.is_connected() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        egui::SidePanel::left("cam_sidebar")
            .default_width(310.0)
            .min_width(300.0)
            .max_width(335.0)
            .resizable(false)
            .show(ctx, |ui| {
                ui.heading("3D Relief & 2D/PCB CAM");
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Load STL...").clicked() && !self.is_generating {
                        self.load_stl_dialog();
                    }
                    if ui.button("Load SVG / DXF...").clicked() && !self.is_generating {
                        self.load_2d_dialog();
                    }
                });
                ui.horizontal(|ui| {
                    if ui.button("Load PCB (.gbr/.svg)...").clicked() && !self.is_generating {
                        self.load_pcb_dialog();
                    }
                    if ui.button("Load Drill (.drl)...").clicked() && !self.is_generating {
                        self.load_drl_dialog();
                    }
                });
                let has_any_file = self.raw_mesh.is_some()
                    || self.raw_vec2d.is_some()
                    || self.raw_pcb.is_some()
                    || self.raw_drl.is_some();
                if has_any_file {
                    ui.add_space(8.0);
                    ui.label(egui::RichText::new("Work Zero (Origin)").strong());
                    let mut changed = false;
                    ui.horizontal(|ui| {
                        ui.label("XY:");
                        changed |= ui
                            .selectable_value(
                                &mut self.params.xy_origin,
                                XyOrigin::BottomLeft,
                                "Bottom-Left",
                            )
                            .changed();
                        changed |= ui
                            .selectable_value(
                                &mut self.params.xy_origin,
                                XyOrigin::Center,
                                "Center",
                            )
                            .changed();
                    });
                    if matches!(
                        self.params.mode,
                        OperationMode::Finishing | OperationMode::WaterlineRoughing
                    ) {
                        ui.horizontal(|ui| {
                            ui.label("Z0:");
                            changed |= ui
                                .selectable_value(
                                    &mut self.params.z_origin,
                                    ZOrigin::StockTop,
                                    "Stock Top",
                                )
                                .changed();
                            changed |= ui
                                .selectable_value(
                                    &mut self.params.z_origin,
                                    ZOrigin::BedBottom,
                                    "Bed Bottom",
                                )
                                .changed();
                        });
                    }
                    if matches!(
                        self.params.mode,
                        OperationMode::PcbTraceIsolation
                            | OperationMode::PcbBoardCutout
                            | OperationMode::HoleDrilling
                    ) {
                        changed |= ui
                            .checkbox(&mut self.params.pcb_mirror_x, "Mirror X (Bottom Layer)")
                            .changed();
                    }
                    if changed && !self.is_generating {
                        self.apply_origin_alignment();
                    }
                }
                ui.add_space(10.0);
                ui.label(egui::RichText::new("Operation").strong());
                let mut mode_changed = false;
                ui.horizontal_wrapped(|ui| {
                    mode_changed |= ui
                        .selectable_value(
                            &mut self.params.mode,
                            OperationMode::WaterlineRoughing,
                            "Roughing",
                        )
                        .changed();
                    mode_changed |= ui
                        .selectable_value(
                            &mut self.params.mode,
                            OperationMode::Finishing,
                            "3-Axis Finish",
                        )
                        .changed();
                    mode_changed |= ui
                        .selectable_value(
                            &mut self.params.mode,
                            OperationMode::Rotary4Axis,
                            "4-Axis Rotary",
                        )
                        .changed();
                    mode_changed |= ui
                        .selectable_value(
                            &mut self.params.mode,
                            OperationMode::Pocket2D,
                            "2D Pocket",
                        )
                        .changed();
                    mode_changed |= ui
                        .selectable_value(
                            &mut self.params.mode,
                            OperationMode::PcbTraceIsolation,
                            "PCB Traces",
                        )
                        .changed();
                    mode_changed |= ui
                        .selectable_value(
                            &mut self.params.mode,
                            OperationMode::PcbBoardCutout,
                            "PCB Cutout",
                        )
                        .changed();
                    mode_changed |= ui
                        .selectable_value(
                            &mut self.params.mode,
                            OperationMode::HoleDrilling,
                            "Drill Holes",
                        )
                        .changed();
                });
                if mode_changed && !self.is_generating {
                    self.apply_origin_alignment();
                }
                ui.add_space(10.0);
                let cutter_title = match self.params.mode {
                    OperationMode::Finishing => "Ball-Nose Cutter",
                    OperationMode::WaterlineRoughing => "Flat Roughing Endmill",
                    OperationMode::Rotary4Axis => "Rotary Ball-Nose Cutter",
                    OperationMode::Pocket2D => "Flat Pocket Endmill",
                    OperationMode::PcbTraceIsolation => "V-Bit Engraving Cutter",
                    OperationMode::PcbBoardCutout => "Corn / Endmill Cutter",
                    OperationMode::HoleDrilling => "PCB Drill Bit",
                };
                ui.label(egui::RichText::new(cutter_title).strong());
                if self.params.mode != OperationMode::HoleDrilling {
                    let dia_prefix = if self.params.mode == OperationMode::PcbTraceIsolation {
                        "Tip Diameter: "
                    } else {
                        "Diameter: "
                    };
                    ui.add(
                        egui::DragValue::new(&mut self.params.tool_diameter)
                            .speed(0.02)
                            .range(0.05..=25.4)
                            .prefix(dia_prefix)
                            .suffix(" mm"),
                    );
                }
                match self.params.mode {
                    OperationMode::Finishing => {
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.params.raster_pattern,
                                RasterPattern::Parallel0,
                                "0° Parallel",
                            );
                            ui.selectable_value(
                                &mut self.params.raster_pattern,
                                RasterPattern::Diagonal45,
                                "45° Diagonal",
                            );
                            ui.selectable_value(
                                &mut self.params.raster_pattern,
                                RasterPattern::CrossHatch0And90,
                                "Cross-Hatch",
                            );
                        });
                        ui.add(
                            egui::DragValue::new(&mut self.params.stepover)
                                .speed(0.01)
                                .range(0.02..=5.0)
                                .prefix("Stepover: ")
                                .suffix(" mm"),
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "Theoretical Scallop: {:.4} mm",
                                self.params.scallop_height()
                            ))
                            .small()
                            .weak(),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.tolerance)
                                .speed(0.001)
                                .range(0.001..=0.1)
                                .prefix("Tolerance: ")
                                .suffix(" mm"),
                        );
                    }
                    OperationMode::WaterlineRoughing => {
                        ui.add(
                            egui::DragValue::new(&mut self.params.stepdown)
                                .speed(0.1)
                                .range(0.1..=10.0)
                                .prefix("Z Stepdown: ")
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.rough_stepover)
                                .speed(0.1)
                                .range(0.2..=15.0)
                                .prefix("XY Stepover: ")
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.stock_to_leave)
                                .speed(0.05)
                                .range(0.0..=5.0)
                                .prefix("Stock to Leave: ")
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.rough_grid_step)
                                .speed(0.02)
                                .range(0.05..=2.0)
                                .prefix("Grid Resolution: ")
                                .suffix(" mm"),
                        );
                    }
                    OperationMode::Rotary4Axis => {
                        ui.horizontal(|ui| {
                            ui.label("Pattern:");
                            ui.selectable_value(
                                &mut self.params.rotary_pattern,
                                RotaryPattern::CircularHelix,
                                "Circular Helix",
                            );
                            ui.selectable_value(
                                &mut self.params.rotary_pattern,
                                RotaryPattern::LengthwiseAxial,
                                "Lengthwise",
                            );
                        });
                        let mut axis_changed = false;
                        ui.horizontal(|ui| {
                            ui.label("Model Axis:");
                            axis_changed |= ui
                                .selectable_value(&mut self.params.rotary_axis, 0, "X")
                                .changed();
                            axis_changed |= ui
                                .selectable_value(&mut self.params.rotary_axis, 1, "Y")
                                .changed();
                            axis_changed |= ui
                                .selectable_value(&mut self.params.rotary_axis, 2, "Z")
                                .changed();
                        });
                        if axis_changed && !self.is_generating {
                            self.apply_origin_alignment();
                        }
                        ui.horizontal(|ui| {
                            ui.label("Output:");
                            ui.selectable_value(&mut self.params.rotary_gcode_mode, 0, "A (deg)");
                            ui.selectable_value(&mut self.params.rotary_gcode_mode, 1, "Y (deg)");
                            ui.selectable_value(&mut self.params.rotary_gcode_mode, 2, "Y (arc)");
                        });
                        let step_label = match self.params.rotary_pattern {
                            RotaryPattern::CircularHelix => "X Stepover: ",
                            RotaryPattern::LengthwiseAxial => "Arc Stepover: ",
                        };
                        ui.add(
                            egui::DragValue::new(&mut self.params.stepover)
                                .speed(0.01)
                                .range(0.02..=5.0)
                                .prefix(step_label)
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.rotary_min_radius)
                                .speed(0.1)
                                .range(0.0..=50.0)
                                .prefix("Min Core Radius: ")
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.tolerance)
                                .speed(0.001)
                                .range(0.001..=0.1)
                                .prefix("Tolerance: ")
                                .suffix(" mm"),
                        );
                    }

                    OperationMode::Pocket2D => {
                        ui.add(
                            egui::DragValue::new(&mut self.params.pocket_depth)
                                .speed(0.1)
                                .range(0.1..=100.0)
                                .prefix("Target Depth: ")
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.stepdown)
                                .speed(0.1)
                                .range(0.1..=10.0)
                                .prefix("Z Stepdown: ")
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.rough_stepover)
                                .speed(0.1)
                                .range(0.1..=15.0)
                                .prefix("XY Stepover: ")
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.rough_grid_step)
                                .speed(0.01)
                                .range(0.02..=1.0)
                                .prefix("Grid Resolution: ")
                                .suffix(" mm"),
                        );
                    }
                    OperationMode::PcbTraceIsolation => {
                        ui.add(
                            egui::DragValue::new(&mut self.params.pcb_v_angle)
                                .speed(1.0)
                                .range(10.0..=90.0)
                                .prefix("V-Bit Angle: ")
                                .suffix(" deg"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.pcb_cut_depth)
                                .speed(0.005)
                                .range(0.01..=1.0)
                                .prefix("Cut Depth: ")
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.pcb_passes)
                                .speed(0.1)
                                .range(1..=10)
                                .prefix("Isolation Passes: "),
                        );
                        let eff_w = effective_vbit_width(
                            self.params.tool_diameter,
                            self.params.pcb_v_angle,
                            self.params.pcb_cut_depth,
                        );
                        ui.label(
                            egui::RichText::new(format!("Effective Cut Width: {:.3} mm", eff_w))
                                .small()
                                .weak(),
                        );
                    }
                    OperationMode::PcbBoardCutout => {
                        ui.add(
                            egui::DragValue::new(&mut self.params.drill_depth)
                                .speed(0.05)
                                .range(0.2..=10.0)
                                .prefix("Board Thickness: ")
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.stepdown)
                                .speed(0.05)
                                .range(0.1..=5.0)
                                .prefix("Z Stepdown: ")
                                .suffix(" mm"),
                        );
                    }
                    OperationMode::HoleDrilling => {
                        ui.add(
                            egui::DragValue::new(&mut self.params.drill_depth)
                                .speed(0.05)
                                .range(0.2..=25.0)
                                .prefix("Drill Depth: ")
                                .suffix(" mm"),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.params.drill_peck)
                                .speed(0.05)
                                .range(0.1..=10.0)
                                .prefix("Peck Depth: ")
                                .suffix(" mm"),
                        );
                        if let Some(drl) = &self.drl {
                            egui::ComboBox::from_id_salt("drill_tool_combo")
                                .selected_text(if self.params.drill_filter_tool == 0 {
                                    "Tool: All Holes".to_string()
                                } else {
                                    format!("Tool: T{}", self.params.drill_filter_tool)
                                })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.params.drill_filter_tool,
                                        0,
                                        "All Holes",
                                    );
                                    for &(t_num, dia) in &drl.tools {
                                        ui.selectable_value(
                                            &mut self.params.drill_filter_tool,
                                            t_num,
                                            format!("T{} ({:.2} mm)", t_num, dia),
                                        );
                                    }
                                });
                        }
                    }
                }
                ui.add_space(10.0);
                ui.label(egui::RichText::new("Feeds & Heights").strong());
                ui.add(
                    egui::DragValue::new(&mut self.params.feed_rate)
                        .speed(25.0)
                        .range(50.0..=15000.0)
                        .prefix("Feed Rate: ")
                        .suffix(" mm/min"),
                );
                ui.add(
                    egui::DragValue::new(&mut self.params.plunge_rate)
                        .speed(10.0)
                        .range(20.0..=5000.0)
                        .prefix("Plunge Rate: ")
                        .suffix(" mm/min"),
                );
                ui.add(
                    egui::DragValue::new(&mut self.params.safe_z)
                        .speed(0.5)
                        .range(0.5..=100.0)
                        .prefix("Safe Z: ")
                        .suffix(" mm"),
                );
                ui.add_space(14.0);
                let can_run = !self.is_generating
                    && match self.params.mode {
                        OperationMode::Pocket2D => self.vec2d.is_some(),
                        OperationMode::PcbTraceIsolation | OperationMode::PcbBoardCutout => {
                            self.pcb.is_some()
                        }
                        OperationMode::HoleDrilling => self.drl.is_some(),
                        _ => self.mesh.is_some(),
                    };
                ui.add_enabled_ui(can_run, |ui| {
                    if ui.button("Generate Toolpath").clicked() {
                        self.start_generation();
                    }
                });
                if self.is_generating {
                    let done = self.progress.load(Ordering::Relaxed);
                    let frac = (done as f32) / (self.total_steps.max(1) as f32);
                    ui.add(egui::ProgressBar::new(frac).show_percentage());
                }
                ui.add_space(6.0);
                ui.add_enabled_ui(self.last_result.is_some() && !self.is_generating, |ui| {
                    if ui.button("Export G-Code (.nc)...").clicked() {
                        self.export_gcode_dialog();
                    }
                });
                if self.last_result.is_some() && !self.is_generating {
                    ui.add_space(12.0);
                    ui.separator();
                    ui.label(egui::RichText::new("Simulation").strong());
                    ui.horizontal(|ui| {
                        let play_label = if self.is_playing { "Pause" } else { "Play" };
                        if ui.button(play_label).clicked() {
                            if self.sim_progress >= 1.0 {
                                self.sim_progress = 0.0;
                            }
                            self.is_playing = !self.is_playing;
                        }
                        if ui.button("Reset").clicked() {
                            self.is_playing = false;
                            self.sim_progress = 1.0;
                            self.viewport_3d
                                .lock()
                                .unwrap()
                                .set_scrub_progress(1.0, self.params.tool_diameter);
                        }
                    });
                    if self.is_playing {
                        let dt = ctx.input(|i| i.stable_dt).min(0.05);
                        self.sim_progress = (self.sim_progress + dt * 0.15).min(1.0);
                        if self.sim_progress >= 1.0 {
                            self.is_playing = false;
                        }
                        self.viewport_3d
                            .lock()
                            .unwrap()
                            .set_scrub_progress(self.sim_progress, self.params.tool_diameter);
                        ctx.request_repaint();
                    }
                    let slider = egui::Slider::new(&mut self.sim_progress, 0.0..=1.0)
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0));
                    if ui.add(slider).changed() {
                        self.is_playing = false;
                        self.viewport_3d
                            .lock()
                            .unwrap()
                            .set_scrub_progress(self.sim_progress, self.params.tool_diameter);
                    }
                }
                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(&self.status_msg).small());
                    ui.separator();
                });
            });
        egui::SidePanel::right("cnc_sender_panel")
            .default_width(275.0)
            .min_width(265.0)
            .max_width(290.0)
            .resizable(false)
            .show(ctx, |ui| {
                ui.heading("GRBL / FluidNC");
                ui.separator();
                let telem = self.controller.telemetry.lock().unwrap().clone();
                ui.horizontal(|ui| {
                    if ui.button("Refresh").clicked() && !telem.connected {
                        self.available_ports = GrblController::list_ports();
                        if self.selected_port.is_empty() {
                            if let Some(first) = self.available_ports.first() {
                                self.selected_port = first.clone();
                            }
                        }
                    }
                    egui::ComboBox::from_id_salt("usb_port_combo")
                        .selected_text(if self.selected_port.is_empty() {
                            "Select Port"
                        } else {
                            &self.selected_port
                        })
                        .width(120.0)
                        .show_ui(ui, |ui| {
                            for p in &self.available_ports {
                                ui.selectable_value(&mut self.selected_port, p.clone(), p);
                            }
                        });
                });
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("baud_combo")
                        .selected_text(format!("{}", self.baud_rate))
                        .width(85.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.baud_rate, 115200, "115200");
                            ui.selectable_value(&mut self.baud_rate, 250000, "250000");
                        });
                    if !telem.connected {
                        if ui.button("Connect").clicked() && !self.selected_port.is_empty() {
                            self.controller.connect(&self.selected_port, self.baud_rate);
                        }
                    } else if ui.button("Disconnect").clicked() {
                        self.controller.disconnect();
                    }
                });
                ui.add_space(8.0);
                ui.separator();
                ui.label(
                    egui::RichText::new(format!("State: {}", telem.state))
                        .strong()
                        .color(if telem.state == "Alarm" || telem.state == "ALARM" {
                            egui::Color32::from_rgb(255, 85, 85)
                        } else if telem.connected {
                            egui::Color32::from_rgb(80, 235, 140)
                        } else {
                            egui::Color32::GRAY
                        }),
                );
                egui::Grid::new("dro_grid")
                    .spacing([12.0, 4.0])
                    .show(ui, |ui| {
                        let labels = ["X", "Y", "Z", "A"];
                        for i in 0..4 {
                            let lbl = labels.get(i).copied().unwrap_or("?");
                            let val = telem.wpos.get(i).copied().unwrap_or(0.0);
                            ui.label(egui::RichText::new(lbl).monospace().strong());
                            ui.label(egui::RichText::new(format!("{val:>9.3} mm")).monospace());
                            ui.end_row();
                        }
                    });
                ui.add_space(6.0);
                ui.add_enabled_ui(telem.connected && !telem.is_streaming, |ui| {
                    ui.horizontal(|ui| {
                        if ui.button("Zero XY").clicked() {
                            self.controller.send_line("G10 L20 P1 X0 Y0");
                        }
                        if ui.button("Zero Z").clicked() {
                            self.controller.send_line("G10 L20 P1 Z0");
                        }
                        if ui.button("Zero A").clicked() {
                            self.controller.send_line("G10 L20 P1 A0");
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Home ($H)").clicked() {
                            self.controller.send_line("$H");
                        }
                        if ui.button("Unlock ($X)").clicked() {
                            self.controller.send_line("$X");
                        }
                    });
                });
                ui.add_space(8.0);
                ui.separator();
                ui.label(egui::RichText::new("Jog Control").strong());
                ui.horizontal(|ui| {
                    ui.label("Step:");
                    for s in [0.1, 1.0, 10.0, 25.0] {
                        ui.selectable_value(&mut self.jog_step, s, format!("{s}"));
                    }
                });
                ui.add_enabled_ui(telem.connected && !telem.is_streaming, |ui| {
                    egui::Grid::new("jog_pad")
                        .spacing([6.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("");
                            if ui.button(" +Y ").clicked() {
                                self.controller.jog('Y', self.jog_step, self.jog_feed);
                            }
                            ui.label("");
                            if ui.button(" +Z ").clicked() {
                                self.controller.jog('Z', self.jog_step, self.jog_feed);
                            }
                            ui.end_row();
                            if ui.button(" -X ").clicked() {
                                self.controller.jog('X', -self.jog_step, self.jog_feed);
                            }
                            if ui.button(" +A ").clicked() {
                                self.controller.jog('A', self.jog_step * 5.0, self.jog_feed);
                            }
                            if ui.button(" +X ").clicked() {
                                self.controller.jog('X', self.jog_step, self.jog_feed);
                            }
                            if ui.button(" -A ").clicked() {
                                self.controller
                                    .jog('A', -self.jog_step * 5.0, self.jog_feed);
                            }
                            ui.end_row();
                            ui.label("");
                            if ui.button(" -Y ").clicked() {
                                self.controller.jog('Y', -self.jog_step, self.jog_feed);
                            }
                            ui.label("");
                            if ui.button(" -Z ").clicked() {
                                self.controller.jog('Z', -self.jog_step, self.jog_feed);
                            }
                            ui.end_row();
                        });
                });
                ui.add_space(8.0);
                ui.separator();
                ui.label(egui::RichText::new("G-Code Sender").strong());
                let can_send = telem.connected && !telem.is_streaming && self.last_result.is_some();
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(can_send, |ui| {
                        if ui.button("Run Toolpath").clicked() {
                            if let Some(res) = &self.last_result {
                                self.controller.start_gcode_job(&res.gcode);
                            }
                        }
                    });
                    ui.add_enabled_ui(telem.connected, |ui| {
                        if ui.button("Hold (!)").clicked() {
                            self.controller.send_realtime(b'!');
                        }
                        if ui.button("Resume (~)").clicked() {
                            self.controller.send_realtime(b'~');
                        }
                    });
                });
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(telem.is_streaming, |ui| {
                        if ui.button("Stop Job").clicked() {
                            self.controller.stop_job();
                        }
                    });
                    ui.add_enabled_ui(telem.connected, |ui| {
                        if ui.button("Reset (Ctrl-X)").clicked() {
                            self.controller.send_realtime(0x18);
                        }
                    });
                });
                if telem.lines_total > 0 {
                    let frac = (telem.lines_sent as f32) / (telem.lines_total.max(1) as f32);
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .text(format!("{}/{} lines", telem.lines_sent, telem.lines_total)),
                    );
                }
                ui.add_space(6.0);
                ui.label(egui::RichText::new(&telem.last_message).small().weak());
            });
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(egui::Color32::from_rgb(26, 28, 32)))
            .show(ctx, |ui| {
                let (rect, response) =
                    ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
                {
                    let mut vp = self.viewport_3d.lock().unwrap();
                    let ppp = ctx.pixels_per_point();
                    let mut events = Vec::new();
                    let primary_down = ui.input(|i| i.pointer.primary_down());
                    let secondary_down = ui.input(|i| i.pointer.secondary_down());
                    let middle_down = ui.input(|i| i.pointer.middle_down());
                    let shift_down = ui.input(|i| i.modifiers.shift);
                    if response.hovered() || response.dragged() {
                        let pointer_delta = ui.input(|i| i.pointer.delta()) * ppp;
                        if pointer_delta.length_sq() > 0.0 {
                            if secondary_down || middle_down || (primary_down && shift_down) {
                                vp.pan_camera(three_d::vec2(pointer_delta.x, pointer_delta.y));
                            } else if primary_down {
                                events.push(three_d::Event::MouseMotion {
                                    button: Some(MouseButton::Left),
                                    delta: (pointer_delta.x, -pointer_delta.y),
                                    position: PhysicalPoint { x: 0.0, y: 0.0 },
                                    modifiers: Modifiers::default(),
                                    handled: false,
                                });
                            }
                        }
                    }
                    if response.hovered() {
                        let scroll = ui.input(|i| i.raw_scroll_delta.y);
                        if scroll.abs() > 0.0 {
                            events.push(three_d::Event::MouseWheel {
                                delta: (0.0, scroll),
                                position: PhysicalPoint { x: 0.0, y: 0.0 },
                                modifiers: Modifiers::default(),
                                handled: false,
                            });
                        }
                    }
                    vp.handle_camera_events(&mut events);
                }
                let viewport_clone = Arc::clone(&self.viewport_3d);
                let callback = egui::PaintCallback {
                    rect,
                    callback: Arc::new(egui_glow::CallbackFn::new(move |info, _painter| {
                        let vp_rect = info.viewport_in_pixels();
                        let td_viewport = Viewport {
                            x: vp_rect.left_px,
                            y: vp_rect.from_bottom_px,
                            width: vp_rect.width_px.max(1) as u32,
                            height: vp_rect.height_px.max(1) as u32,
                        };
                        viewport_clone.lock().unwrap().paint(td_viewport);
                    })),
                };
                ui.painter().add(callback);
            });
    }
}
