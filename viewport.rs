use eframe::glow;
use std::sync::Arc;
use three_d::*;

const MAX_PREVIEW_G1_SEGMENTS: usize = 80_000;
const MAX_PREVIEW_G0_SEGMENTS: usize = 15_000;

pub struct CamViewport3D {
    ctx: Context,
    camera: Camera,
    control: OrbitControl,
    stl_mesh: Option<Gm<Mesh, PhysicalMaterial>>,
    origin_triad: Option<Gm<InstancedMesh, ColorMaterial>>,
    g1_lines: Option<Gm<InstancedMesh, ColorMaterial>>,
    g0_lines: Option<Gm<InstancedMesh, ColorMaterial>>,
    g1_transforms: Vec<Mat4>,
    g0_transforms: Vec<Mat4>,
    g1_endpoints: Vec<Vec3>,
    last_visible_count: usize,
    cutter_marker: Gm<Mesh, ColorMaterial>,
    show_cutter: bool,
    key_light: DirectionalLight,
    ambient_light: AmbientLight,
}

unsafe impl Send for CamViewport3D {}
unsafe impl Sync for CamViewport3D {}

impl CamViewport3D {
    pub fn new(gl: Arc<glow::Context>) -> Self {
        let ctx = Context::from_gl_context(gl).expect("Failed to create three-d context");

        let camera = Camera::new_perspective(
            Viewport::new_at_origo(800, 600),
            vec3(50.0, -120.0, 90.0),
            vec3(50.0, 50.0, 0.0),
            vec3(0.0, 0.0, 1.0),
            degrees(45.0),
            0.1,
            5000.0,
        );

        let control = OrbitControl::new(camera.target(), 1.0, 5000.0);
        let key_light = DirectionalLight::new(&ctx, 2.5, Srgba::WHITE, vec3(-0.5, 0.5, -1.0));
        let ambient_light = AmbientLight::new(&ctx, 0.35, Srgba::WHITE);
        let origin_triad = build_origin_triad(&ctx, 15.0);

        let sphere = CpuMesh::sphere(12);
        let marker_mat = ColorMaterial::new_opaque(
            &ctx,
            &CpuMaterial {
                albedo: Srgba::new(255, 220, 0, 255),
                ..Default::default()
            },
        );
        let cutter_marker = Gm::new(Mesh::new(&ctx, &sphere), marker_mat);

        Self {
            ctx,
            camera,
            control,
            stl_mesh: None,
            origin_triad,
            g1_lines: None,
            g0_lines: None,
            g1_transforms: Vec::new(),
            g0_transforms: Vec::new(),
            g1_endpoints: Vec::new(),
            last_visible_count: usize::MAX,
            cutter_marker,
            show_cutter: false,
            key_light,
            ambient_light,
        }
    }

    pub fn handle_camera_events(&mut self, events: &mut [Event]) {
        self.control.handle_events(&mut self.camera, events);
    }

    pub fn pan_camera(&mut self, delta_px: Vec2) {
        let pos = self.camera.position();
        let target = self.camera.target();
        let up = self.camera.up();

        let forward = (target - pos).normalize();
        let right = forward.cross(up).normalize();
        let cam_up = right.cross(forward).normalize();

        let dist = (target - pos).magnitude().max(1.0);
        let vp_h = self.camera.viewport().height.max(1) as f32;
        let scale = (2.0 * dist * (0.5 * 45.0_f32.to_radians()).tan()) / vp_h;

        let offset = (-right * delta_px.x + cam_up * delta_px.y) * scale;
        self.camera.set_view(pos + offset, target + offset, up);
        self.control.target = target + offset;
    }

    pub fn set_stl_mesh(&mut self, positions: Vec<Vec3>, normals: Vec<Vec3>) {
        if !positions.is_empty() {
            let mut min = vec3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
            let mut max = vec3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for p in &positions {
                min = vec3(min.x.min(p.x), min.y.min(p.y), min.z.min(p.z));
                max = vec3(max.x.max(p.x), max.y.max(p.y), max.z.max(p.z));
            }
            let c = (min + max) * 0.5;
            let diag = (max - min).magnitude().max(10.0);
            self.camera.set_view(
                c + vec3(0.0, -diag * 1.1, diag * 0.9),
                c,
                vec3(0.0, 0.0, 1.0),
            );
            self.control.target = c;
        }

        let cpu_mesh = CpuMesh {
            positions: Positions::F32(positions),
            normals: Some(normals),
            ..Default::default()
        };

        let mut material = PhysicalMaterial::new_opaque(
            &self.ctx,
            &CpuMaterial {
                albedo: Srgba::new(185, 165, 140, 255),
                roughness: 0.65,
                metallic: 0.05,
                ..Default::default()
            },
        );
        material.render_states.cull = Cull::Back;

        self.stl_mesh = Some(Gm::new(Mesh::new(&self.ctx, &cpu_mesh), material));
    }

    pub fn set_toolpaths(&mut self, g1_segments: &[(Vec3, Vec3)], g0_segments: &[(Vec3, Vec3)]) {
        self.g1_transforms =
            compute_decimated_transforms(g1_segments, 0.05, MAX_PREVIEW_G1_SEGMENTS);
        self.g0_transforms =
            compute_decimated_transforms(g0_segments, 0.035, MAX_PREVIEW_G0_SEGMENTS);
        self.g1_endpoints = decimate_endpoints(g1_segments, MAX_PREVIEW_G1_SEGMENTS);
        self.last_visible_count = usize::MAX;

        // Allocate GPU InstancedMeshes once
        self.g1_lines = create_instanced_cylinders(
            &self.ctx,
            &self.g1_transforms,
            Srgba::new(0, 230, 255, 255),
        );
        self.g0_lines = create_instanced_cylinders(
            &self.ctx,
            &self.g0_transforms,
            Srgba::new(255, 65, 65, 190),
        );

        self.set_scrub_progress(1.0, 3.175);
    }

    pub fn set_scrub_progress(&mut self, fraction: f32, tool_diameter: f64) {
        let frac = fraction.clamp(0.0, 1.0);
        let total = self.g1_transforms.len();
        if total == 0 {
            self.g1_lines = None;
            self.g0_lines = None;
            self.show_cutter = false;
            return;
        }

        let count = ((total as f32) * frac).round() as usize;

        // Only update GPU instance buffer when the visible segment count actually changes
        if count != self.last_visible_count {
            self.last_visible_count = count;
            if let Some(ref mut g1) = self.g1_lines {
                let visible = self.g1_transforms.get(0..count).unwrap_or(&[]);
                g1.set_instances(&Instances {
                    transformations: visible.to_vec(),
                    ..Default::default()
                });
            }
        }

        if count > 0 {
            if let Some(&tip_pos) = self.g1_endpoints.get(count - 1) {
                let r = (tool_diameter as f32 * 0.5).max(0.25);
                let center = tip_pos + vec3(0.0, 0.0, r);
                self.cutter_marker
                    .set_transformation(Mat4::from_translation(center) * Mat4::from_scale(r));
                self.show_cutter = true;
            }
        } else {
            self.show_cutter = false;
        }
    }

    pub fn paint(&mut self, viewport: Viewport) {
        self.camera.set_viewport(viewport);

        let fb_width = (viewport.x.max(0) as u32) + viewport.width;
        let fb_height = (viewport.y.max(0) as u32) + viewport.height;

        let screen = RenderTarget::screen(&self.ctx, fb_width, fb_height);
        screen.clear_partially(viewport.into(), ClearState::depth(1.0));

        let mut objects: Vec<&dyn Object> = Vec::with_capacity(5);
        if let Some(ref mesh) = self.stl_mesh {
            objects.push(mesh);
        }
        if let Some(ref triad) = self.origin_triad {
            objects.push(triad);
        }
        if self.last_visible_count > 0 {
            if let Some(ref g1) = self.g1_lines {
                objects.push(g1);
            }
        }
        if self.last_visible_count >= self.g1_transforms.len() {
            if let Some(ref g0) = self.g0_lines {
                objects.push(g0);
            }
        }
        if self.show_cutter {
            objects.push(&self.cutter_marker);
        }

        screen.render(
            &self.camera,
            &objects,
            &[&self.key_light, &self.ambient_light],
        );
    }
}

fn build_origin_triad(ctx: &Context, length: f32) -> Option<Gm<InstancedMesh, ColorMaterial>> {
    let radius = (length * 0.04).max(0.25);
    let unit_cyl = CpuMesh::cylinder(8);

    let x_mat = Mat4::from_nonuniform_scale(length, radius, radius);
    let y_mat =
        Mat4::from_angle_z(degrees(90.0)) * Mat4::from_nonuniform_scale(length, radius, radius);
    let z_mat =
        Mat4::from_angle_y(degrees(-90.0)) * Mat4::from_nonuniform_scale(length, radius, radius);

    let instances = Instances {
        transformations: vec![x_mat, y_mat, z_mat],
        colors: Some(vec![
            Srgba::new(235, 65, 65, 255),
            Srgba::new(65, 220, 95, 255),
            Srgba::new(65, 145, 255, 255),
        ]),
        ..Default::default()
    };

    let instanced = InstancedMesh::new(ctx, &instances, &unit_cyl);
    let mat = ColorMaterial::new_opaque(ctx, &CpuMaterial::default());
    Some(Gm::new(instanced, mat))
}

fn compute_decimated_transforms(
    segments: &[(Vec3, Vec3)],
    radius: f32,
    max_items: usize,
) -> Vec<Mat4> {
    if segments.is_empty() {
        return Vec::new();
    }
    let stride = (segments.len() / max_items.max(1)).max(1);
    let est_cap = (segments.len() / stride) + 1;
    let mut transforms = Vec::with_capacity(est_cap);

    let mut i = 0;
    while i < segments.len() {
        let Some(&(a, _)) = segments.get(i) else {
            break;
        };
        let end_idx = (i + stride - 1).min(segments.len() - 1);
        let Some(&(_, b)) = segments.get(end_idx) else {
            break;
        };
        i += stride;

        let delta = b - a;
        let len = delta.magnitude();
        if len < 1e-5 {
            continue;
        }
        let dir = delta / len;
        let rot = Quat::from_arc(vec3(1.0, 0.0, 0.0), dir, None);
        let mat = Mat4::from_translation(a)
            * Mat4::from(rot)
            * Mat4::from_nonuniform_scale(len, radius, radius);
        transforms.push(mat);
    }
    transforms
}
fn decimate_endpoints(segments: &[(Vec3, Vec3)], max_items: usize) -> Vec<Vec3> {
    if segments.is_empty() {
        return Vec::new();
    }
    let stride = (segments.len() / max_items.max(1)).max(1);
    let est_cap = (segments.len() / stride) + 1;
    let mut pts: Vec<Vec3> = Vec::with_capacity(est_cap);

    let mut i = 0;
    while i < segments.len() {
        let Some(&(a, b1)) = segments.get(i) else {
            break;
        };
        let end_idx = (i + stride - 1).min(segments.len() - 1);
        let Some(&(a2, b)) = segments.get(end_idx) else {
            break;
        };
        let _ = (b1, a2);
        i += stride;
        if (b - a).magnitude() >= 1e-5 {
            pts.push(b);
        }
    }
    pts
}
fn create_instanced_cylinders(
    ctx: &Context,
    transforms: &[Mat4],
    color: Srgba,
) -> Option<Gm<InstancedMesh, ColorMaterial>> {
    if transforms.is_empty() {
        return None;
    }
    let unit_cyl = CpuMesh::cylinder(4);
    let instances = Instances {
        transformations: transforms.to_vec(),
        ..Default::default()
    };
    let instanced_mesh = InstancedMesh::new(ctx, &instances, &unit_cyl);
    let material = ColorMaterial::new_opaque(
        ctx,
        &CpuMaterial {
            albedo: color,
            ..Default::default()
        },
    );
    Some(Gm::new(instanced_mesh, material))
}
