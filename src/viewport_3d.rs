use egui::{Align2, Color32, CursorIcon, FontId, Mesh, Painter, Pos2, Rect, Stroke, Ui};

use crate::fold_3d::{FoldedMesh3D, Vec3};

#[derive(Debug, Clone)]
pub struct Camera3D {
    pub yaw: f64,      // radians around +Z
    pub pitch: f64,    // radians elevation from XY plane
    pub distance: f64, // mm from target
    pub target: Vec3,
    pub auto_fitted: bool,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            yaw: -0.68,
            pitch: 0.56,
            distance: 320.0,
            target: Vec3::ZERO,
            auto_fitted: false,
        }
    }
}

impl Camera3D {
    pub fn fit(&mut self, mesh: &FoldedMesh3D) {
        self.target = mesh.center;
        self.distance = (mesh.radius * 3.1).clamp(60.0, 6000.0);
        self.auto_fitted = true;
    }

    fn basis(&self) -> (Vec3, Vec3, Vec3, Vec3) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        // Eye position around target (+Z is up)
        let dir_from_target = Vec3::new(cp * cy, cp * sy, sp);
        let eye = self.target + dir_from_target * self.distance;
        let forward = (self.target - eye).normalized();
        let world_up = Vec3::new(0.0, 0.0, 1.0);
        let right = forward.cross(world_up).normalized();
        let up = right.cross(forward).normalized();
        (eye, right, up, forward)
    }

    fn project(&self, p: Vec3, rect: Rect, eye: Vec3, right: Vec3, up: Vec3, forward: Vec3) -> Option<(Pos2, f64)> {
        let rel = p - eye;
        let z = rel.dot(forward);
        if z < 2.0 {
            return None;
        }
        let x = rel.dot(right);
        let y = rel.dot(up);
        let focal = (rect.height().min(rect.width()) as f64) * 1.15;
        let sx = rect.center().x + ((x / z) * focal) as f32;
        let sy = rect.center().y - ((y / z) * focal) as f32;
        Some((Pos2::new(sx, sy), z))
    }
}

fn shade_color(base: [u8; 3], normal: Vec3, view_dir: Vec3) -> Color32 {
    // Flip normal if viewed from back side (double-sided lighting safety)
    let n = if normal.dot(view_dir) < 0.0 {
        normal * -1.0
    } else {
        normal
    };
    let key_dir = Vec3::new(0.45, -0.55, 0.70).normalized();
    let fill_dir = Vec3::new(-0.60, 0.45, 0.45).normalized();

    let key = n.dot(key_dir).max(0.0);
    let fill = n.dot(fill_dir).max(0.0);
    let ambient = 0.34;
    let light = (ambient + 0.62 * key + 0.24 * fill).clamp(0.18, 1.12);

    let r = ((base[0] as f64) * light).clamp(0.0, 255.0) as u8;
    let g = ((base[1] as f64) * light).clamp(0.0, 255.0) as u8;
    let b = ((base[2] as f64) * light).clamp(0.0, 255.0) as u8;
    Color32::from_rgb(r, g, b)
}

fn draw_floor_grid(
    painter: &Painter,
    rect: Rect,
    cam: &Camera3D,
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    center_xy: Vec3,
    extent: f64,
) {
    let step = if extent > 400.0 {
        50.0
    } else if extent > 180.0 {
        25.0
    } else {
        10.0
    };
    let half = ((extent / step).ceil() as i32).clamp(4, 14);
    let cx = (center_xy.x / step).round() * step;
    let cy = (center_xy.y / step).round() * step;
    let z0 = -2.0;

    let grid_stroke = Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(160, 180, 205, 12));
    let axis_stroke = Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(56, 189, 248, 32));

    for i in -half..=half {
        let offset = (i as f64) * step;
        let s = if i == 0 { axis_stroke } else { grid_stroke };
        let a = Vec3::new(cx + offset, cy - (half as f64) * step, z0);
        let b = Vec3::new(cx + offset, cy + (half as f64) * step, z0);
        if let (Some((pa, _)), Some((pb, _))) = (
            cam.project(a, rect, eye, right, up, forward),
            cam.project(b, rect, eye, right, up, forward),
        ) {
            painter.line_segment([pa, pb], s);
        }

        let c = Vec3::new(cx - (half as f64) * step, cy + offset, z0);
        let d = Vec3::new(cx + (half as f64) * step, cy + offset, z0);
        if let (Some((pc, _)), Some((pd, _))) = (
            cam.project(c, rect, eye, right, up, forward),
            cam.project(d, rect, eye, right, up, forward),
        ) {
            painter.line_segment([pc, pd], s);
        }
    }
}

pub fn show_3d_viewport(
    ui: &mut Ui,
    cam: &mut Camera3D,
    mesh_3d: &FoldedMesh3D,
    fold_progress: f64,
    light_canvas: bool,
) {
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    // Studio background matching 2D canvas (black or white)
    painter.rect_filled(
        rect,
        0.0,
        if light_canvas {
            Color32::from_rgb(0xf8, 0xfa, 0xfc)
        } else {
            Color32::from_rgb(0x05, 0x06, 0x08)
        },
    );

    if !cam.auto_fitted && !mesh_3d.tris.is_empty() {
        cam.fit(mesh_3d);
    }

    // Orbit (Left Drag)
    if response.dragged_by(egui::PointerButton::Primary) {
        let d = response.drag_delta();
        cam.yaw -= (d.x as f64) * 0.008;
        cam.pitch = (cam.pitch + (d.y as f64) * 0.007).clamp(-1.45, 1.50);
        ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
    } else if response.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::Grab);
    }

    // Pan (Right or Middle Drag)
    if response.dragged_by(egui::PointerButton::Secondary)
        || response.dragged_by(egui::PointerButton::Middle)
    {
        let d = response.drag_delta();
        let (_, right, up, _) = cam.basis();
        let scale = cam.distance * 0.0016;
        cam.target = cam.target - right * ((d.x as f64) * scale) + up * ((d.y as f64) * scale);
        ui.ctx().set_cursor_icon(CursorIcon::Move);
    }

    // Zoom (Wheel)
    if response.hovered() {
        let scroll_y = ui.ctx().input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.5 {
            let factor = if scroll_y > 0.0 { 0.89 } else { 1.0 / 0.89 };
            cam.distance = (cam.distance * factor).clamp(35.0, 9000.0);
        }
    }

    // Double-click to re-center 3D camera
    if response.double_clicked() && !mesh_3d.tris.is_empty() {
        cam.fit(mesh_3d);
    }

    let (eye, right, up, forward) = cam.basis();

    // 1. Perspective Floor Grid
    draw_floor_grid(
        &painter,
        rect,
        cam,
        eye,
        right,
        up,
        forward,
        mesh_3d.center,
        mesh_3d.radius.max(120.0) * 1.6,
    );

    if mesh_3d.tris.is_empty() {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Dibuja o importa un troquel con caras cerradas\ny líneas rojas (hendido) para verlo plegarse en 3D.",
            FontId::proportional(14.0),
            Color32::from_rgb(0x94, 0xa3, 0xb8),
        );
        return;
    }

    // 2. Project & Depth-sort triangles back-to-front (Painter's algorithm on GPU Mesh)
    struct ProjectedTri {
        depth: f64,
        pa: Pos2,
        pb: Pos2,
        pc: Pos2,
        col: Color32,
    }

    let mut draw_list: Vec<ProjectedTri> = Vec::with_capacity(mesh_3d.tris.len());
    for tri in &mesh_3d.tris {
        let center_tri = (tri.a + tri.b + tri.c) * (1.0 / 3.0);
        let view_dir = (eye - center_tri).normalized();
        // Backface culling for closed extruded solid
        if tri.normal.dot(view_dir) <= -0.02 {
            continue;
        }
        let (Some((pa, za)), Some((pb, zb)), Some((pc, zc))) = (
            cam.project(tri.a, rect, eye, right, up, forward),
            cam.project(tri.b, rect, eye, right, up, forward),
            cam.project(tri.c, rect, eye, right, up, forward),
        ) else {
            continue;
        };
        let depth = (za + zb + zc) / 3.0;
        let col = shade_color(tri.color, tri.normal, view_dir);
        draw_list.push(ProjectedTri {
            depth,
            pa,
            pb,
            pc,
            col,
        });
    }

    // Far-to-near sort
    draw_list.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));

    // Pack all shaded triangles into a single GPU Mesh!
    let mut gpu_mesh = Mesh::default();
    for t in &draw_list {
        let base_idx = gpu_mesh.vertices.len() as u32;
        gpu_mesh.colored_vertex(t.pa, t.col);
        gpu_mesh.colored_vertex(t.pb, t.col);
        gpu_mesh.colored_vertex(t.pc, t.col);
        gpu_mesh.add_triangle(base_idx, base_idx + 1, base_idx + 2);
    }
    if !gpu_mesh.indices.is_empty() {
        painter.add(egui::Shape::mesh(gpu_mesh));
    }

    // 3. Crisp crease highlights
    let [fr, fg, fb] = crate::model::StrokeKind::Fold.default_rgb();
    let crease_stroke = Stroke::new(1.4_f32, Color32::from_rgba_unmultiplied(fr, fg, fb, 185));
    for &(a, b, is_fold) in &mesh_3d.outline_edges {
        if !is_fold {
            continue;
        }
        if let (Some((pa, _)), Some((pb, _))) = (
            cam.project(a, rect, eye, right, up, forward),
            cam.project(b, rect, eye, right, up, forward),
        ) {
            painter.line_segment([pa, pb], crease_stroke);
        }
    }

    // 4. Clean 3D HUD overlay
    let badge_pos = Pos2::new(rect.min.x + 12.0, rect.min.y + 10.0);
    painter.text(
        badge_pos,
        Align2::LEFT_TOP,
        format!(
            "VISTA 3D · Plegado {:.0}% ({:.0}°) · {} caras plegadas",
            fold_progress * 100.0,
            fold_progress * 90.0,
            mesh_3d.folded_count
        ),
        FontId::proportional(12.0),
        Color32::from_rgb(0x38, 0xbd, 0xf8),
    );
    painter.text(
        Pos2::new(rect.center().x, rect.max.y - 10.0),
        Align2::CENTER_BOTTOM,
        "Arrastrar izq: Orbitar · Der/Central: Pan · Rueda: Zoom · Doble clic: Centrar",
        FontId::proportional(11.0),
        Color32::from_rgba_unmultiplied(0x94, 0xa3, 0xb8, 210),
    );
}
