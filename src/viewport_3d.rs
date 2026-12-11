use egui::{Align2, Color32, CursorIcon, FontId, Mesh, Painter, Pos2, Rect, RichText, Stroke, Ui};

use crate::fold_3d::{FoldedMesh3D, Vec3};

/// Snapshot of an individual fold step for the 3D viewport's per-fold slider bar.
#[derive(Debug, Clone)]
pub struct FoldStepUi {
    pub label: String,
    pub angle_deg: f64,
    pub negative: bool,
    pub locked: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Viewport3DResult {
    pub picked_face_id: Option<usize>,
    pub hovered_canvas: bool,
    pub select_step: Option<usize>,
    pub set_active_step_angle: Option<f64>,
    pub toggle_active_step_lock: bool,
    pub toggle_active_step_negative: bool,
    pub delete_active_step: bool,
    pub master_timeline_interacted: bool,
}

fn pt_in_screen_tri(p: Pos2, a: Pos2, b: Pos2, c: Pos2) -> bool {
    let cross = |u: Pos2, v: Pos2, w: Pos2| (v.x - u.x) * (w.y - u.y) - (v.y - u.y) * (w.x - u.x);
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, a, p);
    let has_neg = c1 < 0.0 || c2 < 0.0 || c3 < 0.0;
    let has_pos = c1 > 0.0 || c2 > 0.0 || c3 > 0.0;
    !(has_neg && has_pos)
}

#[derive(Debug, Clone)]
pub struct Camera3D {
    pub yaw: f64,      // radians around +Z
    pub pitch: f64,    // radians elevation from XY plane
    pub distance: f64, // mm from target
    pub target: Vec3,
    pub auto_fitted: bool,
    pub orthographic: bool,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            yaw: -0.68,
            pitch: 0.56,
            distance: 320.0,
            target: Vec3::ZERO,
            auto_fitted: false,
            orthographic: false,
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
        let focal = (rect.height().min(rect.width()) as f64) * 1.15;
        if self.orthographic {
            let x = rel.dot(right);
            let y = rel.dot(up);
            let scale = focal / self.distance.max(20.0);
            let sx = rect.center().x + (x * scale) as f32;
            let sy = rect.center().y - (y * scale) as f32;
            Some((Pos2::new(sx, sy), z))
        } else {
            if z < 2.0 {
                return None;
            }
            let x = rel.dot(right);
            let y = rel.dot(up);
            let sx = rect.center().x + ((x / z) * focal) as f32;
            let sy = rect.center().y - ((y / z) * focal) as f32;
            Some((Pos2::new(sx, sy), z))
        }
    }
}

/// Interactive top-right 3D Axis Gizmo (like Blender) + Orthographic/Perspective & Isometric buttons.
/// Returns `true` if the pointer is interacting with the gizmo overlay (to block canvas orbit/pick).
fn draw_3d_axis_gizmo(
    ui: &mut Ui,
    painter: &Painter,
    rect: Rect,
    cam: &mut Camera3D,
    light_canvas: bool,
) -> bool {
    let radius = 32.0_f32;
    let center = Pos2::new(rect.max.x - radius - 14.0, rect.min.y + radius + 14.0);
    let gizmo_circle_rect = Rect::from_center_size(center, egui::vec2(radius * 2.0 + 4.0, radius * 2.0 + 4.0));
    let btn_y = center.y + radius + 8.0;
    let btn_w = 42.0_f32;
    let btn_h = 22.0_f32;
    let proj_rect = Rect::from_min_size(Pos2::new(center.x - btn_w - 2.0, btn_y), egui::vec2(btn_w, btn_h));
    let iso_rect = Rect::from_min_size(Pos2::new(center.x + 2.0, btn_y), egui::vec2(btn_w, btn_h));
    let full_gizmo_rect = gizmo_circle_rect.union(proj_rect).union(iso_rect);

    let hover_pos = ui.ctx().input(|i| i.pointer.hover_pos());
    let pointer_in_gizmo = hover_pos.map_or(false, |p| full_gizmo_rect.contains(p));
    let primary_clicked = ui.ctx().input(|i| i.pointer.primary_clicked());

    let disc_bg = if light_canvas {
        Color32::from_rgba_unmultiplied(0xe2, 0xe8, 0xf0, 215)
    } else {
        Color32::from_rgba_unmultiplied(0x14, 0x1b, 0x26, 215)
    };
    let disc_border = if light_canvas {
        Color32::from_rgba_unmultiplied(0x94, 0xa3, 0xb8, 170)
    } else {
        Color32::from_rgba_unmultiplied(0x47, 0x55, 0x69, 150)
    };
    painter.circle_filled(center, radius, disc_bg);
    painter.circle_stroke(center, radius, Stroke::new(1.0_f32, disc_border));

    let (_, right, up, forward) = cam.basis();
    let arm = radius * 0.66;

    struct AxisNode {
        label: &'static str,
        dir: Vec3,
        pos: Pos2,
        depth: f64,
        color: Color32,
        positive: bool,
        target_yaw: f64,
        target_pitch: f64,
    }

    let pi = std::f64::consts::PI;
    let half_pi = std::f64::consts::FRAC_PI_2;
    let specs: [(&str, Vec3, Color32, bool, f64, f64); 6] = [
        ("X", Vec3::new(1.0, 0.0, 0.0), Color32::from_rgb(0xef, 0x44, 0x44), true, 0.0, 0.0),
        ("-X", Vec3::new(-1.0, 0.0, 0.0), Color32::from_rgb(0x99, 0x1b, 0x1b), false, pi, 0.0),
        ("Y", Vec3::new(0.0, 1.0, 0.0), Color32::from_rgb(0x22, 0xc5, 0x5e), true, half_pi, 0.0),
        ("-Y", Vec3::new(0.0, -1.0, 0.0), Color32::from_rgb(0x16, 0x65, 0x34), false, -half_pi, 0.0),
        ("Z", Vec3::new(0.0, 0.0, 1.0), Color32::from_rgb(0x38, 0xbd, 0xf8), true, -half_pi, 1.49),
        ("-Z", Vec3::new(0.0, 0.0, -1.0), Color32::from_rgb(0x03, 0x69, 0xa1), false, -half_pi, -1.44),
    ];

    let mut nodes: Vec<AxisNode> = specs
        .into_iter()
        .map(|(label, dir, color, positive, target_yaw, target_pitch)| {
            let sx = dir.dot(right) as f32;
            let sy = dir.dot(up) as f32;
            let depth = dir.dot(forward); // smaller = closer to camera
            let pos = Pos2::new(center.x + sx * arm, center.y - sy * arm);
            AxisNode {
                label,
                dir,
                pos,
                depth,
                color,
                positive,
                target_yaw,
                target_pitch,
            }
        })
        .collect();

    // Sort far-to-near (largest forward dot first)
    nodes.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));

    // Find hovered axis node (front-most first)
    let mut hovered_idx: Option<usize> = None;
    if let Some(hp) = hover_pos {
        for (idx, n) in nodes.iter().enumerate().rev() {
            let r = if n.positive { 9.0_f32 } else { 6.5_f32 };
            if hp.distance(n.pos) <= r + 2.0 {
                hovered_idx = Some(idx);
                break;
            }
        }
    }

    for (idx, n) in nodes.iter().enumerate() {
        let is_hov = hovered_idx == Some(idx);
        if n.positive {
            painter.line_segment([center, n.pos], Stroke::new(2.0_f32, n.color));
        }
        let r = if n.positive {
            if is_hov { 7.6_f32 } else { 6.4_f32 }
        } else if is_hov {
            5.6_f32
        } else {
            4.2_f32
        };
        painter.circle_filled(n.pos, r, n.color);
        if is_hov {
            painter.circle_stroke(n.pos, r + 1.0, Stroke::new(1.3_f32, Color32::WHITE));
        }
        if n.positive || is_hov {
            painter.text(
                n.pos,
                Align2::CENTER_CENTER,
                n.label,
                FontId::proportional(if n.positive { 12.0 } else { 9.5 }),
                Color32::WHITE,
            );
        }
        let _ = n.dir;
    }

    // Center hub dot
    painter.circle_filled(center, 2.4, Color32::from_rgb(0x38, 0xbd, 0xf8));

    if primary_clicked {
        if let Some(idx) = hovered_idx {
            let n = &nodes[idx];
            cam.yaw = n.target_yaw;
            cam.pitch = n.target_pitch;
            ui.ctx().request_repaint();
        }
    }

    // Perspective / Orthographic toggle button
    let proj_hov = hover_pos.map_or(false, |p| proj_rect.contains(p));
    let proj_bg = if cam.orthographic {
        Color32::from_rgb(0x02, 0x84, 0xc7)
    } else if proj_hov {
        Color32::from_rgb(0x33, 0x41, 0x55)
    } else {
        disc_bg
    };
    painter.rect_filled(proj_rect, 4.0, proj_bg);
    painter.rect_stroke(
        proj_rect,
        4.0,
        Stroke::new(
            1.0_f32,
            if cam.orthographic || proj_hov {
                Color32::from_rgb(0x38, 0xbd, 0xf8)
            } else {
                disc_border
            },
        ),
        egui::StrokeKind::Inside,
    );
    painter.text(
        proj_rect.center(),
        Align2::CENTER_CENTER,
        if cam.orthographic { "Orto" } else { "Persp" },
        FontId::proportional(11.5),
        if cam.orthographic || !light_canvas {
            Color32::WHITE
        } else {
            Color32::from_rgb(0x0f, 0x17, 0x2a)
        },
    );
    if primary_clicked && proj_hov {
        cam.orthographic = !cam.orthographic;
        ui.ctx().request_repaint();
    }

    // Isometric reset button
    let iso_hov = hover_pos.map_or(false, |p| iso_rect.contains(p));
    painter.rect_filled(
        iso_rect,
        4.0,
        if iso_hov {
            Color32::from_rgb(0x33, 0x41, 0x55)
        } else {
            disc_bg
        },
    );
    painter.rect_stroke(
        iso_rect,
        4.0,
        Stroke::new(
            1.0_f32,
            if iso_hov {
                Color32::from_rgb(0x81, 0x8c, 0xf8)
            } else {
                disc_border
            },
        ),
        egui::StrokeKind::Inside,
    );
    painter.text(
        iso_rect.center(),
        Align2::CENTER_CENTER,
        "Iso",
        FontId::proportional(11.5),
        if !light_canvas || iso_hov {
            Color32::WHITE
        } else {
            Color32::from_rgb(0x0f, 0x17, 0x2a)
        },
    );
    if primary_clicked && iso_hov {
        cam.yaw = -0.68;
        cam.pitch = 0.56;
        ui.ctx().request_repaint();
    }

    if pointer_in_gizmo {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    pointer_in_gizmo
}

fn shade_color(base: [u8; 3], normal: Vec3, view_dir: Vec3) -> Color32 {
    // Flip normal if viewed from back side (double-sided lighting safety)
    let n = if normal.dot(view_dir) < 0.0 {
        normal * -1.0
    } else {
        normal
    };
    let key_dir = Vec3::new(0.55, -0.58, 0.60).normalized();
    let fill_dir = Vec3::new(-0.62, 0.48, 0.42).normalized();

    let key = n.dot(key_dir).max(0.0);
    let fill = n.dot(fill_dir).max(0.0);
    let ambient = 0.30;
    let light = (ambient + 0.68 * key + 0.22 * fill).clamp(0.18, 1.15);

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
    light_canvas: bool,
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
    let z0 = 0.0;

    let grid_stroke = if light_canvas {
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(100, 116, 139, 36))
    } else {
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(160, 180, 205, 16))
    };
    let axis_stroke = if light_canvas {
        Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(2, 132, 199, 72))
    } else {
        Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(56, 189, 248, 42))
    };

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

#[allow(clippy::too_many_arguments)]
pub fn show_3d_viewport(
    ui: &mut Ui,
    cam: &mut Camera3D,
    mesh_3d: &FoldedMesh3D,
    fold_progress: &mut f64,
    fold_animating: &mut bool,
    fold_anim_dir: &mut f64,
    fold_step_5deg: &mut bool,
    max_anim_progress: f64,
    fold_steps: &[FoldStepUi],
    active_step_idx: Option<usize>,
    light_canvas: bool,
    wireframe: bool,
    exterior_texture: Option<(egui::TextureId, bool)>,
    corrugated_edge_tex: Option<egui::TextureId>,
    pick_banner: Option<&str>,
    support_label: Option<&str>,
) -> Viewport3DResult {
    let mut result = Viewport3DResult::default();
    let picking_any = pick_banner.is_some();
    let total_avail = ui.available_size();
    let has_steps = !fold_steps.is_empty();
    let has_pills_row = fold_steps.len() > 1;
    let pills_height = if has_pills_row { 28.0_f32 } else { 0.0_f32 };
    let step_bar_height = if has_steps { 38.0_f32 } else { 0.0_f32 };
    let master_bar_height = 40.0_f32;
    let total_bars_h = pills_height + step_bar_height + master_bar_height;
    let canvas_height = (total_avail.y - total_bars_h).max(80.0);

    ui.spacing_mut().item_spacing = egui::vec2(0.0, 0.0);

    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(total_avail.x, canvas_height), egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    let hover_pos_now = ui.ctx().input(|i| i.pointer.hover_pos());
    result.hovered_canvas = response.hovered()
        || hover_pos_now.map_or(false, |p| rect.contains(p));

    // Check if pointer is over the top-right 3D axis gizmo so clicks on gizmo don't orbit/pick
    let gizmo_guard_rect = Rect::from_min_max(
        Pos2::new(rect.max.x - 102.0, rect.min.y + 4.0),
        Pos2::new(rect.max.x - 4.0, rect.min.y + 118.0),
    );
    let over_gizmo = hover_pos_now.map_or(false, |p| gizmo_guard_rect.contains(p));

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
    if !over_gizmo && response.dragged_by(egui::PointerButton::Primary) {
        let d = response.drag_delta();
        cam.yaw -= (d.x as f64) * 0.008;
        cam.pitch = (cam.pitch + (d.y as f64) * 0.007).clamp(-1.45, 1.50);
        ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
    } else if !over_gizmo && response.hovered() {
        ui.ctx().set_cursor_icon(if picking_any {
            CursorIcon::PointingHand
        } else {
            CursorIcon::Grab
        });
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

    // 1. Perspective Floor Grid at Z = 0.0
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
        light_canvas,
    );

    // Subtle floor footprint highlight for the face resting on Z = 0.0
    if mesh_3d.support_footprint.len() >= 3 {
        let fp_stroke = Stroke::new(
            1.6_f32,
            if light_canvas {
                Color32::from_rgba_unmultiplied(79, 70, 229, 130)
            } else {
                Color32::from_rgba_unmultiplied(129, 140, 248, 125)
            },
        );
        let n = mesh_3d.support_footprint.len();
        for i in 0..n {
            let a = mesh_3d.support_footprint[i];
            let b = mesh_3d.support_footprint[(i + 1) % n];
            if let (Some((pa, _)), Some((pb, _))) = (
                cam.project(a, rect, eye, right, up, forward),
                cam.project(b, rect, eye, right, up, forward),
            ) {
                painter.line_segment([pa, pb], fp_stroke);
            }
        }
    }

    if mesh_3d.tris.is_empty() {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Dibuja o importa un troquel con caras cerradas\ny líneas rojas (hendido) para verlo plegarse en 3D.",
            FontId::proportional(14.0),
            Color32::from_rgb(0x94, 0xa3, 0xb8),
        );
    } else {
        // 2. Project & Depth-sort triangles back-to-front (Painter's algorithm on GPU Mesh)
        struct ProjectedTri {
            depth: f64,
            pa: Pos2,
            pb: Pos2,
            pc: Pos2,
            uv_a: Pos2,
            uv_b: Pos2,
            uv_c: Pos2,
            col: Color32,
            tex_tint: Color32,
            is_exterior: bool,
            is_edge: bool,
            face_id: usize,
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
            let avg_depth = (za + zb + zc) / 3.0;
            // Bias front-facing corrugated edge strips slightly toward their nearest vertex
            // so thin cardboard thickness edges are never occluded by their own adjacent top face in Painter's sort.
            let depth = if tri.is_edge {
                let min_z = za.min(zb).min(zc);
                avg_depth * 0.55 + min_z * 0.45
            } else {
                avg_depth
            };
            let col = shade_color(tri.color, tri.normal, view_dir);
            let tex_tint = if tri.is_edge {
                // Keep corrugated flute waves crisp and legible even on shaded sides
                let raw = shade_color([255, 255, 255], tri.normal, view_dir);
                Color32::from_rgb(raw.r().max(135), raw.g().max(130), raw.b().max(122))
            } else {
                shade_color([255, 255, 255], tri.normal, view_dir)
            };
            draw_list.push(ProjectedTri {
                depth,
                pa,
                pb,
                pc,
                uv_a: Pos2::new(tri.uv_a[0], tri.uv_a[1]),
                uv_b: Pos2::new(tri.uv_b[0], tri.uv_b[1]),
                uv_c: Pos2::new(tri.uv_c[0], tri.uv_c[1]),
                col,
                tex_tint,
                is_exterior: tri.is_exterior,
                is_edge: tri.is_edge,
                face_id: tri.face_id,
            });
        }

        // Far-to-near sort
        draw_list.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));

        // 3D face hover/click picking when any 3D pick mode is active
        let mut hovered_face_id: Option<usize> = None;
        if picking_any && !over_gizmo {
            let hover_pos = ui.ctx().input(|i| i.pointer.hover_pos()).filter(|p| rect.contains(*p));
            if let Some(mp) = hover_pos {
                for t in draw_list.iter().rev() {
                    if pt_in_screen_tri(mp, t.pa, t.pb, t.pc) {
                        hovered_face_id = Some(t.face_id);
                        break;
                    }
                }
            }
            if response.clicked_by(egui::PointerButton::Primary) {
                let click_pos = ui
                    .ctx()
                    .input(|i| i.pointer.interact_pos())
                    .or(hover_pos)
                    .filter(|p| rect.contains(*p));
                if let Some(cp) = click_pos {
                    for t in draw_list.iter().rev() {
                        if pt_in_screen_tri(cp, t.pa, t.pb, t.pc) {
                            result.picked_face_id = Some(t.face_id);
                            break;
                        }
                    }
                }
            }
        }

        if wireframe {
            // Wireframe view: no material fill — crisp outer edges + red fold creases
            let wire_outer = Stroke::new(
                1.25_f32,
                if light_canvas {
                    Color32::from_rgb(0x02, 0x84, 0xc7)
                } else {
                    Color32::from_rgb(0x38, 0xbd, 0xf8)
                },
            );
            let [fr, fg, fb] = crate::model::StrokeKind::Fold.default_rgb();
            let wire_fold = Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(fr, fg, fb, 220));
            for &(a, b, is_fold) in &mesh_3d.outline_edges {
                if let (Some((pa, _)), Some((pb, _))) = (
                    cam.project(a, rect, eye, right, up, forward),
                    cam.project(b, rect, eye, right, up, forward),
                ) {
                    painter.line_segment([pa, pb], if is_fold { wire_fold } else { wire_outer });
                }
            }
            // Subtle hover tint on picked face in wireframe mode
            if let Some(hfid) = hovered_face_id {
                let mut hmesh = Mesh::default();
                let hcol = Color32::from_rgba_unmultiplied(99, 102, 241, 70);
                for t in &draw_list {
                    if t.face_id == hfid {
                        let base_idx = hmesh.vertices.len() as u32;
                        hmesh.colored_vertex(t.pa, hcol);
                        hmesh.colored_vertex(t.pb, hcol);
                        hmesh.colored_vertex(t.pc, hcol);
                        hmesh.add_triangle(base_idx, base_idx + 1, base_idx + 2);
                    }
                }
                if !hmesh.indices.is_empty() {
                    painter.add(egui::Shape::mesh(hmesh));
                }
            }
        } else {
            // Pack shaded triangles into GPU Mesh batches (switching TextureId when textured exterior is active)
            let mut cur_tex = egui::TextureId::default();
            let mut gpu_mesh = Mesh::with_texture(cur_tex);
            let flush = |painter: &Painter, mesh: &mut Mesh, next_tex: egui::TextureId| {
                if !mesh.indices.is_empty() {
                    let finished = std::mem::replace(mesh, Mesh::with_texture(next_tex));
                    painter.add(egui::Shape::mesh(finished));
                } else {
                    mesh.texture_id = next_tex;
                }
            };

            for t in &draw_list {
                let apply_hover = |c: Color32| -> Color32 {
                    if hovered_face_id == Some(t.face_id) {
                        Color32::from_rgb(
                            ((c.r() as u16 + 110) / 2).min(255) as u8,
                            ((c.g() as u16 + 120) / 2).min(255) as u8,
                            ((c.b() as u16 + 255) / 2).min(255) as u8,
                        )
                    } else {
                        c
                    }
                };

                // 1. Corrugated flute edge walls use the real corrugated edge texture (flutes ALWAYS along Y!)
                if t.is_edge {
                    if let Some(edge_tex) = corrugated_edge_tex {
                        if edge_tex != cur_tex {
                            flush(&painter, &mut gpu_mesh, edge_tex);
                            cur_tex = edge_tex;
                        }
                        let edge_col = apply_hover(t.tex_tint);
                        let eidx = gpu_mesh.vertices.len() as u32;
                        gpu_mesh.vertices.push(egui::epaint::Vertex { pos: t.pa, uv: t.uv_a, color: edge_col });
                        gpu_mesh.vertices.push(egui::epaint::Vertex { pos: t.pb, uv: t.uv_b, color: edge_col });
                        gpu_mesh.vertices.push(egui::epaint::Vertex { pos: t.pc, uv: t.uv_c, color: edge_col });
                        gpu_mesh.add_triangle(eidx, eidx + 1, eidx + 2);
                        continue;
                    }
                }

                // 2. Render cardboard surface triangle (with crushed crease bevels & AO shading)
                let base_tex = egui::TextureId::default();
                if base_tex != cur_tex {
                    flush(&painter, &mut gpu_mesh, base_tex);
                    cur_tex = base_tex;
                }
                let solid_col = apply_hover(t.col);
                let base_idx = gpu_mesh.vertices.len() as u32;
                gpu_mesh.colored_vertex(t.pa, solid_col);
                gpu_mesh.colored_vertex(t.pb, solid_col);
                gpu_mesh.colored_vertex(t.pc, solid_col);
                gpu_mesh.add_triangle(base_idx, base_idx + 1, base_idx + 2);

                // 3. If exterior & artwork texture active, overlay textured triangle right on top!
                //    In multiply mode, tint by the cardboard's shaded color (`t.col`) for authentic overprint.
                if t.is_exterior {
                    if let Some((tex_id, multiply)) = exterior_texture {
                        if tex_id != cur_tex {
                            flush(&painter, &mut gpu_mesh, tex_id);
                            cur_tex = tex_id;
                        }
                        let tex_col = apply_hover(if multiply { t.col } else { t.tex_tint });
                        let tidx = gpu_mesh.vertices.len() as u32;
                        gpu_mesh.vertices.push(egui::epaint::Vertex { pos: t.pa, uv: t.uv_a, color: tex_col });
                        gpu_mesh.vertices.push(egui::epaint::Vertex { pos: t.pb, uv: t.uv_b, color: tex_col });
                        gpu_mesh.vertices.push(egui::epaint::Vertex { pos: t.pc, uv: t.uv_c, color: tex_col });
                        gpu_mesh.add_triangle(tidx, tidx + 1, tidx + 2);
                    }
                }
            }
            if !gpu_mesh.indices.is_empty() {
                painter.add(egui::Shape::mesh(gpu_mesh));
            }

            // 4. Subtle crease guide highlights (low alpha so the crushed crease groove shines through!)
            let [fr, fg, fb] = crate::model::StrokeKind::Fold.default_rgb();
            let crease_stroke = Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(fr, fg, fb, 90));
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
        }
    }

    // 4. Clean 3D HUD overlay + interactive top-right 3D Axis Gizmo
    let _ = draw_3d_axis_gizmo(ui, &painter, rect, cam, light_canvas);

    let hud_clip = Rect::from_min_max(rect.min, Pos2::new((rect.max.x - 104.0).max(rect.min.x + 80.0), rect.max.y));
    let hud_painter = painter.with_clip_rect(hud_clip);
    let badge_pos = Pos2::new(rect.min.x + 12.0, rect.min.y + 10.0);
    let hud_text = if has_steps {
        let pct = (*fold_progress * 50.0).clamp(0.0, 100.0);
        format!(
            "VISTA 3D{} · Animación {:.0}% · {} doblez(ces) · {} caras",
            if wireframe { " (WIRE)" } else { "" },
            pct,
            fold_steps.len(),
            mesh_3d.folded_count
        )
    } else {
        format!(
            "VISTA 3D{} · {:.0}° ({:.0}%) · {} caras",
            if wireframe { " (WIRE)" } else { "" },
            *fold_progress * 90.0,
            (*fold_progress * 50.0).clamp(0.0, 100.0),
            mesh_3d.folded_count
        )
    };
    hud_painter.text(
        badge_pos,
        Align2::LEFT_TOP,
        hud_text,
        FontId::proportional(12.0),
        if light_canvas {
            Color32::from_rgb(0x02, 0x84, 0xc7)
        } else {
            Color32::from_rgb(0x38, 0xbd, 0xf8)
        },
    );
    if let Some(banner) = pick_banner {
        hud_painter.text(
            Pos2::new(rect.min.x + 12.0, rect.min.y + 28.0),
            Align2::LEFT_TOP,
            banner,
            FontId::proportional(11.5),
            if light_canvas {
                Color32::from_rgb(0x43, 0x38, 0xca)
            } else {
                Color32::from_rgb(0xa5, 0xb4, 0xfc)
            },
        );
    } else if let Some(lbl) = support_label {
        hud_painter.text(
            Pos2::new(rect.min.x + 12.0, rect.min.y + 27.0),
            Align2::LEFT_TOP,
            format!("Apoyo en superficie: {lbl}"),
            FontId::proportional(11.0),
            if light_canvas {
                Color32::from_rgb(0x4f, 0x46, 0xe5)
            } else {
                Color32::from_rgb(0x81, 0x8c, 0xf8)
            },
        );
    }
    painter.text(
        Pos2::new(rect.center().x, rect.max.y - 8.0),
        Align2::CENTER_BOTTOM,
        "Arrastrar izq: Orbitar · Der/Central: Pan · Rueda: Zoom · Doble clic: Centrar",
        FontId::proportional(10.5),
        Color32::from_rgba_unmultiplied(0x94, 0xa3, 0xb8, 200),
    );

    // 5. Bottom dual-slider controls:
    //    (a) Optional step pills row when >= 2 folds exist (click any fold to edit/lock/unlock it)
    //    (b) Per-fold slider bar (0°..=180° + Neg. + Fijar + ×) when >= 1 fold exists
    //    (c) Master unified Animation bar (▶ Play + 0%..=100% timeline) always at bottom
    let bar_bg = if light_canvas {
        Color32::from_rgb(0xe2, 0xe8, 0xf0)
    } else {
        Color32::from_rgb(0x0f, 0x17, 0x2a)
    };
    let step_bar_bg = if light_canvas {
        Color32::from_rgb(0xd8, 0xe2, 0xee)
    } else {
        Color32::from_rgb(0x14, 0x1e, 0x33)
    };
    let bar_border = if light_canvas {
        Color32::from_rgb(0xcb, 0xd5, 0xe1)
    } else {
        Color32::from_rgb(0x1e, 0x29, 0x3b)
    };
    let bar_text = if light_canvas {
        Color32::from_rgb(0x0f, 0x17, 0x2a)
    } else {
        Color32::from_rgb(0xe2, 0xe8, 0xf0)
    };
    let bar_muted = if light_canvas {
        Color32::from_rgb(0x47, 0x55, 0x69)
    } else {
        Color32::from_rgb(0x94, 0xa3, 0xb8)
    };

    let step_btn = |ui: &mut Ui, lbl: &str, tip: &str, enabled: bool| -> bool {
        let b = egui::Button::new(RichText::new(lbl).size(10.5).strong().color(if enabled {
            Color32::WHITE
        } else {
            Color32::from_rgb(0x64, 0x74, 0x8b)
        }))
        .fill(if enabled {
            Color32::from_rgb(0x33, 0x41, 0x55)
        } else {
            Color32::from_rgb(0x1e, 0x29, 0x3b)
        })
        .corner_radius(4.0)
        .min_size(egui::vec2(26.0, 24.0));
        ui.add_enabled(enabled, b).on_hover_text(tip).clicked()
    };

    // 5a. Clickable step pills row (when multiple folds exist)
    if has_pills_row {
        let (pills_rect, _) =
            ui.allocate_exact_size(egui::vec2(total_avail.x, pills_height), egui::Sense::hover());
        ui.painter().rect_filled(pills_rect, 0.0, step_bar_bg);
        ui.painter().line_segment(
            [pills_rect.left_top(), pills_rect.right_top()],
            Stroke::new(1.0_f32, bar_border),
        );
        let inner = pills_rect.shrink2(egui::vec2(8.0, 3.0));
        let mut p_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(inner)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        p_ui.spacing_mut().item_spacing = egui::vec2(5.0, 0.0);
        egui::ScrollArea::horizontal()
            .id_salt("fold_steps_pills_scroll")
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
            .show(&mut p_ui, |ui| {
                let sel = active_step_idx.unwrap_or(fold_steps.len() - 1);
                for (i, st) in fold_steps.iter().enumerate() {
                    let is_sel = i == sel;
                    let sign_s = if st.negative { "-" } else { "" };
                    let lock_s = if st.locked { " ☑" } else { "" };
                    let txt = format!("#{} {} {sign_s}{:.0}°{lock_s}", i + 1, st.label, st.angle_deg);
                    let fill = if is_sel {
                        Color32::from_rgb(0x02, 0x84, 0xc7)
                    } else if st.locked {
                        Color32::from_rgb(0x92, 0x40, 0x0e)
                    } else {
                        Color32::from_rgb(0x33, 0x41, 0x55)
                    };
                    let btn = egui::Button::new(RichText::new(txt).size(10.5).strong().color(Color32::WHITE))
                        .fill(fill)
                        .corner_radius(4.0)
                        .min_size(egui::vec2(40.0, 20.0));
                    if ui
                        .add(btn)
                        .on_hover_text("Clic para editar o fijar/desbloquear este doblez")
                        .clicked()
                    {
                        result.select_step = Some(i);
                    }
                }
            });
    }

    // 5b. Per-Fold Slider Bar (each fold has its OWN angle 0°..180°, its OWN slider, Neg. toggle, and Fijar check!)
    if has_steps {
        let sel_idx = active_step_idx
            .filter(|&i| i < fold_steps.len())
            .unwrap_or(fold_steps.len() - 1);
        let st = &fold_steps[sel_idx];
        let unlocked = !st.locked;

        let (sbar_rect, _) =
            ui.allocate_exact_size(egui::vec2(total_avail.x, step_bar_height), egui::Sense::hover());
        ui.painter().rect_filled(sbar_rect, 0.0, step_bar_bg);
        ui.painter().line_segment(
            [sbar_rect.left_top(), sbar_rect.right_top()],
            Stroke::new(1.0_f32, bar_border),
        );

        let inner = sbar_rect.shrink2(egui::vec2(10.0, 5.0));
        let mut s_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(inner)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        s_ui.spacing_mut().item_spacing = egui::vec2(6.0, 0.0);

        let step_tag = format!("#{} {}", sel_idx + 1, st.label);
        s_ui.label(
            RichText::new(step_tag)
                .size(11.5)
                .strong()
                .color(if light_canvas {
                    Color32::from_rgb(0x03, 0x69, 0xa1)
                } else {
                    Color32::from_rgb(0x38, 0xbd, 0xf8)
                }),
        );

        let mut ang_val = st.angle_deg.clamp(0.0, 180.0);
        if step_btn(&mut s_ui, "-5°", "Restar 5° a este doblez", unlocked) {
            let next = ((ang_val / 5.0).round() * 5.0 - 5.0).clamp(0.0, 180.0);
            result.set_active_step_angle = Some(next);
        }

        let right_w = 246.0_f32;
        let sl_w = (s_ui.available_width() - right_w).max(48.0);
        s_ui.spacing_mut().slider_width = sl_w;
        let mut sl = egui::Slider::new(&mut ang_val, 0.0..=180.0)
            .show_value(false)
            .trailing_fill(true);
        if *fold_step_5deg {
            sl = sl.step_by(5.0);
        }
        let sl_resp = s_ui
            .add_enabled(unlocked, sl)
            .on_hover_text(if unlocked {
                "Ángulo individual de este doblez (0° – 180°)"
            } else {
                "Doblez fijado: pulsa «Fijado» para desbloquearlo y cambiar su ángulo"
            });
        if unlocked && (sl_resp.changed() || sl_resp.dragged()) {
            let next = if *fold_step_5deg {
                (ang_val / 5.0).round() * 5.0
            } else {
                ang_val
            };
            result.set_active_step_angle = Some(next.clamp(0.0, 180.0));
        }

        if step_btn(&mut s_ui, "+5°", "Sumar 5° a este doblez", unlocked) {
            let next = ((st.angle_deg / 5.0).round() * 5.0 + 5.0).clamp(0.0, 180.0);
            result.set_active_step_angle = Some(next);
        }

        // Editable degree input for THIS fold (type, drag, or mouse wheel on hover)
        let mut num_deg = st.angle_deg.clamp(0.0, 180.0);
        s_ui.visuals_mut().override_text_color = Some(bar_text);
        let dv_resp = s_ui
            .add_enabled(
                unlocked,
                egui::DragValue::new(&mut num_deg)
                    .range(0.0..=180.0)
                    .speed(if *fold_step_5deg { 5.0 } else { 1.0 })
                    .max_decimals(0)
                    .prefix(if st.negative { "-" } else { "" })
                    .suffix("°"),
            )
            .on_hover_text("Ángulo de este doblez (escribe, arrastra o usa la rueda del ratón)");
        if unlocked && dv_resp.hovered() {
            let sy = s_ui.input(|i| {
                if i.smooth_scroll_delta.y.abs() > 0.1 {
                    i.smooth_scroll_delta.y
                } else {
                    i.raw_scroll_delta.y
                }
            });
            if sy.abs() > 0.5 {
                let inc = if *fold_step_5deg { 5.0 } else { 1.0 };
                let next = (st.angle_deg + if sy > 0.0 { inc } else { -inc }).clamp(0.0, 180.0);
                result.set_active_step_angle = Some(next);
                s_ui.ctx().request_repaint();
            }
        }
        if unlocked && dv_resp.changed() {
            result.set_active_step_angle = Some(num_deg.clamp(0.0, 180.0));
        }

        // Invert direction (± / Neg.) toggle for THIS fold
        let neg_btn = egui::Button::new(
            RichText::new(if st.negative { "−Neg" } else { "+Pos" })
                .size(10.0)
                .strong()
                .color(Color32::WHITE),
        )
        .fill(if st.negative {
            Color32::from_rgb(0xea, 0x58, 0x0c)
        } else {
            Color32::from_rgb(0x33, 0x41, 0x55)
        })
        .corner_radius(4.0)
        .min_size(egui::vec2(40.0, 24.0));
        if s_ui
            .add(neg_btn)
            .on_hover_text("Invertir sentido de este doblez (positivo / negativo)")
            .clicked()
        {
            result.toggle_active_step_negative = true;
        }

        // Lock / Fijar check for THIS fold!
        let lock_lbl = if st.locked {
            format!("☑ Fijado {:.0}°", st.angle_deg)
        } else {
            "☐ Fijar".to_string()
        };
        let lock_btn = egui::Button::new(RichText::new(lock_lbl).size(10.5).strong().color(Color32::WHITE))
            .fill(if st.locked {
                Color32::from_rgb(0xd9, 0x77, 0x06)
            } else {
                Color32::from_rgb(0x16, 0xa3, 0x4a)
            })
            .stroke(Stroke::new(
                1.0_f32,
                if st.locked {
                    Color32::from_rgb(0xfb, 0xbf, 0x24)
                } else {
                    Color32::from_rgb(0x4a, 0xde, 0x80)
                },
            ))
            .corner_radius(4.0)
            .min_size(egui::vec2(88.0, 24.0));
        if s_ui
            .add(lock_btn)
            .on_hover_text(if st.locked {
                "Doblez fijado: clic para desbloquear y ajustar su ángulo"
            } else {
                "Fijar este ángulo como tope definitivo de este doblez (al elegir otra área empezará en 0°)"
            })
            .clicked()
        {
            result.toggle_active_step_lock = true;
        }

        // Remove this step button
        let del_btn = egui::Button::new(RichText::new("×").size(12.0).strong().color(Color32::WHITE))
            .fill(Color32::from_rgb(0x99, 0x1b, 0x1b))
            .corner_radius(4.0)
            .min_size(egui::vec2(24.0, 24.0));
        if s_ui
            .add(del_btn)
            .on_hover_text("Quitar este doblez de la animación")
            .clicked()
        {
            result.delete_active_step = true;
        }
    }

    // 5c. Master Unified Animation Bar (always at bottom)
    let (bar_rect, _) =
        ui.allocate_exact_size(egui::vec2(total_avail.x, master_bar_height), egui::Sense::hover());
    ui.painter().rect_filled(bar_rect, 0.0, bar_bg);
    ui.painter().line_segment(
        [bar_rect.left_top(), bar_rect.right_top()],
        Stroke::new(1.0_f32, bar_border),
    );

    let inner_rect = bar_rect.shrink2(egui::vec2(10.0, 6.0));
    let mut bar_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(inner_rect)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    bar_ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);

    let play_active = *fold_animating;
    let play_btn = egui::Button::new(
        RichText::new(if play_active { "⏸" } else { "▶" })
            .size(12.5)
            .strong()
            .color(Color32::WHITE),
    )
    .fill(if play_active {
        Color32::from_rgb(0x02, 0x84, 0xc7)
    } else {
        Color32::from_rgb(0x33, 0x41, 0x55)
    })
    .corner_radius(5.0)
    .min_size(egui::vec2(28.0, 26.0));
    if bar_ui
        .add(play_btn)
        .on_hover_text(if play_active {
            "Pausar animación completa"
        } else {
            "Reproducir toda la animación secuencial (0% – 100%)"
        })
        .clicked()
    {
        *fold_animating = !*fold_animating;
        result.master_timeline_interacted = true;
        if *fold_animating && *fold_progress >= (max_anim_progress - 0.005).max(0.05) {
            *fold_progress = 0.0;
            *fold_anim_dir = 1.0;
        }
    }

    bar_ui.label(
        RichText::new(if has_steps { "Animación" } else { "Montaje" })
            .size(11.5)
            .strong()
            .color(bar_muted),
    );

    if has_steps {
        // Unified 0%..=100% master timeline playing ALL fold steps in sequence!
        if step_btn(&mut bar_ui, "-5%", "Retroceder 5% en la animación", true) {
            *fold_animating = false;
            let pct = ((*fold_progress * 50.0 / 5.0).round() * 5.0 - 5.0).clamp(0.0, 100.0);
            *fold_progress = pct / 50.0;
            result.master_timeline_interacted = true;
        }
        let right_controls_w = 152.0_f32;
        let slider_w = (bar_ui.available_width() - right_controls_w).max(48.0);
        bar_ui.spacing_mut().slider_width = slider_w;
        let mut pct_val = (*fold_progress * 50.0).clamp(0.0, 100.0);
        let sl_resp = bar_ui
            .add(
                egui::Slider::new(&mut pct_val, 0.0..=100.0)
                    .show_value(false)
                    .trailing_fill(true),
            )
            .on_hover_text("Línea de tiempo de la animación completa (0% abierto → 100% montado)");
        if sl_resp.changed() || sl_resp.dragged() {
            *fold_animating = false;
            *fold_progress = (pct_val / 50.0).clamp(0.0, 2.0);
            result.master_timeline_interacted = true;
        }
        if step_btn(&mut bar_ui, "+5%", "Avanzar 5% en la animación", true) {
            *fold_animating = false;
            let pct = ((*fold_progress * 50.0 / 5.0).round() * 5.0 + 5.0).clamp(0.0, 100.0);
            *fold_progress = pct / 50.0;
            result.master_timeline_interacted = true;
        }
    } else {
        // Direct 0°..=180° slider (for Animación automática)
        if step_btn(&mut bar_ui, "-5°", "Retroceder 5°", true) {
            *fold_animating = false;
            let deg = ((*fold_progress * 90.0 / 5.0).round() * 5.0 - 5.0).clamp(0.0, 180.0);
            *fold_progress = deg / 90.0;
            result.master_timeline_interacted = true;
        }
        let right_controls_w = 152.0_f32;
        let slider_w = (bar_ui.available_width() - right_controls_w).max(48.0);
        bar_ui.spacing_mut().slider_width = slider_w;
        let mut deg_val = (*fold_progress * 90.0).clamp(0.0, 180.0);
        let mut slider = egui::Slider::new(&mut deg_val, 0.0..=180.0)
            .show_value(false)
            .trailing_fill(true);
        if *fold_step_5deg {
            slider = slider.step_by(5.0);
        }
        let slider_resp = bar_ui.add(slider);
        if slider_resp.changed() || slider_resp.dragged() {
            *fold_animating = false;
            if *fold_step_5deg {
                deg_val = (deg_val / 5.0).round() * 5.0;
            }
            *fold_progress = (deg_val / 90.0).clamp(0.0, 2.0);
            result.master_timeline_interacted = true;
        }
        if step_btn(&mut bar_ui, "+5°", "Avanzar 5°", true) {
            *fold_animating = false;
            let deg = ((*fold_progress * 90.0 / 5.0).round() * 5.0 + 5.0).clamp(0.0, 180.0);
            *fold_progress = deg / 90.0;
            result.master_timeline_interacted = true;
        }
    }

    // 5° snap toggle
    let snap_btn = egui::Button::new(
        RichText::new("5°")
            .size(10.5)
            .strong()
            .color(Color32::WHITE),
    )
    .fill(if *fold_step_5deg {
        Color32::from_rgb(0x02, 0x84, 0xc7)
    } else {
        Color32::from_rgb(0x33, 0x41, 0x55)
    })
    .corner_radius(4.0)
    .min_size(egui::vec2(26.0, 24.0));
    if bar_ui
        .add(snap_btn)
        .on_hover_text("Activar/desactivar ajuste de 5° en 5° en el slider")
        .clicked()
    {
        *fold_step_5deg = !*fold_step_5deg;
    }

    // Master numeric readout (0%..=100% when steps exist, else 0°..=180°)
    bar_ui.visuals_mut().override_text_color = Some(bar_text);
    if has_steps {
        let mut pct_num = (*fold_progress * 50.0).clamp(0.0, 100.0);
        let dv_resp = bar_ui
            .add_sized(
                egui::vec2(56.0, 24.0),
                egui::DragValue::new(&mut pct_num)
                    .range(0.0..=100.0)
                    .speed(1.0)
                    .max_decimals(0)
                    .suffix("%"),
            )
            .on_hover_text("Progreso de la animación completa (0% – 100%, rueda o escribir)");
        if dv_resp.hovered() {
            let sy = bar_ui.input(|i| {
                if i.smooth_scroll_delta.y.abs() > 0.1 {
                    i.smooth_scroll_delta.y
                } else {
                    i.raw_scroll_delta.y
                }
            });
            if sy.abs() > 0.5 {
                let next = (pct_num + if sy > 0.0 { 5.0 } else { -5.0 }).clamp(0.0, 100.0);
                *fold_animating = false;
                *fold_progress = next / 50.0;
                result.master_timeline_interacted = true;
                bar_ui.ctx().request_repaint();
            }
        }
        if dv_resp.changed() {
            *fold_animating = false;
            *fold_progress = (pct_num.clamp(0.0, 100.0) / 50.0).clamp(0.0, 2.0);
            result.master_timeline_interacted = true;
        }
    } else {
        let mut manual_deg = (*fold_progress * 90.0).clamp(0.0, 180.0);
        let dv_resp = bar_ui
            .add_sized(
                egui::vec2(56.0, 24.0),
                egui::DragValue::new(&mut manual_deg)
                    .range(0.0..=180.0)
                    .speed(if *fold_step_5deg { 5.0 } else { 1.0 })
                    .max_decimals(0)
                    .suffix("°"),
            )
            .on_hover_text("Haz clic para escribir los grados (0° – 180°) o usa la rueda del ratón");
        if dv_resp.hovered() {
            let sy = bar_ui.input(|i| {
                if i.smooth_scroll_delta.y.abs() > 0.1 {
                    i.smooth_scroll_delta.y
                } else {
                    i.raw_scroll_delta.y
                }
            });
            if sy.abs() > 0.5 {
                let step = if *fold_step_5deg { 5.0 } else { 1.0 };
                let next = (manual_deg + if sy > 0.0 { step } else { -step }).clamp(0.0, 180.0);
                *fold_animating = false;
                *fold_progress = (next / 90.0).clamp(0.0, 2.0);
                result.master_timeline_interacted = true;
                bar_ui.ctx().request_repaint();
            }
        }
        if dv_resp.changed() {
            *fold_animating = false;
            *fold_progress = (manual_deg.clamp(0.0, 180.0) / 90.0).clamp(0.0, 2.0);
            result.master_timeline_interacted = true;
        }
    }

    result
}
