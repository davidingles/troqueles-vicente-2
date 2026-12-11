use egui::{Align2, Color32, CursorIcon, FontId, Mesh, Painter, Pos2, Rect, RichText, Stroke, Ui};

use crate::fold_3d::{FoldedMesh3D, Vec3};

#[derive(Debug, Clone, Copy, Default)]
pub struct Viewport3DResult {
    pub picked_face_id: Option<usize>,
    pub hovered_canvas: bool,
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

pub fn show_3d_viewport(
    ui: &mut Ui,
    cam: &mut Camera3D,
    mesh_3d: &FoldedMesh3D,
    fold_progress: &mut f64,
    fold_animating: &mut bool,
    fold_anim_dir: &mut f64,
    light_canvas: bool,
    wireframe: bool,
    exterior_texture: Option<egui::TextureId>,
    pick_banner: Option<&str>,
    support_label: Option<&str>,
) -> Viewport3DResult {
    let mut result = Viewport3DResult::default();
    let picking_any = pick_banner.is_some();
    let total_avail = ui.available_size();
    let bar_height = 40.0_f32;
    let canvas_height = (total_avail.y - bar_height).max(80.0);

    ui.spacing_mut().item_spacing = egui::vec2(0.0, 0.0);

    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(total_avail.x, canvas_height), egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    result.hovered_canvas = response.hovered()
        || ui
            .ctx()
            .input(|i| i.pointer.hover_pos())
            .map_or(false, |p| rect.contains(p));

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
            let depth = (za + zb + zc) / 3.0;
            let col = shade_color(tri.color, tri.normal, view_dir);
            let tex_tint = shade_color([255, 255, 255], tri.normal, view_dir);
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
                face_id: tri.face_id,
            });
        }

        // Far-to-near sort
        draw_list.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));

        // 3D face hover/click picking when any 3D pick mode is active
        let mut hovered_face_id: Option<usize> = None;
        if picking_any {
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
                let use_tex = if t.is_exterior { exterior_texture } else { None };
                let target_tex = use_tex.unwrap_or_default();
                if target_tex != cur_tex {
                    flush(&painter, &mut gpu_mesh, target_tex);
                    cur_tex = target_tex;
                }

                let base_col = if use_tex.is_some() { t.tex_tint } else { t.col };
                let col = if hovered_face_id == Some(t.face_id) {
                    Color32::from_rgb(
                        ((base_col.r() as u16 + 110) / 2).min(255) as u8,
                        ((base_col.g() as u16 + 120) / 2).min(255) as u8,
                        ((base_col.b() as u16 + 255) / 2).min(255) as u8,
                    )
                } else {
                    base_col
                };

                let base_idx = gpu_mesh.vertices.len() as u32;
                if use_tex.is_some() {
                    gpu_mesh.vertices.push(egui::epaint::Vertex { pos: t.pa, uv: t.uv_a, color: col });
                    gpu_mesh.vertices.push(egui::epaint::Vertex { pos: t.pb, uv: t.uv_b, color: col });
                    gpu_mesh.vertices.push(egui::epaint::Vertex { pos: t.pc, uv: t.uv_c, color: col });
                } else {
                    gpu_mesh.colored_vertex(t.pa, col);
                    gpu_mesh.colored_vertex(t.pb, col);
                    gpu_mesh.colored_vertex(t.pc, col);
                }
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
        }
    }

    // 4. Clean 3D HUD overlay
    let badge_pos = Pos2::new(rect.min.x + 12.0, rect.min.y + 10.0);
    painter.text(
        badge_pos,
        Align2::LEFT_TOP,
        format!(
            "VISTA 3D{} · Plegado {:.0}% ({:.0}°) · {} caras",
            if wireframe { " (WIRE)" } else { "" },
            *fold_progress * 100.0,
            *fold_progress * 90.0,
            mesh_3d.folded_count
        ),
        FontId::proportional(12.0),
        if light_canvas {
            Color32::from_rgb(0x02, 0x84, 0xc7)
        } else {
            Color32::from_rgb(0x38, 0xbd, 0xf8)
        },
    );
    if let Some(banner) = pick_banner {
        painter.text(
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
        painter.text(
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

    // 5. Bottom assembly animation slider bar inside the 3D area
    let bar_bg = if light_canvas {
        Color32::from_rgb(0xe2, 0xe8, 0xf0)
    } else {
        Color32::from_rgb(0x0f, 0x17, 0x2a)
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

    let (bar_rect, _) = ui.allocate_exact_size(egui::vec2(total_avail.x, bar_height), egui::Sense::hover());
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
            "Pausar animación de montaje"
        } else {
            "Reproducir animación de montaje"
        })
        .clicked()
    {
        *fold_animating = !*fold_animating;
        if *fold_animating && *fold_progress >= 0.995 {
            *fold_progress = 0.0;
            *fold_anim_dir = 1.0;
        }
    }

    bar_ui.label(RichText::new("Montaje").size(11.5).strong().color(bar_muted));

    let pct_width = 76.0_f32;
    let slider_w = (bar_ui.available_width() - pct_width - 8.0).max(60.0);
    bar_ui.spacing_mut().slider_width = slider_w;
    let slider_resp = bar_ui.add(
        egui::Slider::new(fold_progress, 0.0..=1.0)
            .show_value(false)
            .trailing_fill(true),
    );
    if slider_resp.changed() || slider_resp.dragged() {
        *fold_animating = false;
    }

    bar_ui.allocate_ui_with_layout(
        egui::vec2(pct_width, 24.0),
        egui::Layout::right_to_left(egui::Align::Center),
        |ui| {
            ui.label(
                RichText::new(format!(
                    "{:.0}% ({:.0}°)",
                    *fold_progress * 100.0,
                    *fold_progress * 90.0
                ))
                .size(11.5)
                .strong()
                .color(bar_text),
            );
        },
    );

    result
}
