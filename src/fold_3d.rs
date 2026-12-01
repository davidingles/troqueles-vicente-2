use std::collections::VecDeque;

use crate::model::Vec2;
use crate::planar::PlanarGraph;

/// 3D vector in millimeters (f64 precision). +X right, +Y back/up in 2D plan, +Z up off table.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline]
    pub fn len(self) -> f64 {
        self.dot(self).sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let l = self.len();
        if l > 1e-9 {
            Self::new(self.x / l, self.y / l, self.z / l)
        } else {
            Self::new(0.0, 0.0, 1.0)
        }
    }
}

impl std::ops::Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl std::ops::Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl std::ops::Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

/// Rigid 3D transform: p' = R * p + t
#[derive(Debug, Clone, Copy)]
pub struct Transform3D {
    /// 3x3 rotation matrix stored row-major
    pub r: [[f64; 3]; 3],
    pub t: Vec3,
}

impl Transform3D {
    pub const IDENTITY: Self = Self {
        r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: Vec3::ZERO,
    };

    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.r[0][0] * p.x + self.r[0][1] * p.y + self.r[0][2] * p.z + self.t.x,
            self.r[1][0] * p.x + self.r[1][1] * p.y + self.r[1][2] * p.z + self.t.y,
            self.r[2][0] * p.x + self.r[2][1] * p.y + self.r[2][2] * p.z + self.t.z,
        )
    }

    #[inline]
    pub fn transform_dir(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.r[0][0] * v.x + self.r[0][1] * v.y + self.r[0][2] * v.z,
            self.r[1][0] * v.x + self.r[1][1] * v.y + self.r[1][2] * v.z,
            self.r[2][0] * v.x + self.r[2][1] * v.y + self.r[2][2] * v.z,
        )
    }

    /// Compose: self * other
    pub fn compose(&self, other: &Self) -> Self {
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = self.r[i][0] * other.r[0][j]
                    + self.r[i][1] * other.r[1][j]
                    + self.r[i][2] * other.r[2][j];
            }
        }
        let t = self.transform_point(other.t);
        Self { r, t }
    }

    /// Rodrigues rotation around line passing through `origin` with unit axis `axis` by `angle_rad`.
    pub fn rotation_around_axis(origin: Vec3, axis: Vec3, angle_rad: f64) -> Self {
        let u = axis.normalized();
        let (s, c) = angle_rad.sin_cos();
        let omc = 1.0 - c;
        let r = [
            [
                c + u.x * u.x * omc,
                u.x * u.y * omc - u.z * s,
                u.x * u.z * omc + u.y * s,
            ],
            [
                u.y * u.x * omc + u.z * s,
                c + u.y * u.y * omc,
                u.y * u.z * omc - u.x * s,
            ],
            [
                u.z * u.x * omc - u.y * s,
                u.z * u.y * omc + u.x * s,
                c + u.z * u.z * omc,
            ],
        ];
        // t = origin - R * origin
        let ro = Vec3::new(
            r[0][0] * origin.x + r[0][1] * origin.y + r[0][2] * origin.z,
            r[1][0] * origin.x + r[1][1] * origin.y + r[1][2] * origin.z,
            r[2][0] * origin.x + r[2][1] * origin.y + r[2][2] * origin.z,
        );
        Self { r, t: origin - ro }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoardMaterial {
    Kraft,
    White,
    DarkGray,
}

impl BoardMaterial {
    pub fn label(self) -> &'static str {
        match self {
            BoardMaterial::Kraft => "Kraft",
            BoardMaterial::White => "Blanco",
            BoardMaterial::DarkGray => "Gris",
        }
    }

    pub fn colors(self) -> ([u8; 3], [u8; 3], [u8; 3]) {
        // (outer_top, inner_bottom, corrugated_edge)
        match self {
            BoardMaterial::Kraft => ([202, 162, 114], [176, 136, 92], [140, 102, 64]),
            BoardMaterial::White => ([238, 241, 246], [208, 214, 222], [170, 146, 114]),
            BoardMaterial::DarkGray => ([72, 82, 96], [56, 65, 78], [128, 104, 78]),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Tri3D {
    pub a: Vec3,
    pub b: Vec3,
    pub c: Vec3,
    pub normal: Vec3,
    pub color: [u8; 3],
    pub is_base: bool,
}

#[derive(Debug, Clone, Default)]
pub struct FoldedMesh3D {
    pub tris: Vec<Tri3D>,
    pub outline_edges: Vec<(Vec3, Vec3, bool)>, // (a, b, is_fold_hinge)
    pub center: Vec3,
    pub radius: f64,
    pub face_count: usize,
    pub folded_count: usize,
}

fn tri_cross_2d(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn pt_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let c1 = tri_cross_2d(a, b, p);
    let c2 = tri_cross_2d(b, c, p);
    let c3 = tri_cross_2d(c, a, p);
    let has_neg = c1 < 0.0 || c2 < 0.0 || c3 < 0.0;
    let has_pos = c1 > 0.0 || c2 > 0.0 || c3 > 0.0;
    !(has_neg && has_pos)
}

/// Ear-clipping triangulation of a CCW 2D polygon returning vertex index triples.
fn triangulate_ccw(poly: &[Vec2]) -> Vec<[usize; 3]> {
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }
    let mut idx: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n - 2);
    let mut guard = n * n + 4;
    let mut i = 0usize;
    while idx.len() > 3 && guard > 0 {
        guard -= 1;
        let len = idx.len();
        let prev = idx[(i + len - 1) % len];
        let curr = idx[i % len];
        let next = idx[(i + 1) % len];
        let a = poly[prev];
        let b = poly[curr];
        let c = poly[next];
        if tri_cross_2d(a, b, c) > 1e-6 {
            let mut inside = false;
            for &k in &idx {
                if k == prev || k == curr || k == next {
                    continue;
                }
                if pt_in_tri_2d(poly[k], a, b, c) {
                    inside = true;
                    break;
                }
            }
            if !inside {
                out.push([prev, curr, next]);
                idx.remove(i % len);
                continue;
            }
        }
        i = (i + 1) % idx.len();
    }
    if idx.len() == 3 {
        out.push([idx[0], idx[1], idx[2]]);
    }
    out
}

/// Builds a 3D folded solid mesh from the planar graph using BFS kinematics from `base_face_id`.
/// `fold_progress`: 0.0 (flat) ..= 1.0 (90 deg) ..= 2.0 (180 deg).
pub fn build_folded_mesh(
    planar: &PlanarGraph,
    fold_progress: f64,
    thickness_mm: f64,
    material: BoardMaterial,
) -> FoldedMesh3D {
    let mut mesh = FoldedMesh3D::default();
    if planar.faces.is_empty() {
        return mesh;
    }

    let n_faces = planar.faces.len();
    let root = planar.base_face_id.unwrap_or(0).min(n_faces - 1);
    let fold_rad = (fold_progress.clamp(0.0, 2.0) * 90.0).to_radians();

    // Build adjacency list from fold hinges
    let mut adj: Vec<Vec<(usize, Vec2, Vec2)>> = vec![Vec::new(); n_faces];
    for h in &planar.hinges {
        if h.face_a < n_faces && h.face_b < n_faces {
            adj[h.face_a].push((h.face_b, h.p1, h.p2));
            adj[h.face_b].push((h.face_a, h.p1, h.p2));
        }
    }

    // BFS kinematic tree from root (BASE)
    let mut transforms: Vec<Option<Transform3D>> = vec![None; n_faces];
    transforms[root] = Some(Transform3D::IDENTITY);
    let mut queue = VecDeque::new();
    queue.push_back(root);
    let mut folded_count = 1usize;

    while let Some(parent) = queue.pop_front() {
        let parent_xf = transforms[parent].unwrap();
        for &(child, hp1, hp2) in &adj[parent] {
            if transforms[child].is_some() {
                continue;
            }
            // Orient hinge vector u = (p2 - p1) so that u x (child_centroid - p1) > 0,
            // guaranteeing positive rotation folds the child UPWARDS (+Z)!
            let child_c = planar.faces[child].centroid;
            let u2 = hp2 - hp1;
            let d2 = child_c - hp1;
            let (a, b) = if u2.cross(d2) >= 0.0 {
                (hp1, hp2)
            } else {
                (hp2, hp1)
            };
            let origin = Vec3::new(a.x, a.y, 0.0);
            let axis = Vec3::new(b.x - a.x, b.y - a.y, 0.0).normalized();
            let local_rot = Transform3D::rotation_around_axis(origin, axis, fold_rad);
            let child_xf = parent_xf.compose(&local_rot);
            transforms[child] = Some(child_xf);
            folded_count += 1;
            queue.push_back(child);
        }
    }

    // Any disconnected islands remain flat on Z=0
    for t in &mut transforms {
        if t.is_none() {
            *t = Some(Transform3D::IDENTITY);
        }
    }

    let (top_col, bot_col, edge_col) = material.colors();
    let half_t = (thickness_mm.clamp(0.2, 12.0)) * 0.5;

    let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut expand = |p: Vec3| {
        bmin.x = bmin.x.min(p.x);
        bmin.y = bmin.y.min(p.y);
        bmin.z = bmin.z.min(p.z);
        bmax.x = bmax.x.max(p.x);
        bmax.y = bmax.y.max(p.y);
        bmax.z = bmax.z.max(p.z);
    };

    for face in &planar.faces {
        let xf = transforms[face.id].unwrap();
        let is_base = face.id == root;
        let tris_2d = triangulate_ccw(&face.polygon);
        if tris_2d.is_empty() {
            continue;
        }

        let top_pts: Vec<Vec3> = face
            .polygon
            .iter()
            .map(|&p| {
                let v = xf.transform_point(Vec3::new(p.x, p.y, half_t));
                expand(v);
                v
            })
            .collect();
        let bot_pts: Vec<Vec3> = face
            .polygon
            .iter()
            .map(|&p| {
                let v = xf.transform_point(Vec3::new(p.x, p.y, -half_t));
                expand(v);
                v
            })
            .collect();

        let n_top = xf.transform_dir(Vec3::new(0.0, 0.0, 1.0)).normalized();
        let n_bot = n_top * -1.0;

        // Top (outer) and Bottom (inner) surfaces
        for [i0, i1, i2] in tris_2d {
            mesh.tris.push(Tri3D {
                a: top_pts[i0],
                b: top_pts[i1],
                c: top_pts[i2],
                normal: n_top,
                color: top_col,
                is_base,
            });
            // Reversed winding for bottom face
            mesh.tris.push(Tri3D {
                a: bot_pts[i0],
                b: bot_pts[i2],
                c: bot_pts[i1],
                normal: n_bot,
                color: bot_col,
                is_base,
            });
        }

        // Extruded cardboard thickness side walls + crisp outline edges
        let m = face.polygon.len();
        for i in 0..m {
            let j = (i + 1) % m;
            let t0 = top_pts[i];
            let t1 = top_pts[j];
            let b0 = bot_pts[i];
            let b1 = bot_pts[j];
            let side_n = (t1 - t0).cross(b0 - t0).normalized();
            mesh.tris.push(Tri3D {
                a: t0,
                b: b0,
                c: b1,
                normal: side_n,
                color: edge_col,
                is_base,
            });
            mesh.tris.push(Tri3D {
                a: t0,
                b: b1,
                c: t1,
                normal: side_n,
                color: edge_col,
                is_base,
            });
            mesh.outline_edges.push((t0, t1, false));
        }
    }

    // Add highlighted fold hinge lines
    for h in &planar.hinges {
        if let Some(xf) = transforms.get(h.face_a).and_then(|x| *x) {
            let a = xf.transform_point(Vec3::new(h.p1.x, h.p1.y, half_t + 0.15));
            let b = xf.transform_point(Vec3::new(h.p2.x, h.p2.y, half_t + 0.15));
            mesh.outline_edges.push((a, b, true));
        }
    }

    if bmin.x.is_finite() {
        mesh.center = (bmin + bmax) * 0.5;
        mesh.radius = ((bmax - bmin).len() * 0.5).max(20.0);
    }
    mesh.face_count = n_faces;
    mesh.folded_count = folded_count;
    mesh
}

// ============================================================================
// EXPORT 3D: WAVEFRONT OBJ (1:1 mm) & BINARY GLTF 2.0 (.GLB in meters)
// ============================================================================

pub fn export_obj(mesh: &FoldedMesh3D) -> String {
    let mut out = String::with_capacity(mesh.tris.len() * 140 + 256);
    out.push_str("# Troqueles Vicente 2.0 — Modelo 3D Plegado (escala 1:1 mm)\n");
    out.push_str("o TroquelPlegado\n");
    let mut v_idx = 1usize;
    for tri in &mesh.tris {
        let c = mesh.center;
        for p in [tri.a - c, tri.b - c, tri.c - c] {
            out.push_str(&format!("v {:.4} {:.4} {:.4}\n", p.x, p.z, -p.y));
        }
        let n = tri.normal;
        out.push_str(&format!("vn {:.5} {:.5} {:.5}\n", n.x, n.z, -n.y));
        let vn_idx = (v_idx - 1) / 3 + 1;
        out.push_str(&format!(
            "f {}//{} {}//{} {}//{}\n",
            v_idx,
            vn_idx,
            v_idx + 1,
            vn_idx,
            v_idx + 2,
            vn_idx
        ));
        v_idx += 3;
    }
    out
}

/// Exports a valid, self-contained glTF 2.0 Binary (`.glb`) scaled to standard meters (mm * 0.001).
pub fn export_glb(mesh: &FoldedMesh3D, material: BoardMaterial) -> Vec<u8> {
    let vert_count = mesh.tris.len() * 3;
    let mut bin: Vec<u8> = Vec::with_capacity(vert_count * 24);
    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];

    let scale = 0.001_f64; // mm -> meters (glTF standard)
    let c = mesh.center;

    // Buffer view 0: POSITION (VEC3 f32) — Y-up glTF convention: (x, z, -y)
    for tri in &mesh.tris {
        for p in [tri.a - c, tri.b - c, tri.c - c] {
            let v = [(p.x * scale) as f32, (p.z * scale) as f32, (-p.y * scale) as f32];
            for k in 0..3 {
                pos_min[k] = pos_min[k].min(v[k]);
                pos_max[k] = pos_max[k].max(v[k]);
                bin.extend_from_slice(&v[k].to_le_bytes());
            }
        }
    }
    let pos_byte_len = bin.len();

    // Buffer view 1: NORMAL (VEC3 f32)
    for tri in &mesh.tris {
        let n = [tri.normal.x as f32, tri.normal.z as f32, (-tri.normal.y) as f32];
        for _ in 0..3 {
            for k in 0..3 {
                bin.extend_from_slice(&n[k].to_le_bytes());
            }
        }
    }
    let norm_byte_len = bin.len() - pos_byte_len;
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    if vert_count == 0 {
        pos_min = [0.0; 3];
        pos_max = [0.0; 3];
    }

    let (base_rgb, _, _) = material.colors();
    let r = (base_rgb[0] as f32 / 255.0).powf(2.2);
    let g = (base_rgb[1] as f32 / 255.0).powf(2.2);
    let b = (base_rgb[2] as f32 / 255.0).powf(2.2);

    let json_str = format!(
        r#"{{"asset":{{"version":"2.0","generator":"Troqueles Vicente 2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0,"name":"Troquel"}}],"materials":[{{"name":"Carton","pbrMetallicRoughness":{{"baseColorFactor":[{r:.4},{g:.4},{b:.4},1.0],"metallicFactor":0.0,"roughnessFactor":0.85}},"doubleSided":true}}],"meshes":[{{"name":"TroquelMesh","primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"material":0}}]}}],"buffers":[{{"byteLength":{buf_len}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{pos_byte_len},"target":34962}},{{"buffer":0,"byteOffset":{pos_byte_len},"byteLength":{norm_byte_len},"target":34962}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":{vert_count},"type":"VEC3","min":[{min0:.6},{min1:.6},{min2:.6}],"max":[{max0:.6},{max1:.6},{max2:.6}]}},{{"bufferView":1,"componentType":5126,"count":{vert_count},"type":"VEC3"}}]}}"#,
        buf_len = bin.len(),
        pos_byte_len = pos_byte_len,
        norm_byte_len = norm_byte_len,
        vert_count = vert_count,
        min0 = pos_min[0],
        min1 = pos_min[1],
        min2 = pos_min[2],
        max0 = pos_max[0],
        max1 = pos_max[1],
        max2 = pos_max[2],
    );

    let mut json_bytes = json_str.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    // GLB Header: magic "glTF", version 2, total length
    glb.extend_from_slice(&0x46546C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON Chunk
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    // BIN Chunk
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Document, StrokeKind};
    use crate::planar::build_planar_graph;

    #[test]
    fn test_cross_folds_upward_to_90_deg_and_exports_glb_obj() {
        let mut doc = Document::new();
        // Base 100x80 with 4 fold hinges
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(100.0, 0.0), Vec2::new(100.0, 80.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(100.0, 80.0), Vec2::new(0.0, 80.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(0.0, 80.0), Vec2::new(0.0, 0.0), StrokeKind::Fold, None, None);
        // 4 outer flaps of height 30mm
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(0.0, -30.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(0.0, -30.0), Vec2::new(100.0, -30.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(100.0, -30.0), Vec2::new(100.0, 0.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(0.0, 80.0), Vec2::new(0.0, 110.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(0.0, 110.0), Vec2::new(100.0, 110.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(100.0, 110.0), Vec2::new(100.0, 80.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(-30.0, 0.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(-30.0, 0.0), Vec2::new(-30.0, 80.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(-30.0, 80.0), Vec2::new(0.0, 80.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(100.0, 0.0), Vec2::new(130.0, 0.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(130.0, 0.0), Vec2::new(130.0, 80.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(130.0, 80.0), Vec2::new(100.0, 80.0), StrokeKind::Cut, None, None);

        let graph = build_planar_graph(&doc, None);
        let mesh = build_folded_mesh(&graph, 1.0, 2.0, BoardMaterial::Kraft);
        assert_eq!(mesh.face_count, 5);
        assert_eq!(mesh.folded_count, 5);
        // Verify flaps folded upwards to Z ≈ 30 mm
        let max_z = mesh
            .tris
            .iter()
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(max_z > 29.5 && max_z < 32.0, "Expected flaps folded up to ~30mm, got {max_z}");

        let obj = export_obj(&mesh);
        assert!(obj.contains("v ") && obj.contains("f "));

        let glb = export_glb(&mesh, BoardMaterial::Kraft);
        assert!(glb.len() > 200);
        assert_eq!(&glb[0..4], b"glTF", "GLB must start with glTF magic");
    }
}
