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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoardMaterial {
    /// Blanco por fuera y por dentro
    WhiteWhite,
    /// Blanco por fuera y marrón (kraft) por dentro
    WhiteKraft,
    /// Marrón (kraft) por fuera y por dentro
    KraftKraft,
}

impl BoardMaterial {
    pub fn label(self) -> &'static str {
        match self {
            BoardMaterial::WhiteWhite => "Blanco / Blanco",
            BoardMaterial::WhiteKraft => "Blanco / Marrón",
            BoardMaterial::KraftKraft => "Marrón / Marrón",
        }
    }

    /// Returns `(interior_top_rgb, exterior_bottom_rgb, corrugated_edge_rgb)`.
    /// Note: when folding upwards (+Z), the flat sheet's top (+half_t) becomes the INSIDE
    /// of the box, and the flat sheet's bottom (-half_t) becomes the OUTSIDE of the box.
    pub fn colors(self) -> ([u8; 3], [u8; 3], [u8; 3]) {
        match self {
            BoardMaterial::WhiteWhite => ([226, 231, 238], [244, 246, 250], [186, 166, 138]),
            BoardMaterial::WhiteKraft => ([186, 144, 96], [244, 246, 250], [154, 118, 78]),
            BoardMaterial::KraftKraft => ([198, 158, 110], [176, 136, 92], [140, 102, 64]),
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
    pub uv_a: [f32; 2],
    pub uv_b: [f32; 2],
    pub uv_c: [f32; 2],
    pub is_base: bool,
    pub is_exterior: bool,
    pub is_edge: bool,
    pub face_id: usize,
}

/// 2D texture placement & orientation for exterior UV mapping on the folded 3D mesh.
#[derive(Debug, Clone, Copy, Default)]
pub struct ArtworkTransform {
    pub center: Vec2,
    pub width_mm: f64,
    pub height_mm: f64,
    pub rotation_deg: f64,
    pub flip_x: bool,
    pub flip_y: bool,
}

/// Per-fold keyframe track: lets the user specify when a specific fold starts & ends
/// on the 0..1 timeline, plus its initial and final/maximum angle in degrees (-180..=180).
#[derive(Debug, Clone, Copy)]
pub struct FoldTrackSpec {
    pub face_id: usize,
    pub start_t: f64,
    pub end_t: f64,
    pub start_deg: f64,
    pub end_deg: f64,
}

/// Optional per-face folding controls and exterior texture mapping for 3D assembly.
#[derive(Debug, Clone, Copy, Default)]
pub struct FoldOptions<'a> {
    pub root_face_id: Option<usize>,
    /// Ordered sequence of face IDs to fold one after another as `fold_progress` goes 0..1.
    pub fold_order: &'a [usize],
    /// Face IDs that fold in the negative (opposite) direction.
    pub negative_faces: &'a [usize],
    /// When `Some(list)`, ONLY faces in `list` fold; unselected faces stay at their base angle.
    pub manual_faces: Option<&'a [usize]>,
    /// Frozen starting fold angles `(face_id, angle_rad)` used as the 0% pose of a new animation.
    pub base_angles_rad: &'a [(usize, f64)],
    /// Optional explicit per-face timeline tracks (start/end time + start/end angle in degrees).
    pub fold_tracks: &'a [FoldTrackSpec],
    /// Optional per-face maximum angle caps `(face_id, max_abs_deg)` in degrees (`0.0..=180.0`):
    /// prevents a face from folding beyond its locked maximum angle even if the slider advances further.
    pub max_caps_deg: &'a [(usize, f64)],
    /// Optional 2D artwork transform for UV projection on exterior faces.
    pub artwork: Option<ArtworkTransform>,
}

/// Computes the exact current fold angle (in radians) for every face in `planar`
/// given `fold_progress` (`0.0` = 0°, `1.0` = 90°, `2.0` = 180°) and `opts`.
pub fn compute_current_face_angles(
    planar: &PlanarGraph,
    fold_progress: f64,
    opts: FoldOptions<'_>,
) -> Vec<(usize, f64)> {
    if planar.faces.is_empty() {
        return Vec::new();
    }
    let n_faces = planar.faces.len();
    let root = opts
        .root_face_id
        .or(planar.base_face_id)
        .unwrap_or(0)
        .min(n_faces - 1);
    let global_p = fold_progress.clamp(0.0, 2.0);
    let slider_deg = global_p * 90.0;

    let mut base_angle_map = vec![0.0_f64; n_faces];
    for &(fid, ang) in opts.base_angles_rad {
        if fid < n_faces && fid != root {
            base_angle_map[fid] = ang;
        }
    }

    let mut cap_map: Vec<Option<f64>> = vec![None; n_faces];
    for &(fid, cap) in opts.max_caps_deg {
        if fid < n_faces && fid != root {
            cap_map[fid] = Some(cap.abs().clamp(0.0, 180.0));
        }
    }

    let mut order_slot: Vec<Option<usize>> = vec![None; n_faces];
    let mut ordered_count = 0usize;
    for &fid in opts.fold_order {
        if fid < n_faces && fid != root && order_slot[fid].is_none() {
            order_slot[fid] = Some(ordered_count);
            ordered_count += 1;
        }
    }
    let has_unordered = ordered_count > 0
        && (0..n_faces).any(|fid| {
            fid != root
                && order_slot[fid].is_none()
                && opts.manual_faces.map_or(true, |m| m.contains(&fid))
        });
    let total_stages = if ordered_count > 0 {
        ordered_count + usize::from(has_unordered)
    } else {
        1
    };

    let mut out = Vec::with_capacity(n_faces);
    for fid in 0..n_faces {
        if fid == root {
            continue;
        }
        // 1. Explicit per-fold keyframe track (start/end % on 0..1 timeline, start/end ° up to ±180°)
        if let Some(tr) = opts.fold_tracks.iter().find(|t| t.face_id == fid) {
            let t_norm = (global_p * 0.5).clamp(0.0, 1.0);
            let u = if t_norm <= tr.start_t {
                0.0
            } else if t_norm >= tr.end_t || (tr.end_t - tr.start_t).abs() < 1e-6 {
                1.0
            } else {
                ((t_norm - tr.start_t) / (tr.end_t - tr.start_t)).clamp(0.0, 1.0)
            };
            let mut deg = tr.start_deg + (tr.end_deg - tr.start_deg) * u;
            if let Some(cap) = cap_map[fid] {
                if tr.end_deg >= tr.start_deg {
                    deg = deg.min(cap.max(tr.start_deg));
                } else {
                    deg = deg.max((-cap).min(tr.start_deg));
                }
            }
            let rad = deg.to_radians();
            if rad.abs() > 1e-6 {
                out.push((fid, rad));
            }
            continue;
        }

        // 2. Non-track face: frozen base angle, sequential fold_order, or direct manual/auto fold
        let base_deg = base_angle_map[fid].to_degrees();
        let should_fold = opts
            .manual_faces
            .map_or(true, |selected| selected.contains(&fid));
        if !should_fold {
            let rad = base_deg.to_radians();
            if rad.abs() > 1e-6 {
                out.push((fid, rad));
            }
            continue;
        }

        let sign = if opts.negative_faces.contains(&fid) {
            -1.0
        } else {
            1.0
        };

        let mut deg = if ordered_count > 0 {
            let stage = order_slot[fid].unwrap_or(ordered_count) as f64;
            let n = total_stages as f64;
            if global_p <= 1.0 {
                let child_t = (global_p * n - stage).clamp(0.0, 1.0);
                base_deg + (sign * 90.0 - base_deg) * child_t
            } else {
                let extra_t = (global_p - 1.0).clamp(0.0, 1.0);
                sign * (90.0 + 90.0 * extra_t)
            }
        } else if base_deg.abs() < 1e-6 {
            // Direct 1:1 angle mapping: slider 0°..=180° folds directly 0°..=±180°
            sign * slider_deg
        } else {
            // Smoothly continue folding from frozen pose `base_deg` by `sign * slider_deg`
            (base_deg + sign * slider_deg).clamp(-180.0, 180.0)
        };

        // Apply per-face locked maximum angle cap (prevents folding past locked max!)
        if let Some(cap) = cap_map[fid] {
            if sign >= 0.0 {
                deg = deg.min(cap.max(base_deg));
            } else {
                deg = deg.max((-cap).min(base_deg));
            }
        }

        let rad = deg.to_radians();
        if rad.abs() > 1e-6 {
            out.push((fid, rad));
        }
    }
    out
}

#[derive(Debug, Clone, Default)]
pub struct FoldedMesh3D {
    pub tris: Vec<Tri3D>,
    pub outline_edges: Vec<(Vec3, Vec3, bool)>, // (a, b, is_fold_hinge)
    pub support_footprint: Vec<Vec3>,
    pub root_face_id: Option<usize>,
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

/// Precomputed unit tangent and inward normal of a fold crease line belonging to a face.
#[derive(Debug, Clone, Copy)]
struct FaceHingeData {
    p1: Vec2,
    len: f64,
    tx: f64,
    ty: f64,
    nx: f64,
    ny: f64,
}

/// Sutherland-Hodgman clip of a 2D polygon against half-plane `(p - line_pt) · normal >= 0` (or `<= 0`).
fn clip_polygon_half_plane(poly: &[Vec2], line_pt: Vec2, normal: Vec2, keep_ge: bool) -> Vec<Vec2> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let eps = 1e-6;
    for i in 0..poly.len() {
        let cur = poly[i];
        let prev = poly[(i + poly.len() - 1) % poly.len()];
        let d_cur = (cur.x - line_pt.x) * normal.x + (cur.y - line_pt.y) * normal.y;
        let d_prev = (prev.x - line_pt.x) * normal.x + (prev.y - line_pt.y) * normal.y;
        let cur_in = if keep_ge { d_cur >= -eps } else { d_cur <= eps };
        let prev_in = if keep_ge { d_prev >= -eps } else { d_prev <= eps };
        if cur_in != prev_in {
            let denom = d_prev - d_cur;
            let t = if denom.abs() > 1e-12 { d_prev / denom } else { 0.5 };
            out.push(Vec2::new(
                prev.x + t * (cur.x - prev.x),
                prev.y + t * (cur.y - prev.y),
            ));
        }
        if cur_in {
            out.push(cur);
        }
    }
    out
}

/// Evaluates the symmetrical die-cut crease crushing ("hendido chafado por ambas caras") field
/// at any 2D point `p` inside a panel relative to all fold hinges touching that panel:
/// - `scale_z` in `[1.0 - crush_depth, 1.0]` pinches BOTH `+half_t` and `-half_t` symmetrically toward `z = 0`.
/// - `(grad_x, grad_y)` tilts surface normals smoothly into the crushed crease groove.
/// - `shade` gently darkens pressed fibers inside the crease valley.
fn evaluate_crease_crush_field(
    p: Vec2,
    hinges: &[FaceHingeData],
    crease_w: f64,
    crush_depth: f64,
) -> (f64, f64, f64, f64) {
    if crush_depth <= 0.001 || crease_w <= 0.05 || hinges.is_empty() {
        return (1.0, 0.0, 0.0, 1.0);
    }
    let mut min_scale_z = 1.0_f64;
    let mut grad_x = 0.0_f64;
    let mut grad_y = 0.0_f64;
    for hd in hinges {
        let d_perp = (p.x - hd.p1.x) * hd.nx + (p.y - hd.p1.y) * hd.ny;
        if d_perp < -0.25 || d_perp >= crease_w {
            continue;
        }
        let along = (p.x - hd.p1.x) * hd.tx + (p.y - hd.p1.y) * hd.ty;
        if along < -crease_w || along > hd.len + crease_w {
            continue;
        }
        let s = (d_perp.max(0.0) / crease_w).clamp(0.0, 1.0);
        // Smooth die-cut crease channel profile: s=0 -> 1-crush_depth, s=1 -> 1.0
        let smooth = s * s * (3.0 - 2.0 * s);
        let scale = (1.0 - crush_depth) + crush_depth * smooth;
        let d_scale_d_perp = (crush_depth * 6.0 * s * (1.0 - s)) / crease_w;
        if scale < min_scale_z {
            min_scale_z = scale;
        }
        grad_x += d_scale_d_perp * hd.nx;
        grad_y += d_scale_d_perp * hd.ny;
    }
    let compression = (1.0 - min_scale_z) / crush_depth.max(0.01);
    let shade = 1.0 - 0.28 * compression;
    (min_scale_z, grad_x, grad_y, shade)
}

#[inline]
fn apply_shade_rgb(rgb: [u8; 3], shade: f64) -> [u8; 3] {
    let s = shade.clamp(0.4, 1.0);
    [
        ((rgb[0] as f64) * s).round().clamp(0.0, 255.0) as u8,
        ((rgb[1] as f64) * s).round().clamp(0.0, 255.0) as u8,
        ((rgb[2] as f64) * s).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Builds a 3D folded solid mesh from the planar graph using BFS kinematics from `base_face_id`.
/// `fold_progress`: 0.0 (flat) ..= 1.0 (90 deg) ..= 2.0 (180 deg).
pub fn build_folded_mesh(
    planar: &PlanarGraph,
    fold_progress: f64,
    thickness_mm: f64,
    material: BoardMaterial,
) -> FoldedMesh3D {
    build_folded_mesh_with_root(planar, planar.base_face_id, fold_progress, thickness_mm, material)
}

/// Builds a 3D folded solid mesh keeping `root_face_id` (falling back to `planar.base_face_id`)
/// resting flat on the Z = 0.0 floor plane of the 3D space while all connected faces fold up from it.
pub fn build_folded_mesh_with_root(
    planar: &PlanarGraph,
    root_face_id: Option<usize>,
    fold_progress: f64,
    thickness_mm: f64,
    material: BoardMaterial,
) -> FoldedMesh3D {
    build_folded_mesh_with_options(
        planar,
        fold_progress,
        thickness_mm,
        material,
        FoldOptions {
            root_face_id,
            ..Default::default()
        },
    )
}

/// Builds a 3D folded solid mesh with full support for custom Apoyo root, sequential fold order,
/// negative-direction folds, manual-only face folding, and 2D-to-3D exterior UV texture mapping.
pub fn build_folded_mesh_with_options(
    planar: &PlanarGraph,
    fold_progress: f64,
    thickness_mm: f64,
    material: BoardMaterial,
    opts: FoldOptions<'_>,
) -> FoldedMesh3D {
    let mut mesh = FoldedMesh3D::default();
    if planar.faces.is_empty() {
        return mesh;
    }

    let n_faces = planar.faces.len();
    let root = opts
        .root_face_id
        .or(planar.base_face_id)
        .unwrap_or(0)
        .min(n_faces - 1);
    mesh.root_face_id = Some(root);

    let mut face_angles = vec![0.0_f64; n_faces];
    for (fid, ang) in compute_current_face_angles(planar, fold_progress, opts) {
        if fid < n_faces {
            face_angles[fid] = ang;
        }
    }

    // Build adjacency list from fold hinges
    let mut adj: Vec<Vec<(usize, Vec2, Vec2)>> = vec![Vec::new(); n_faces];
    for h in &planar.hinges {
        if h.face_a < n_faces && h.face_b < n_faces {
            adj[h.face_a].push((h.face_b, h.p1, h.p2));
            adj[h.face_b].push((h.face_a, h.p1, h.p2));
        }
    }

    // BFS kinematic tree from root (APOYO / BASE)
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
            let local_rad = face_angles[child];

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
            let local_rot = Transform3D::rotation_around_axis(origin, axis, local_rad);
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

    let (inner_col, outer_col, edge_col) = material.colors();
    let eff_thickness = thickness_mm.clamp(0.2, 12.0);
    let half_t = eff_thickness * 0.5;
    // Lift entire solid by +half_t so the support/root face underside rests flush on the Z = 0.0 3D surface.
    let z_lift = Vec3::new(0.0, 0.0, half_t);

    // Authentic die-cut crease crushing parameters ("hendido chafado por ambas caras")
    let crush_depth = 0.72_f64;
    let crease_w = (eff_thickness * 1.25).max(0.8);

    // Flute direction is ALWAYS vertical (along the 2D Y axis):
    // Edge UVs sample global X divided by the flute texture's visual wave span so horizontal cut edges
    // reveal the corrugated flutes while vertical cut edges (parallel to Y) stay smooth without fake waves!
    // corrugado.png = 295x37 px (aspect ~7.973); double-wall boardedge_double.jpg (~4.737 aspect for C8 >= 5.5 mm).
    let flute_aspect = if eff_thickness >= 5.5 { 4.737_f64 } else { 295.0_f64 / 37.0_f64 };
    let flute_wave_span_mm = eff_thickness.max(0.2) * flute_aspect;
    let global_min_x = planar
        .bbox
        .map(|(a, _)| a.x)
        .unwrap_or_else(|| {
            planar
                .faces
                .iter()
                .flat_map(|f| f.polygon.iter().map(|p| p.x))
                .fold(0.0_f64, f64::min)
        });

    if let Some(root_face) = planar.faces.get(root) {
        mesh.support_footprint = root_face
            .polygon
            .iter()
            .map(|&p| Vec3::new(p.x, p.y, 0.0))
            .collect();
    }

    let compute_uv = |p: Vec2| -> [f32; 2] {
        if let Some(art) = opts.artwork {
            if art.width_mm > 1e-6 && art.height_mm > 1e-6 {
                let d = p - art.center;
                let (s, c) = (-art.rotation_deg).to_radians().sin_cos();
                let lx = d.x * c - d.y * s;
                let ly = d.x * s + d.y * c;
                let mut u = (lx / art.width_mm + 0.5) as f32;
                let mut v = (0.5 - ly / art.height_mm) as f32;
                if art.flip_x {
                    u = 1.0 - u;
                }
                if art.flip_y {
                    v = 1.0 - v;
                }
                return [u, v];
            }
        }
        [0.0, 0.0]
    };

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

    let step_ratios = [0.18_f64, 0.42, 0.72, 1.0];

    for face in &planar.faces {
        let xf = transforms[face.id].unwrap();
        let is_base = face.id == root;
        let tris_2d = triangulate_ccw(&face.polygon);
        if tris_2d.is_empty() {
            continue;
        }

        // Collect all fold hinges connected to this face with inward normals pointing toward centroid
        let face_hinges: Vec<FaceHingeData> = planar
            .hinges
            .iter()
            .filter(|h| h.face_a == face.id || h.face_b == face.id)
            .filter_map(|h| {
                let dx = h.p2.x - h.p1.x;
                let dy = h.p2.y - h.p1.y;
                let len = dx.hypot(dy);
                if len < 1e-4 {
                    return None;
                }
                let tx = dx / len;
                let ty = dy / len;
                let mut nx = -ty;
                let mut ny = tx;
                if nx * (face.centroid.x - h.p1.x) + ny * (face.centroid.y - h.p1.y) < 0.0 {
                    nx = -nx;
                    ny = -ny;
                }
                Some(FaceHingeData {
                    p1: h.p1,
                    len,
                    tx,
                    ty,
                    nx,
                    ny,
                })
            })
            .collect();

        // 1. Subdivide triangulated face into parallel crease bands along every fold hinge
        let mut sub_polys: Vec<Vec<Vec2>> = tris_2d
            .into_iter()
            .map(|[i0, i1, i2]| vec![face.polygon[i0], face.polygon[i1], face.polygon[i2]])
            .collect();
        for hd in &face_hinges {
            let n_vec = Vec2::new(hd.nx, hd.ny);
            for &ratio in &step_ratios {
                let dist = crease_w * ratio;
                let line_pt = Vec2::new(hd.p1.x + hd.nx * dist, hd.p1.y + hd.ny * dist);
                let mut next_list = Vec::with_capacity(sub_polys.len() + 8);
                for poly in &sub_polys {
                    let p_near = clip_polygon_half_plane(poly, line_pt, n_vec, false);
                    let p_far = clip_polygon_half_plane(poly, line_pt, n_vec, true);
                    if p_near.len() >= 3 {
                        next_list.push(p_near);
                    }
                    if p_far.len() >= 3 {
                        next_list.push(p_far);
                    }
                }
                sub_polys = next_list;
            }
        }

        // Helper to evaluate a 2D point on this face with symmetrical crease crushing on BOTH sides
        let mut eval_pt = |p: Vec2| -> (Vec3, Vec3, Vec3, Vec3, [f32; 2], f64) {
            let (scale_z, gx, gy, shade) =
                evaluate_crease_crush_field(p, &face_hinges, crease_w, crush_depth);
            let z_top = half_t * scale_z;
            let z_bot = -half_t * scale_z;
            let top_w = xf.transform_point(Vec3::new(p.x, p.y, z_top)) + z_lift;
            let bot_w = xf.transform_point(Vec3::new(p.x, p.y, z_bot)) + z_lift;
            expand(top_w);
            expand(bot_w);
            // Tilted local normals pointing into the crushed crease groove on BOTH sides!
            let dz_dx = half_t * gx;
            let dz_dy = half_t * gy;
            let n_top_local = Vec3::new(-dz_dx, -dz_dy, 1.0).normalized();
            let n_bot_local = Vec3::new(-dz_dx, -dz_dy, -1.0).normalized();
            let n_top = xf.transform_dir(n_top_local).normalized();
            let n_bot = xf.transform_dir(n_bot_local).normalized();
            let uv = compute_uv(p);
            (top_w, bot_w, n_top, n_bot, uv, shade)
        };

        // 2. Top (inner) and Bottom (exterior) surfaces with crushed bevels & AO crease shading
        for poly in &sub_polys {
            if poly.len() < 3 {
                continue;
            }
            let verts: Vec<(Vec3, Vec3, Vec3, Vec3, [f32; 2], f64)> =
                poly.iter().map(|&p| eval_pt(p)).collect();
            let v0 = verts[0];
            for i in 1..verts.len() - 1 {
                let v1 = verts[i];
                let v2 = verts[i + 1];
                let tri_shade = (v0.5 + v1.5 + v2.5) / 3.0;
                let n_t = (v0.2 + v1.2 + v2.2).normalized();
                let n_b = (v0.3 + v1.3 + v2.3).normalized();
                // Top (interior) surface
                mesh.tris.push(Tri3D {
                    a: v0.0,
                    b: v1.0,
                    c: v2.0,
                    normal: n_t,
                    color: apply_shade_rgb(inner_col, tri_shade),
                    uv_a: [0.0, 0.0],
                    uv_b: [0.0, 0.0],
                    uv_c: [0.0, 0.0],
                    is_base,
                    is_exterior: false,
                    is_edge: false,
                    face_id: face.id,
                });
                // Bottom (exterior) surface with reversed winding + exterior print UV
                mesh.tris.push(Tri3D {
                    a: v0.1,
                    b: v2.1,
                    c: v1.1,
                    normal: n_b,
                    color: apply_shade_rgb(outer_col, tri_shade),
                    uv_a: v0.4,
                    uv_b: v2.4,
                    uv_c: v1.4,
                    is_base,
                    is_exterior: true,
                    is_edge: false,
                    face_id: face.id,
                });
            }
        }

        // 3. Corrugated cardboard thickness side walls (subdivided near creases to follow pinched profile!)
        //    Flutes ALWAYS run vertically along Y in 2D -> U = (p.x - global_min_x) / flute_wave_span_mm!
        let m = face.polygon.len();
        for i in 0..m {
            let a = face.polygon[i];
            let b = face.polygon[(i + 1) % m];
            let seg_len = a.dist(b);
            if seg_len < 1e-4 {
                continue;
            }
            let min_dist_hinge = face_hinges
                .iter()
                .map(|hd| {
                    let da = ((a.x - hd.p1.x) * hd.nx + (a.y - hd.p1.y) * hd.ny).abs();
                    let db = ((b.x - hd.p1.x) * hd.nx + (b.y - hd.p1.y) * hd.ny).abs();
                    da.min(db)
                })
                .fold(f64::INFINITY, f64::min);
            let num_sub = if min_dist_hinge <= crease_w * 1.25 {
                ((seg_len / (crease_w * 0.25)).ceil() as usize).clamp(1, 10)
            } else {
                // Subdivide long edges (~30 mm chunks) so Painter's-algorithm depth sorting stays crisp
                ((seg_len / 30.0).ceil() as usize).clamp(1, 12)
            };

            // Outward horizontal edge normal in local panel space (CCW polygon -> outward is (dy, -dx))
            let edge_n_local = Vec3::new(b.y - a.y, -(b.x - a.x), 0.0).normalized();
            let side_n = xf.transform_dir(edge_n_local).normalized();

            let (t_start, _, _, _, _, _) = eval_pt(a);
            let (t_end, _, _, _, _, _) = eval_pt(b);
            mesh.outline_edges.push((t_start, t_end, false));

            for k in 0..num_sub {
                let f0 = (k as f64) / (num_sub as f64);
                let f1 = ((k + 1) as f64) / (num_sub as f64);
                let p0 = Vec2::new(a.x + (b.x - a.x) * f0, a.y + (b.y - a.y) * f0);
                let p1 = Vec2::new(a.x + (b.x - a.x) * f1, a.y + (b.y - a.y) * f1);
                let (t0, b0, _, _, _, sh0) = eval_pt(p0);
                let (t1, b1, _, _, _, sh1) = eval_pt(p1);
                let e_col = apply_shade_rgb(edge_col, 0.5 * (sh0 + sh1));

                // Global vertical-flute UVs: horizontal edges show waves; vertical (Y) edges hold constant U!
                let u0 = ((p0.x - global_min_x) / flute_wave_span_mm) as f32;
                let u1 = ((p1.x - global_min_x) / flute_wave_span_mm) as f32;
                let v_bot = 0.04_f32;
                let v_top = 0.96_f32;

                mesh.tris.push(Tri3D {
                    a: t0,
                    b: b0,
                    c: b1,
                    normal: side_n,
                    color: e_col,
                    uv_a: [u0, v_top],
                    uv_b: [u0, v_bot],
                    uv_c: [u1, v_bot],
                    is_base,
                    is_exterior: false,
                    is_edge: true,
                    face_id: face.id,
                });
                mesh.tris.push(Tri3D {
                    a: t0,
                    b: b1,
                    c: t1,
                    normal: side_n,
                    color: e_col,
                    uv_a: [u0, v_top],
                    uv_b: [u1, v_bot],
                    uv_c: [u1, v_top],
                    is_base,
                    is_exterior: false,
                    is_edge: true,
                    face_id: face.id,
                });
            }
        }
    }

    // Add highlighted fold hinge lines
    for h in &planar.hinges {
        if let Some(xf) = transforms.get(h.face_a).and_then(|x| *x) {
            let a = xf.transform_point(Vec3::new(h.p1.x, h.p1.y, half_t + 0.15)) + z_lift;
            let b = xf.transform_point(Vec3::new(h.p2.x, h.p2.y, half_t + 0.15)) + z_lift;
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

    let (_, base_rgb, _) = material.colors();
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
        let mesh = build_folded_mesh(&graph, 1.0, 2.0, BoardMaterial::KraftKraft);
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

        let glb = export_glb(&mesh, BoardMaterial::KraftKraft);
        assert!(glb.len() > 200);
        assert_eq!(&glb[0..4], b"glTF", "GLB must start with glTF magic");

        // Verify choosing a side flap as custom Apoyo leaves THAT flap flat on Z = 0.0
        let flaps: Vec<usize> = graph
            .faces
            .iter()
            .filter(|f| Some(f.id) != graph.base_face_id)
            .map(|f| f.id)
            .collect();
        assert_eq!(flaps.len(), 4);
        let side_flap = flaps[0];
        let mesh_alt = build_folded_mesh_with_root(&graph, Some(side_flap), 1.0, 2.0, BoardMaterial::KraftKraft);
        assert_eq!(mesh_alt.root_face_id, Some(side_flap));
        assert_eq!(mesh_alt.folded_count, 5);
        let flap_tris: Vec<&Tri3D> = mesh_alt
            .tris
            .iter()
            .filter(|t| t.face_id == side_flap)
            .collect();
        assert!(!flap_tris.is_empty());
        let flap_min_z = flap_tris
            .iter()
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::INFINITY, f64::min);
        let flap_max_z = flap_tris
            .iter()
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(flap_min_z.abs() < 1e-6, "Support face bottom should sit on Z=0, got {flap_min_z}");
        assert!((flap_max_z - 2.0).abs() < 1e-6, "Support face top should sit on Z=thickness, got {flap_max_z}");

        // Verify negative fold bends flap downward (-Z)
        let mesh_neg = build_folded_mesh_with_options(
            &graph,
            1.0,
            2.0,
            BoardMaterial::WhiteKraft,
            FoldOptions {
                root_face_id: graph.base_face_id,
                negative_faces: &[flaps[0]],
                ..Default::default()
            },
        );
        let neg_min_z = mesh_neg
            .tris
            .iter()
            .filter(|t| t.face_id == flaps[0])
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::INFINITY, f64::min);
        assert!(neg_min_z < -25.0, "Negative fold flap should go downward (-Z), got {neg_min_z}");

        // Verify manual fold only folds selected flap while others stay flat
        let mesh_man = build_folded_mesh_with_options(
            &graph,
            1.0,
            2.0,
            BoardMaterial::WhiteWhite,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[flaps[0]]),
                ..Default::default()
            },
        );
        let f0_max_z = mesh_man
            .tris
            .iter()
            .filter(|t| t.face_id == flaps[0])
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::NEG_INFINITY, f64::max);
        let f1_max_z = mesh_man
            .tris
            .iter()
            .filter(|t| t.face_id == flaps[1])
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(f0_max_z > 29.0, "Manually selected flap should fold up, got {f0_max_z}");
        assert!((f1_max_z - 2.0).abs() < 1e-6, "Unselected flap should remain flat, got {f1_max_z}");

        // Verify fold order: at 25% progress with 4 ordered flaps, flaps[0] is 90° while flaps[1..3] are still flat
        let mesh_ord = build_folded_mesh_with_options(
            &graph,
            0.25,
            2.0,
            BoardMaterial::KraftKraft,
            FoldOptions {
                root_face_id: graph.base_face_id,
                fold_order: &flaps,
                ..Default::default()
            },
        );
        let ord0_max_z = mesh_ord
            .tris
            .iter()
            .filter(|t| t.face_id == flaps[0])
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::NEG_INFINITY, f64::max);
        let ord1_max_z = mesh_ord
            .tris
            .iter()
            .filter(|t| t.face_id == flaps[1])
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(ord0_max_z > 29.0, "First ordered flap should be fully folded at 25%, got {ord0_max_z}");
        assert!((ord1_max_z - 2.0).abs() < 1e-6, "Second ordered flap should still be flat at 25%, got {ord1_max_z}");

        // Verify freezing current pose as base_angles_rad preserves it at progress=0.0
        let frozen = compute_current_face_angles(
            &graph,
            1.0,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[flaps[0]]),
                ..Default::default()
            },
        );
        let mesh_frozen_0 = build_folded_mesh_with_options(
            &graph,
            0.0,
            2.0,
            BoardMaterial::KraftKraft,
            FoldOptions {
                root_face_id: graph.base_face_id,
                base_angles_rad: &frozen,
                ..Default::default()
            },
        );
        let frozen_f0_max_z = mesh_frozen_0
            .tris
            .iter()
            .filter(|t| t.face_id == flaps[0])
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::NEG_INFINITY, f64::max);
        let frozen_f1_max_z = mesh_frozen_0
            .tris
            .iter()
            .filter(|t| t.face_id == flaps[1])
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(frozen_f0_max_z > 29.0, "Frozen flap[0] should stay at 90° at progress=0.0, got {frozen_f0_max_z}");
        assert!((frozen_f1_max_z - 2.0).abs() < 1e-6, "Unfolded flap[1] should stay flat at progress=0.0, got {frozen_f1_max_z}");

        // Verify per-fold track (start_t=0.5..1.0, start_deg=0..end_deg=45) AND true 180° fold
        let tracks = [
            FoldTrackSpec {
                face_id: flaps[0],
                start_t: 0.5,
                end_t: 1.0,
                start_deg: 0.0,
                end_deg: 45.0,
            },
            FoldTrackSpec {
                face_id: flaps[1],
                start_t: 0.0,
                end_t: 1.0,
                start_deg: 0.0,
                end_deg: 180.0,
            },
        ];
        // At global_p = 0.5 (45° on 0..180° slider -> t_norm = 0.25): flap[0] still 0°, flap[1] at 45°
        let ang_early = compute_current_face_angles(
            &graph,
            0.5,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[flaps[0], flaps[1]]),
                fold_tracks: &tracks,
                ..Default::default()
            },
        );
        assert!(ang_early.iter().all(|&(id, _)| id != flaps[0]), "Before start_t=0.5, flap[0] should be 0°");
        // At global_p = 2.0 (180° on 0..180° slider -> t_norm = 1.0): flap[0] caps at 45°, flap[1] reaches true 180°
        let ang_end = compute_current_face_angles(
            &graph,
            2.0,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[flaps[0], flaps[1]]),
                fold_tracks: &tracks,
                ..Default::default()
            },
        );
        let a0 = ang_end.iter().find(|&&(id, _)| id == flaps[0]).unwrap().1.to_degrees();
        let a1 = ang_end.iter().find(|&&(id, _)| id == flaps[1]).unwrap().1.to_degrees();
        assert!((a0 - 45.0).abs() < 1e-6, "flap[0] should cap at 45°, got {a0}");
        assert!((a1 - 180.0).abs() < 1e-6, "flap[1] should reach true 180°, got {a1}");
    }

    #[test]
    fn test_true_180_deg_geometry_and_per_face_max_caps_zero_jump() {
        let mut doc = Document::new();
        // Base 100x80 with 4 fold hinges + 4 flaps of 30mm
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(100.0, 0.0), Vec2::new(100.0, 80.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(100.0, 80.0), Vec2::new(0.0, 80.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(0.0, 80.0), Vec2::new(0.0, 0.0), StrokeKind::Fold, None, None);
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
        let flaps: Vec<usize> = graph
            .faces
            .iter()
            .filter(|f| Some(f.id) != graph.base_face_id)
            .map(|f| f.id)
            .collect();
        assert_eq!(flaps.len(), 4);

        // 1. Default / cleared state (manual_faces = Some(&[])) stays 100% flat even at progress = 2.0 (180°)
        let cleared_ang = compute_current_face_angles(
            &graph,
            2.0,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[]),
                ..Default::default()
            },
        );
        assert!(cleared_ang.is_empty(), "Cleared animation must stay completely flat (0°)");

        // 2. True 180° geometric fold: at progress = 2.0, flap[0] rotates 180° back over the base (Z ≈ thickness = 2mm, NOT Z ≈ 30mm!)
        let mesh_180 = build_folded_mesh_with_options(
            &graph,
            2.0,
            2.0,
            BoardMaterial::KraftKraft,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[flaps[0]]),
                ..Default::default()
            },
        );
        let f0_max_z_180 = mesh_180
            .tris
            .iter()
            .filter(|t| t.face_id == flaps[0])
            .flat_map(|t| [t.a.z, t.b.z, t.c.z])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            f0_max_z_180 < 3.0,
            "At true 180° fold, flap must fold completely flat back over base (Z <= 2mm), got {f0_max_z_180}"
        );
        // Verify its centroid moved inside the base XY footprint [0..100, 0..80]
        let f0_xs: Vec<f64> = mesh_180
            .tris
            .iter()
            .filter(|t| t.face_id == flaps[0])
            .flat_map(|t| [t.a.x, t.b.x, t.c.x])
            .collect();
        let f0_ys: Vec<f64> = mesh_180
            .tris
            .iter()
            .filter(|t| t.face_id == flaps[0])
            .flat_map(|t| [t.a.y, t.b.y, t.c.y])
            .collect();
        let min_x = f0_xs.iter().copied().fold(f64::INFINITY, f64::min);
        let max_x = f0_xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_y = f0_ys.iter().copied().fold(f64::INFINITY, f64::min);
        let max_y = f0_ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            min_x >= -1e-3 && max_x <= 100.0 + 1e-3 && min_y >= -1e-3 && max_y <= 80.0 + 1e-3,
            "At true 180°, flap must lie over base [0..100, 0..80], got x=[{min_x},{max_x}] y=[{min_y},{max_y}]"
        );

        // 3. Per-face max caps in manual mode: flap[0] capped at 60°, flap[1] capped at 90°, flap[2] uncapped (180°), flap[3] negative capped at -120°
        let caps = [(flaps[0], 60.0), (flaps[1], 90.0), (flaps[3], 120.0)];
        // At slider = 45° (progress = 0.5): none have hit their caps yet -> exact 45°, 45°, 45°, -45°
        let ang_45 = compute_current_face_angles(
            &graph,
            0.5,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&flaps),
                negative_faces: &[flaps[3]],
                max_caps_deg: &caps,
                ..Default::default()
            },
        );
        let get_deg = |v: &[(usize, f64)], id: usize| -> f64 {
            v.iter().find(|&&(i, _)| i == id).map(|&(_, r)| r.to_degrees()).unwrap_or(0.0)
        };
        assert!((get_deg(&ang_45, flaps[0]) - 45.0).abs() < 1e-6);
        assert!((get_deg(&ang_45, flaps[1]) - 45.0).abs() < 1e-6);
        assert!((get_deg(&ang_45, flaps[2]) - 45.0).abs() < 1e-6);
        assert!((get_deg(&ang_45, flaps[3]) + 45.0).abs() < 1e-6);

        // At slider = 90° (progress = 1.0): flap[0] stopped at 60°, flap[1] reached 90° (zero jump!), flap[2]=90°, flap[3]=-90°
        let ang_90 = compute_current_face_angles(
            &graph,
            1.0,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&flaps),
                negative_faces: &[flaps[3]],
                max_caps_deg: &caps,
                ..Default::default()
            },
        );
        assert!((get_deg(&ang_90, flaps[0]) - 60.0).abs() < 1e-6);
        assert!((get_deg(&ang_90, flaps[1]) - 90.0).abs() < 1e-6);
        assert!((get_deg(&ang_90, flaps[2]) - 90.0).abs() < 1e-6);
        assert!((get_deg(&ang_90, flaps[3]) + 90.0).abs() < 1e-6);

        // At slider = 180° (progress = 2.0): caps hold rock-solid while uncapped flap[2] reaches full 180°!
        let ang_180 = compute_current_face_angles(
            &graph,
            2.0,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&flaps),
                negative_faces: &[flaps[3]],
                max_caps_deg: &caps,
                ..Default::default()
            },
        );
        assert!((get_deg(&ang_180, flaps[0]) - 60.0).abs() < 1e-6);
        assert!((get_deg(&ang_180, flaps[1]) - 90.0).abs() < 1e-6);
        assert!((get_deg(&ang_180, flaps[2]) - 180.0).abs() < 1e-6);
        assert!((get_deg(&ang_180, flaps[3]) + 120.0).abs() < 1e-6);

        // 4. Locking track #1 at 90° (end_t = 0.5, end_deg = 90.0) produces ZERO jump at progress = 1.0
        //    and stays locked at 90° while track #2 folds cleanly from t=0.5..1.0 up to 180°!
        let locked_tracks = [
            FoldTrackSpec {
                face_id: flaps[0],
                start_t: 0.0,
                end_t: 0.5,
                start_deg: 0.0,
                end_deg: 90.0,
            },
            FoldTrackSpec {
                face_id: flaps[1],
                start_t: 0.5,
                end_t: 1.0,
                start_deg: 0.0,
                end_deg: 180.0,
            },
        ];
        let t_mid = compute_current_face_angles(
            &graph,
            1.0, // slider 90° -> t_norm = 0.5
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[flaps[0], flaps[1]]),
                fold_tracks: &locked_tracks,
                ..Default::default()
            },
        );
        assert!((get_deg(&t_mid, flaps[0]) - 90.0).abs() < 1e-6, "Locked track #1 must stay at exact 90° at slider 90°");
        assert!((get_deg(&t_mid, flaps[1]) - 0.0).abs() < 1e-6, "Track #2 should start at 0° at slider 90°");

        let t_end = compute_current_face_angles(
            &graph,
            2.0, // slider 180° -> t_norm = 1.0
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[flaps[0], flaps[1]]),
                fold_tracks: &locked_tracks,
                ..Default::default()
            },
        );
        assert!((get_deg(&t_end, flaps[0]) - 90.0).abs() < 1e-6, "Locked track #1 must NOT fold past 90° at slider 180°");
        assert!((get_deg(&t_end, flaps[1]) - 180.0).abs() < 1e-6, "Track #2 must reach true 180° at slider 180°");

        // 5. Pose-freeze (Reset animación) + continuing fold on frozen face starts smoothly from 45° without jumping to 0°
        let frozen_pose = [(flaps[0], 45.0_f64.to_radians())];
        let cont_0 = compute_current_face_angles(
            &graph,
            0.0,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[flaps[0]]),
                base_angles_rad: &frozen_pose,
                ..Default::default()
            },
        );
        let cont_45 = compute_current_face_angles(
            &graph,
            0.5, // +45°
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[flaps[0]]),
                base_angles_rad: &frozen_pose,
                ..Default::default()
            },
        );
        assert!((get_deg(&cont_0, flaps[0]) - 45.0).abs() < 1e-6);
        assert!((get_deg(&cont_45, flaps[0]) - 90.0).abs() < 1e-6);
    }

    #[test]
    fn test_multi_step_per_fold_builder_and_unified_master_animation() {
        let mut doc = Document::new();
        // Base 100x80 with 4 fold hinges + 4 flaps of 30mm
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(100.0, 0.0), Vec2::new(100.0, 80.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(100.0, 80.0), Vec2::new(0.0, 80.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(0.0, 80.0), Vec2::new(0.0, 0.0), StrokeKind::Fold, None, None);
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
        let flaps: Vec<usize> = graph
            .faces
            .iter()
            .filter(|f| Some(f.id) != graph.base_face_id)
            .map(|f| f.id)
            .collect();
        let get_deg = |v: &[(usize, f64)], id: usize| -> f64 {
            v.iter().find(|&&(i, _)| i == id).map(|&(_, r)| r.to_degrees()).unwrap_or(0.0)
        };

        // Step 1 picked & folded to 90° and Fijado; Step 2 just picked -> starts at 0°!
        let tracks_step2_start = [
            FoldTrackSpec { face_id: flaps[0], start_t: 0.0, end_t: 0.5, start_deg: 0.0, end_deg: 90.0 },
            FoldTrackSpec { face_id: flaps[1], start_t: 0.5, end_t: 1.0, start_deg: 0.0, end_deg: 0.0 },
        ];
        // In Pose Builder view (global_p = 2.0 / 100%): flap[0] stays at 90°, new flap[1] starts at exact 0°!
        let pose_after_pick2 = compute_current_face_angles(
            &graph,
            2.0,
            FoldOptions {
                root_face_id: graph.base_face_id,
                manual_faces: Some(&[flaps[0], flaps[1]]),
                fold_tracks: &tracks_step2_start,
                ..Default::default()
            },
        );
        assert!((get_deg(&pose_after_pick2, flaps[0]) - 90.0).abs() < 1e-6);
        assert!((get_deg(&pose_after_pick2, flaps[1]) - 0.0).abs() < 1e-6);

        // User folds Step 2 to 135° & fixes it, then adds Step 3 negative -180° & fixes it
        let tracks_final = [
            FoldTrackSpec { face_id: flaps[0], start_t: 0.0, end_t: 1.0 / 3.0, start_deg: 0.0, end_deg: 90.0 },
            FoldTrackSpec { face_id: flaps[1], start_t: 1.0 / 3.0, end_t: 2.0 / 3.0, start_deg: 0.0, end_deg: 135.0 },
            FoldTrackSpec { face_id: flaps[2], start_t: 2.0 / 3.0, end_t: 1.0, start_deg: 0.0, end_deg: -180.0 },
        ];
        let eval_pct = |pct: f64| {
            compute_current_face_angles(
                &graph,
                pct / 50.0, // 0..100% -> 0.0..2.0
                FoldOptions {
                    root_face_id: graph.base_face_id,
                    manual_faces: Some(&[flaps[0], flaps[1], flaps[2]]),
                    fold_tracks: &tracks_final,
                    ..Default::default()
                },
            )
        };

        // 0%: all flat
        let a0 = eval_pct(0.0);
        assert!(a0.is_empty(), "Master animation at 0% must be completely flat");

        // 33.33%: Step 1 reaches 90°, Step 2 & 3 still 0°
        let a1 = eval_pct(100.0 / 3.0);
        assert!((get_deg(&a1, flaps[0]) - 90.0).abs() < 1e-4);
        assert!((get_deg(&a1, flaps[1]) - 0.0).abs() < 1e-4);
        assert!((get_deg(&a1, flaps[2]) - 0.0).abs() < 1e-4);

        // 66.67%: Step 1 holds 90°, Step 2 reaches 135°, Step 3 still 0°
        let a2 = eval_pct(200.0 / 3.0);
        assert!((get_deg(&a2, flaps[0]) - 90.0).abs() < 1e-4);
        assert!((get_deg(&a2, flaps[1]) - 135.0).abs() < 1e-4);
        assert!((get_deg(&a2, flaps[2]) - 0.0).abs() < 1e-4);

        // 100%: Step 1=90°, Step 2=135°, Step 3=-180°, untouched flap[3]=0°
        let a3 = eval_pct(100.0);
        assert!((get_deg(&a3, flaps[0]) - 90.0).abs() < 1e-4);
        assert!((get_deg(&a3, flaps[1]) - 135.0).abs() < 1e-4);
        assert!((get_deg(&a3, flaps[2]) + 180.0).abs() < 1e-4);
        assert!((get_deg(&a3, flaps[3]) - 0.0).abs() < 1e-4);
    }

    #[test]
    fn test_crease_crushing_both_sides_and_vertical_y_flute_edge_uvs() {
        let mut doc = Document::new();
        // Base 100x80 with 1 horizontal fold hinge at y=80 and top flap 100x40
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(100.0, 0.0), Vec2::new(100.0, 80.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(100.0, 80.0), Vec2::new(0.0, 80.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(0.0, 80.0), Vec2::new(0.0, 0.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(0.0, 80.0), Vec2::new(0.0, 120.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(0.0, 120.0), Vec2::new(100.0, 120.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(100.0, 120.0), Vec2::new(100.0, 80.0), StrokeKind::Cut, None, None);

        let graph = build_planar_graph(&doc, None);
        // Test C5 (4.5 mm) flat at 0° so we can directly inspect Z thickness and edge UVs
        let thick = 4.5;
        let mesh = build_folded_mesh(&graph, 0.0, thick, BoardMaterial::KraftKraft);

        // 1. Verify symmetrical crease crushing at the y=80 fold line:
        //    Away from hinge (y=20): Z spans full [0.0, 4.5].
        //    Right at hinge (y=80): BOTH sides pinch inward toward center z=2.25 -> Z spans [~1.62, ~2.88] (~28% thickness)!
        let mut z_at_hinge_min = f64::INFINITY;
        let mut z_at_hinge_max = f64::NEG_INFINITY;
        let mut z_away_min = f64::INFINITY;
        let mut z_away_max = f64::NEG_INFINITY;
        for tri in &mesh.tris {
            for p in [tri.a, tri.b, tri.c] {
                if (p.y - 80.0).abs() < 0.05 {
                    z_at_hinge_min = z_at_hinge_min.min(p.z);
                    z_at_hinge_max = z_at_hinge_max.max(p.z);
                } else if p.y < 30.0 {
                    z_away_min = z_away_min.min(p.z);
                    z_away_max = z_away_max.max(p.z);
                }
            }
        }
        assert!(z_away_min.abs() < 1e-4 && (z_away_max - thick).abs() < 1e-4, "Full C5 thickness away from hinge");
        let hinge_thickness = z_at_hinge_max - z_at_hinge_min;
        assert!(
            hinge_thickness < thick * 0.35 && z_at_hinge_min > 1.0 && z_at_hinge_max < thick - 1.0,
            "Fold crease must be symmetrically crushed from BOTH sides (~28% thickness), got [{z_at_hinge_min:.2}, {z_at_hinge_max:.2}]"
        );

        // 2. Verify vertical Y-axis flute edge UVs:
        //    - Horizontal edge at y=0 (x: 0..100) has large ΔU (corrugated waves visible!)
        //    - Vertical edge at x=0 (y: 0..80) has ΔU == 0 (smooth liner parallel to Y flute!)
        let mut horiz_u_min = f32::INFINITY;
        let mut horiz_u_max = f32::NEG_INFINITY;
        let mut vert_max_du = 0.0_f32;
        for tri in &mesh.tris {
            if !tri.is_edge {
                continue;
            }
            let du = (tri.uv_a[0] - tri.uv_b[0])
                .abs()
                .max((tri.uv_b[0] - tri.uv_c[0]).abs())
                .max((tri.uv_c[0] - tri.uv_a[0]).abs());
            if tri.a.y.abs() < 0.1 && tri.b.y.abs() < 0.1 && tri.c.y.abs() < 0.1 {
                for u in [tri.uv_a[0], tri.uv_b[0], tri.uv_c[0]] {
                    horiz_u_min = horiz_u_min.min(u);
                    horiz_u_max = horiz_u_max.max(u);
                }
            }
            if tri.a.x.abs() < 0.1 && tri.b.x.abs() < 0.1 && tri.c.x.abs() < 0.1 {
                vert_max_du = vert_max_du.max(du);
            }
        }
        let horiz_span_u = horiz_u_max - horiz_u_min;
        assert!(horiz_span_u > 1.5, "Horizontal edge must show multiple corrugated flute waves, got ΔU={horiz_span_u}");
        assert!(vert_max_du < 1e-4, "Vertical edge along Y flute axis must have constant U (no fake waves), got ΔU={vert_max_du}");

        // 3. Verify outward normals on all cut edges so backface culling NEVER hides cardboard thickness!
        let mut checked_edges = 0usize;
        for tri in &mesh.tris {
            if !tri.is_edge {
                continue;
            }
            if tri.a.y.abs() < 0.1 && tri.b.y.abs() < 0.1 && tri.c.y.abs() < 0.1 {
                assert!(tri.normal.y < -0.9, "Bottom edge y=0 must point outward (-Y), got {:?}", tri.normal);
                checked_edges += 1;
            } else if (tri.a.y - 120.0).abs() < 0.1 && (tri.b.y - 120.0).abs() < 0.1 && (tri.c.y - 120.0).abs() < 0.1 {
                assert!(tri.normal.y > 0.9, "Top edge y=120 must point outward (+Y), got {:?}", tri.normal);
                checked_edges += 1;
            } else if tri.a.x.abs() < 0.1 && tri.b.x.abs() < 0.1 && tri.c.x.abs() < 0.1 {
                assert!(tri.normal.x < -0.9, "Left edge x=0 must point outward (-X), got {:?}", tri.normal);
                checked_edges += 1;
            } else if (tri.a.x - 100.0).abs() < 0.1 && (tri.b.x - 100.0).abs() < 0.1 && (tri.c.x - 100.0).abs() < 0.1 {
                assert!(tri.normal.x > 0.9, "Right edge x=100 must point outward (+X), got {:?}", tri.normal);
                checked_edges += 1;
            }
        }
        assert!(checked_edges >= 8, "Expected outward edge triangles on all 4 sides, got {checked_edges}");
    }
}
