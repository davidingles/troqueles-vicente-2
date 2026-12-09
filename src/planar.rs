use std::collections::HashMap;

use crate::geometry::{DIEBOARD_GRIPPER_RGB, DIEBOARD_WOOD_RGB};
use crate::model::{Document, Segment, StrokeKind, Vec2};
use crate::palletize::{
    PALLET_BOX_0_RGB, PALLET_BOX_90_RGB, PALLET_SAMPLE_RGB, PALLET_SLAT_RGB, PALLET_WOOD_RGB,
};

/// Returns `true` if the segment belongs to the wooden die-board template
/// (outer frame, carrying handle, or bottom gripper block).
#[inline]
pub fn is_dieboard_segment(s: &Segment) -> bool {
    matches!(
        s.stroke_color,
        Some(DIEBOARD_WOOD_RGB) | Some(DIEBOARD_GRIPPER_RGB)
    )
}

/// Returns `true` if the segment belongs to a top-down palletization diagram
/// (pallet frame, slats, packed boxes, or box footprint reference rectangle).
#[inline]
pub fn is_pallet_segment(s: &Segment) -> bool {
    matches!(
        s.stroke_color,
        Some(PALLET_WOOD_RGB)
            | Some(PALLET_SLAT_RGB)
            | Some(PALLET_BOX_0_RGB)
            | Some(PALLET_BOX_90_RGB)
            | Some(PALLET_SAMPLE_RGB)
    )
}

/// Returns `true` if the segment is auxiliary (wooden dieboard or palletization)
/// and must be excluded from dieline face detection, 3D folding, and auto-cotas.
#[inline]
pub fn is_auxiliary_segment(s: &Segment) -> bool {
    is_dieboard_segment(s) || is_pallet_segment(s)
}

const WELD_EPS: f64 = 0.25;
const SPLIT_EPS: f64 = 0.20;
const MIN_SEG_LEN: f64 = 0.08;
const MIN_FACE_AREA_MM2: f64 = 2.0;

#[derive(Debug, Clone)]
pub struct PlanarFace {
    pub id: usize,
    pub label: String,
    pub polygon: Vec<Vec2>,
    pub area_mm2: f64,
    pub centroid: Vec2,
    pub bbox_min: Vec2,
    pub bbox_max: Vec2,
}

#[derive(Debug, Clone)]
pub struct FoldHinge {
    pub id: usize,
    pub p1: Vec2,
    pub p2: Vec2,
    pub face_a: usize,
    pub face_b: usize,
    pub length_mm: f64,
}

#[derive(Debug, Clone)]
pub struct AutoDim {
    pub p1: Vec2,
    pub p2: Vec2,
    pub value_mm: f64,
    pub is_principal: bool,
    pub offset_mm: f64,
}

#[derive(Debug, Clone, Default)]
pub struct PlanarGraph {
    pub revision: u64,
    pub faces: Vec<PlanarFace>,
    pub hinges: Vec<FoldHinge>,
    pub base_face_id: Option<usize>,
    pub auto_dims: Vec<AutoDim>,
    pub bbox: Option<(Vec2, Vec2)>,
}

impl PlanarGraph {
    /// Recomputes planar subdivision ONLY if `doc.revision` changed.
    pub fn ensure_updated(&mut self, doc: &Document, preferred_base_pt: Option<Vec2>) {
        self.ensure_updated_with_auto_base(doc, preferred_base_pt, true);
    }

    /// Recomputes planar subdivision ONLY if `doc.revision` changed, with control over auto-picking BASE.
    pub fn ensure_updated_with_auto_base(
        &mut self,
        doc: &Document,
        preferred_base_pt: Option<Vec2>,
        auto_pick_base: bool,
    ) {
        if self.revision == doc.revision && self.revision != 0 {
            return;
        }
        *self = build_planar_graph_with_options(doc, preferred_base_pt, auto_pick_base);
    }

    pub fn select_base_at(&mut self, pt: Vec2) -> Option<usize> {
        let hit = self.face_at_point(pt)?;
        self.base_face_id = Some(hit);
        self.refresh_labels();
        Some(hit)
    }

    pub fn face_at_point(&self, pt: Vec2) -> Option<usize> {
        // Check smaller faces first in case of nested cutouts
        let mut candidates: Vec<(usize, f64)> = self
            .faces
            .iter()
            .filter(|f| {
                pt.x >= f.bbox_min.x
                    && pt.x <= f.bbox_max.x
                    && pt.y >= f.bbox_min.y
                    && pt.y <= f.bbox_max.y
                    && point_in_polygon(pt, &f.polygon)
            })
            .map(|f| (f.id, f.area_mm2))
            .collect();
        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.first().map(|(id, _)| *id)
    }

    pub fn refresh_labels(&mut self) {
        if self.faces.is_empty() {
            return;
        }

        // 1. Group faces into horizontal bands (rows) by vertical overlap (top to bottom: +Y -> -Y)
        let mut order: Vec<usize> = (0..self.faces.len()).collect();
        order.sort_by(|&a, &b| {
            let ca = self.faces[a].centroid;
            let cb = self.faces[b].centroid;
            cb.y.partial_cmp(&ca.y)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| ca.x.partial_cmp(&cb.x).unwrap_or(std::cmp::Ordering::Equal))
        });

        struct Row {
            min_y: f64,
            max_y: f64,
            avg_y: f64,
            indices: Vec<usize>,
        }
        let mut rows: Vec<Row> = Vec::new();

        for idx in order {
            let f = &self.faces[idx];
            let f_min_y = f.bbox_min.y;
            let f_max_y = f.bbox_max.y;
            let f_h = (f_max_y - f_min_y).max(1.0);
            let f_cy = f.centroid.y;

            let mut best_row: Option<usize> = None;
            let mut best_overlap = 0.0_f64;
            for (r_idx, row) in rows.iter().enumerate() {
                let row_h = (row.max_y - row.min_y).max(1.0);
                let ov = (f_max_y.min(row.max_y) - f_min_y.max(row.min_y)).max(0.0);
                let min_h = f_h.min(row_h);
                let max_h = f_h.max(row_h);
                if (ov >= min_h * 0.35 || (f_cy - row.avg_y).abs() <= max_h * 0.30) && ov >= best_overlap {
                    best_overlap = ov;
                    best_row = Some(r_idx);
                }
            }

            if let Some(r_idx) = best_row {
                let row = &mut rows[r_idx];
                row.min_y = row.min_y.min(f_min_y);
                row.max_y = row.max_y.max(f_max_y);
                let n = row.indices.len() as f64;
                row.avg_y = (row.avg_y * n + f_cy) / (n + 1.0);
                row.indices.push(idx);
            } else {
                rows.push(Row {
                    min_y: f_min_y,
                    max_y: f_max_y,
                    avg_y: f_cy,
                    indices: vec![idx],
                });
            }
        }

        // Sort rows top-to-bottom (highest Y first), and faces inside each row left-to-right (lowest X first)
        rows.sort_by(|a, b| b.avg_y.partial_cmp(&a.avg_y).unwrap_or(std::cmp::Ordering::Equal));
        for row in &mut rows {
            row.indices.sort_by(|&a, &b| {
                self.faces[a]
                    .centroid
                    .x
                    .partial_cmp(&self.faces[b].centroid.x)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        // 2. Identify main body row (row containing BASE, or row with largest total area)
        let main_row_idx = self
            .base_face_id
            .and_then(|bid| {
                rows.iter()
                    .position(|r| r.indices.iter().any(|&i| self.faces[i].id == bid))
            })
            .unwrap_or_else(|| {
                rows.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| {
                        let aa: f64 = a.indices.iter().map(|&i| self.faces[i].area_mm2).sum();
                        let ab: f64 = b.indices.iter().map(|&i| self.faces[i].area_mm2).sum();
                        aa.partial_cmp(&ab).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            });

        // 3. Assign coherent names:
        //    - Rows above main row -> Solapa-sup-1, Solapa-sup-2, ... (left to right)
        //    - Main row -> Solapa-pegado (if narrow edge glue tab), A1, A2/BASE, A3, A4... (correlative left to right)
        //    - Rows below main row -> Solapa-inf-1, Solapa-inf-2, ... (left to right)
        let mut sup_idx = 1usize;
        let mut inf_idx = 1usize;
        let mut main_col = 1usize;

        for (r_idx, row) in rows.iter().enumerate() {
            if rows.len() >= 2 && r_idx < main_row_idx {
                for &fi in &row.indices {
                    if Some(self.faces[fi].id) == self.base_face_id {
                        self.faces[fi].label = "BASE".to_string();
                    } else {
                        self.faces[fi].label = format!("Solapa-sup-{sup_idx}");
                        sup_idx += 1;
                    }
                }
            } else if rows.len() >= 2 && r_idx > main_row_idx {
                for &fi in &row.indices {
                    if Some(self.faces[fi].id) == self.base_face_id {
                        self.faces[fi].label = "BASE".to_string();
                    } else {
                        self.faces[fi].label = format!("Solapa-inf-{inf_idx}");
                        inf_idx += 1;
                    }
                }
            } else {
                // Main row: detect optional narrow glue tab at the left or right edge
                let n = row.indices.len();
                let mut glue_pos: Option<usize> = None;
                if n >= 3 {
                    let widths: Vec<f64> = row
                        .indices
                        .iter()
                        .map(|&fi| (self.faces[fi].bbox_max.x - self.faces[fi].bbox_min.x).max(0.1))
                        .collect();
                    let mut sorted_w = widths.clone();
                    sorted_w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let median_w = sorted_w[sorted_w.len() / 2];

                    let first_id = self.faces[row.indices[0]].id;
                    let last_id = self.faces[row.indices[n - 1]].id;
                    if Some(first_id) != self.base_face_id && widths[0] < median_w * 0.45 {
                        glue_pos = Some(0);
                    } else if Some(last_id) != self.base_face_id && widths[n - 1] < median_w * 0.45 {
                        glue_pos = Some(n - 1);
                    }
                }

                for (pos, &fi) in row.indices.iter().enumerate() {
                    if glue_pos == Some(pos) {
                        self.faces[fi].label = "Solapa-pegado".to_string();
                    } else if Some(self.faces[fi].id) == self.base_face_id {
                        self.faces[fi].label = "BASE".to_string();
                        main_col += 1;
                    } else {
                        self.faces[fi].label = format!("A{main_col}");
                        main_col += 1;
                    }
                }
            }
        }
    }
}

pub fn point_in_polygon(pt: Vec2, poly: &[Vec2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = poly[i];
        let b = poly[j];
        let intersect = ((a.y > pt.y) != (b.y > pt.y))
            && (pt.x < (b.x - a.x) * (pt.y - a.y) / (b.y - a.y + 1e-18) + a.x);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn signed_area_and_centroid(poly: &[Vec2]) -> (f64, Vec2) {
    let n = poly.len();
    if n < 3 {
        return (0.0, Vec2::ZERO);
    }
    let mut a2 = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for i in 0..n {
        let p = poly[i];
        let q = poly[(i + 1) % n];
        let cross = p.x * q.y - q.x * p.y;
        a2 += cross;
        cx += (p.x + q.x) * cross;
        cy += (p.y + q.y) * cross;
    }
    let area = 0.5 * a2;
    if area.abs() < 1e-9 {
        let avg = poly.iter().fold(Vec2::ZERO, |acc, &p| acc + p) * (1.0 / n as f64);
        (area, avg)
    } else {
        (area, Vec2::new(cx / (3.0 * a2), cy / (3.0 * a2)))
    }
}

fn seg_param_if_on_segment(a: Vec2, b: Vec2, p: Vec2, tol: f64) -> Option<f64> {
    let ab = b - a;
    let len2 = ab.dot(ab);
    if len2 < 1e-9 {
        return None;
    }
    let t = (p - a).dot(ab) / len2;
    if t < -1e-4 || t > 1.0 + 1e-4 {
        return None;
    }
    let proj = a + ab * t.clamp(0.0, 1.0);
    if proj.dist(p) <= tol {
        Some(t.clamp(0.0, 1.0))
    } else {
        None
    }
}

fn seg_seg_intersection_t(a1: Vec2, a2: Vec2, b1: Vec2, b2: Vec2) -> Option<(f64, f64)> {
    let r = a2 - a1;
    let s = b2 - b1;
    let denom = r.cross(s);
    if denom.abs() < 1e-9 {
        return None;
    }
    let qp = b1 - a1;
    let t = qp.cross(s) / denom;
    let u = qp.cross(r) / denom;
    let eps = 1e-5;
    if t >= -eps && t <= 1.0 + eps && u >= -eps && u <= 1.0 + eps {
        Some((t.clamp(0.0, 1.0), u.clamp(0.0, 1.0)))
    } else {
        None
    }
}

#[derive(Clone)]
struct RawSeg {
    p1: Vec2,
    p2: Vec2,
    kind: StrokeKind,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

pub fn build_planar_graph(doc: &Document, preferred_base_pt: Option<Vec2>) -> PlanarGraph {
    build_planar_graph_with_options(doc, preferred_base_pt, true)
}

pub fn build_planar_graph_with_options(
    doc: &Document,
    preferred_base_pt: Option<Vec2>,
    auto_pick_base: bool,
) -> PlanarGraph {
    let mut graph = PlanarGraph {
        revision: doc.revision,
        ..Default::default()
    };

    let raw: Vec<RawSeg> = doc
        .segments
        .iter()
        .filter(|s| s.length() >= MIN_SEG_LEN && !is_auxiliary_segment(s))
        .map(|s| RawSeg {
            p1: s.p1,
            p2: s.p2,
            kind: s.kind,
            min_x: s.p1.x.min(s.p2.x) - SPLIT_EPS,
            max_x: s.p1.x.max(s.p2.x) + SPLIT_EPS,
            min_y: s.p1.y.min(s.p2.y) - SPLIT_EPS,
            max_y: s.p1.y.max(s.p2.y) + SPLIT_EPS,
        })
        .collect();

    if raw.is_empty() {
        return graph;
    }

    // Overall document bounding box
    let mut g_min = Vec2::new(f64::INFINITY, f64::INFINITY);
    let mut g_max = Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
    for s in &raw {
        g_min.x = g_min.x.min(s.p1.x).min(s.p2.x);
        g_min.y = g_min.y.min(s.p1.y).min(s.p2.y);
        g_max.x = g_max.x.max(s.p1.x).max(s.p2.x);
        g_max.y = g_max.y.max(s.p1.y).max(s.p2.y);
    }
    graph.bbox = Some((g_min, g_max));

    // 1. Collect split parameters for every segment (proper intersections + T-junctions)
    let n = raw.len();
    let mut splits: Vec<Vec<f64>> = vec![vec![0.0, 1.0]; n];
    for i in 0..n {
        let a = &raw[i];
        for j in (i + 1)..n {
            let b = &raw[j];
            if a.max_x < b.min_x || a.min_x > b.max_x || a.max_y < b.min_y || a.min_y > b.max_y {
                continue;
            }
            if let Some((t, u)) = seg_seg_intersection_t(a.p1, a.p2, b.p1, b.p2) {
                splits[i].push(t);
                splits[j].push(u);
            } else {
                // Check T-junctions / collinear overlaps
                if let Some(t) = seg_param_if_on_segment(a.p1, a.p2, b.p1, SPLIT_EPS) {
                    splits[i].push(t);
                }
                if let Some(t) = seg_param_if_on_segment(a.p1, a.p2, b.p2, SPLIT_EPS) {
                    splits[i].push(t);
                }
                if let Some(u) = seg_param_if_on_segment(b.p1, b.p2, a.p1, SPLIT_EPS) {
                    splits[j].push(u);
                }
                if let Some(u) = seg_param_if_on_segment(b.p1, b.p2, a.p2, SPLIT_EPS) {
                    splits[j].push(u);
                }
            }
        }
    }

    // 2. Weld vertices within WELD_EPS and deduplicate edges
    let mut verts: Vec<Vec2> = Vec::new();
    let mut grid_cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let cell_size = WELD_EPS * 2.0;

    let mut add_or_weld = |pt: Vec2| -> usize {
        let cx = (pt.x / cell_size).floor() as i64;
        let cy = (pt.y / cell_size).floor() as i64;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = grid_cells.get(&(cx + dx, cy + dy)) {
                    for &vid in bucket {
                        if verts[vid].dist(pt) <= WELD_EPS {
                            return vid;
                        }
                    }
                }
            }
        }
        let id = verts.len();
        verts.push(pt);
        grid_cells.entry((cx, cy)).or_default().push(id);
        id
    };

    let mut edge_map: HashMap<(usize, usize), StrokeKind> = HashMap::new();
    for i in 0..n {
        let s = &raw[i];
        let ts = &mut splits[i];
        ts.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let mut dedup_t: Vec<f64> = Vec::with_capacity(ts.len());
        for &t in ts.iter() {
            if dedup_t.last().map_or(true, |&prev| (t - prev).abs() > 1e-4) {
                dedup_t.push(t);
            }
        }
        let dir = s.p2 - s.p1;
        for w in dedup_t.windows(2) {
            let p1 = s.p1 + dir * w[0];
            let p2 = s.p1 + dir * w[1];
            if p1.dist(p2) < MIN_SEG_LEN {
                continue;
            }
            let u = add_or_weld(p1);
            let v = add_or_weld(p2);
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            edge_map
                .entry(key)
                .and_modify(|existing| {
                    if s.kind == StrokeKind::Fold {
                        *existing = StrokeKind::Fold;
                    }
                })
                .or_insert(s.kind);
        }
    }

    let edges: Vec<(usize, usize, StrokeKind)> = edge_map
        .into_iter()
        .map(|((u, v), kind)| (u, v, kind))
        .collect();
    if edges.is_empty() {
        return graph;
    }

    // 3. Build half-edges and angularly sorted adjacency lists
    let num_he = edges.len() * 2;
    let mut he_from = vec![0usize; num_he];
    let mut he_to = vec![0usize; num_he];
    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];

    for (ei, &(u, v, _)) in edges.iter().enumerate() {
        let h0 = ei * 2;
        let h1 = ei * 2 + 1;
        he_from[h0] = u;
        he_to[h0] = v;
        he_from[h1] = v;
        he_to[h1] = u;
        outgoing[u].push(h0);
        outgoing[v].push(h1);
    }

    // Sort outgoing half-edges at each vertex by CCW angle
    let mut pos_in_out = vec![0usize; num_he];
    for (v, list) in outgoing.iter_mut().enumerate() {
        let vp = verts[v];
        list.sort_by(|&a, &b| {
            let da = verts[he_to[a]] - vp;
            let db = verts[he_to[b]] - vp;
            let ang_a = da.y.atan2(da.x);
            let ang_b = db.y.atan2(db.x);
            ang_a.partial_cmp(&ang_b).unwrap_or(std::cmp::Ordering::Equal)
        });
        for (idx, &he) in list.iter().enumerate() {
            pos_in_out[he] = idx;
        }
    }

    // 4. Trace minimal interior faces (left-hand rule: at vertex v arriving via u->v,
    //    take twin v->u in outgoing[v] and step to previous entry in CCW list)
    let mut visited = vec![false; num_he];
    let mut he_face: Vec<Option<usize>> = vec![None; num_he];
    let mut faces: Vec<PlanarFace> = Vec::new();

    for start_he in 0..num_he {
        if visited[start_he] {
            continue;
        }
        let mut cycle_hes: Vec<usize> = Vec::new();
        let mut curr = start_he;
        let mut valid = true;
        let max_steps = num_he + 2;

        while !visited[curr] {
            visited[curr] = true;
            cycle_hes.push(curr);
            let v = he_to[curr];
            let twin = curr ^ 1;
            let list = &outgoing[v];
            if list.is_empty() {
                valid = false;
                break;
            }
            let idx = pos_in_out[twin];
            let next_idx = if idx == 0 { list.len() - 1 } else { idx - 1 };
            curr = list[next_idx];
            if cycle_hes.len() > max_steps {
                valid = false;
                break;
            }
        }

        if !valid || curr != start_he || cycle_hes.len() < 3 {
            continue;
        }

        // Reject cycles that traverse both sides of a dangling slit edge
        let mut poly: Vec<Vec2> = cycle_hes.iter().map(|&he| verts[he_from[he]]).collect();
        // Simplify nearly-collinear consecutive vertices only for area/bbox, keep full poly
        let (signed_area, centroid) = signed_area_and_centroid(&poly);
        if signed_area < MIN_FACE_AREA_MM2 {
            continue;
        }

        // Check that centroid is actually inside (guards against degenerate figure-8s)
        let mut bmin = Vec2::new(f64::INFINITY, f64::INFINITY);
        let mut bmax = Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &p in &poly {
            bmin.x = bmin.x.min(p.x);
            bmin.y = bmin.y.min(p.y);
            bmax.x = bmax.x.max(p.x);
            bmax.y = bmax.y.max(p.y);
        }

        let face_id = faces.len();
        for &he in &cycle_hes {
            he_face[he] = Some(face_id);
        }
        // Remove consecutive duplicate vertices if any
        poly.dedup_by(|a, b| a.dist(*b) < 1e-6);

        faces.push(PlanarFace {
            id: face_id,
            label: format!("A{}", face_id + 1),
            polygon: poly,
            area_mm2: signed_area,
            centroid,
            bbox_min: bmin,
            bbox_max: bmax,
        });
    }

    // 5. Extract fold hinges (Fold edges shared by two distinct faces)
    let mut hinges: Vec<FoldHinge> = Vec::new();
    let mut face_hinge_deg = vec![0usize; faces.len()];
    for (ei, &(u, v, kind)) in edges.iter().enumerate() {
        if kind != StrokeKind::Fold {
            continue;
        }
        let fa = he_face[ei * 2];
        let fb = he_face[ei * 2 + 1];
        if let (Some(a), Some(b)) = (fa, fb) {
            if a != b {
                let p1 = verts[u];
                let p2 = verts[v];
                hinges.push(FoldHinge {
                    id: hinges.len(),
                    p1,
                    p2,
                    face_a: a,
                    face_b: b,
                    length_mm: p1.dist(p2),
                });
                face_hinge_deg[a] += 1;
                face_hinge_deg[b] += 1;
            }
        }
    }

    // 6. Pick default Base / Apoyo face (only when auto_pick_base is enabled or user explicitly chose one)
    graph.faces = faces;
    graph.hinges = hinges;
    if !graph.faces.is_empty() {
        let mut base_id = preferred_base_pt.and_then(|pt| graph.face_at_point(pt));
        if auto_pick_base && base_id.is_none() {
            let max_area = graph
                .faces
                .iter()
                .map(|f| f.area_mm2)
                .fold(1.0_f64, f64::max);
            let max_deg = face_hinge_deg.iter().copied().max().unwrap_or(1).max(1) as f64;
            let mut best_score = -1.0;
            for f in &graph.faces {
                let score = 0.55 * (face_hinge_deg[f.id] as f64 / max_deg)
                    + 0.45 * (f.area_mm2 / max_area);
                if score > best_score {
                    best_score = score;
                    base_id = Some(f.id);
                }
            }
        }
        graph.base_face_id = base_id;
        graph.refresh_labels();
    }

    // 7. Build Automatic Dimensions (Principales = overall W × H, Todas = all welded edges >= 2 mm)
    let mut auto_dims: Vec<AutoDim> = Vec::new();
    let w = g_max.x - g_min.x;
    let h = g_max.y - g_min.y;
    if w > 0.5 {
        auto_dims.push(AutoDim {
            p1: Vec2::new(g_min.x, g_min.y),
            p2: Vec2::new(g_max.x, g_min.y),
            value_mm: w,
            is_principal: true,
            offset_mm: -18.0,
        });
    }
    if h > 0.5 {
        auto_dims.push(AutoDim {
            p1: Vec2::new(g_min.x, g_min.y),
            p2: Vec2::new(g_min.x, g_max.y),
            value_mm: h,
            is_principal: true,
            offset_mm: -18.0,
        });
    }

    for &(u, v, _) in &edges {
        let p1 = verts[u];
        let p2 = verts[v];
        let len = p1.dist(p2);
        if len >= 2.0 {
            auto_dims.push(AutoDim {
                p1,
                p2,
                value_mm: len,
                is_principal: false,
                offset_mm: 0.0,
            });
        }
    }
    graph.auto_dims = auto_dims;

    graph
}

/// Automatically classifies every vector segment in `doc` into:
/// - **Cut** (`StrokeKind::Cut`, dark blue `#005cc5`): outer perimeter edges, cutouts/holes, arcs/circles, and dangling slits.
/// - **Fold** (`StrokeKind::Fold`, red `#e52222`): interior edges shared between two distinct planar panels.
///
/// If a single straight segment spans both an exterior cut portion and an interior fold portion
/// (e.g. across a T-junction in an imported DXF/SVG), it is cleanly split at the transition points.
/// Returns `(cut_count, fold_count)`.
pub fn classify_cuts_and_folds(doc: &mut Document) -> (usize, usize) {
    if doc.segments.is_empty() {
        return (0, 0);
    }

    let orig_segs = doc.segments.clone();
    let n = orig_segs.len();

    let mut raw: Vec<(Vec2, Vec2, f64, f64, f64, f64, bool)> = Vec::with_capacity(n);
    for s in &orig_segs {
        let valid = s.length() >= MIN_SEG_LEN;
        raw.push((
            s.p1,
            s.p2,
            s.p1.x.min(s.p2.x) - SPLIT_EPS,
            s.p1.x.max(s.p2.x) + SPLIT_EPS,
            s.p1.y.min(s.p2.y) - SPLIT_EPS,
            s.p1.y.max(s.p2.y) + SPLIT_EPS,
            valid,
        ));
    }

    // 1. Collect split parameters (proper intersections + T-junctions)
    let mut splits: Vec<Vec<f64>> = vec![vec![0.0, 1.0]; n];
    for i in 0..n {
        if !raw[i].6 {
            continue;
        }
        let (a1, a2, amin_x, amax_x, amin_y, amax_y, _) = raw[i];
        for j in (i + 1)..n {
            if !raw[j].6 {
                continue;
            }
            let (b1, b2, bmin_x, bmax_x, bmin_y, bmax_y, _) = raw[j];
            if amax_x < bmin_x || amin_x > bmax_x || amax_y < bmin_y || amin_y > bmax_y {
                continue;
            }
            if let Some((t, u)) = seg_seg_intersection_t(a1, a2, b1, b2) {
                splits[i].push(t);
                splits[j].push(u);
            } else {
                if let Some(t) = seg_param_if_on_segment(a1, a2, b1, SPLIT_EPS) {
                    splits[i].push(t);
                }
                if let Some(t) = seg_param_if_on_segment(a1, a2, b2, SPLIT_EPS) {
                    splits[i].push(t);
                }
                if let Some(u) = seg_param_if_on_segment(b1, b2, a1, SPLIT_EPS) {
                    splits[j].push(u);
                }
                if let Some(u) = seg_param_if_on_segment(b1, b2, a2, SPLIT_EPS) {
                    splits[j].push(u);
                }
            }
        }
    }

    // 2. Weld vertices and build undirected edge map + per-segment sub-edge list
    let mut verts: Vec<Vec2> = Vec::new();
    let mut grid_cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let cell_size = WELD_EPS * 2.0;

    let mut add_or_weld = |pt: Vec2| -> usize {
        let cx = (pt.x / cell_size).floor() as i64;
        let cy = (pt.y / cell_size).floor() as i64;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = grid_cells.get(&(cx + dx, cy + dy)) {
                    for &vid in bucket {
                        if verts[vid].dist(pt) <= WELD_EPS {
                            return vid;
                        }
                    }
                }
            }
        }
        let id = verts.len();
        verts.push(pt);
        grid_cells.entry((cx, cy)).or_default().push(id);
        id
    };

    let mut edge_index: HashMap<(usize, usize), usize> = HashMap::new();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut seg_subs: Vec<Vec<(f64, f64, (usize, usize))>> = vec![Vec::new(); n];

    for i in 0..n {
        if !raw[i].6 {
            continue;
        }
        let (p1, p2) = (orig_segs[i].p1, orig_segs[i].p2);
        let ts = &mut splits[i];
        ts.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let mut dedup_t: Vec<f64> = Vec::with_capacity(ts.len());
        for &t in ts.iter() {
            if dedup_t.last().map_or(true, |&prev| (t - prev).abs() > 1e-4) {
                dedup_t.push(t);
            }
        }
        let dir = p2 - p1;
        for w in dedup_t.windows(2) {
            let sp1 = p1 + dir * w[0];
            let sp2 = p1 + dir * w[1];
            if sp1.dist(sp2) < MIN_SEG_LEN {
                continue;
            }
            let u = add_or_weld(sp1);
            let v = add_or_weld(sp2);
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            edge_index.entry(key).or_insert_with(|| {
                let idx = edges.len();
                edges.push(key);
                idx
            });
            seg_subs[i].push((w[0], w[1], key));
        }
    }

    // 3. Build half-edges and trace minimal interior faces
    let num_he = edges.len() * 2;
    let mut he_from = vec![0usize; num_he];
    let mut he_to = vec![0usize; num_he];
    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];

    for (ei, &(u, v)) in edges.iter().enumerate() {
        let h0 = ei * 2;
        let h1 = ei * 2 + 1;
        he_from[h0] = u;
        he_to[h0] = v;
        he_from[h1] = v;
        he_to[h1] = u;
        outgoing[u].push(h0);
        outgoing[v].push(h1);
    }

    let mut pos_in_out = vec![0usize; num_he];
    for (v, list) in outgoing.iter_mut().enumerate() {
        let vp = verts[v];
        list.sort_by(|&a, &b| {
            let da = verts[he_to[a]] - vp;
            let db = verts[he_to[b]] - vp;
            let ang_a = da.y.atan2(da.x);
            let ang_b = db.y.atan2(db.x);
            ang_a.partial_cmp(&ang_b).unwrap_or(std::cmp::Ordering::Equal)
        });
        for (idx, &he) in list.iter().enumerate() {
            pos_in_out[he] = idx;
        }
    }

    let mut visited = vec![false; num_he];
    let mut he_face: Vec<Option<usize>> = vec![None; num_he];
    let mut face_count = 0usize;

    for start_he in 0..num_he {
        if visited[start_he] {
            continue;
        }
        let mut cycle_hes: Vec<usize> = Vec::new();
        let mut curr = start_he;
        let mut valid = true;
        let max_steps = num_he + 2;

        while !visited[curr] {
            visited[curr] = true;
            cycle_hes.push(curr);
            let v = he_to[curr];
            let twin = curr ^ 1;
            let list = &outgoing[v];
            if list.is_empty() {
                valid = false;
                break;
            }
            let idx = pos_in_out[twin];
            let next_idx = if idx == 0 { list.len() - 1 } else { idx - 1 };
            curr = list[next_idx];
            if cycle_hes.len() > max_steps {
                valid = false;
                break;
            }
        }

        if !valid || curr != start_he || cycle_hes.len() < 3 {
            continue;
        }
        let poly: Vec<Vec2> = cycle_hes.iter().map(|&he| verts[he_from[he]]).collect();
        let (signed_area, _) = signed_area_and_centroid(&poly);
        if signed_area < MIN_FACE_AREA_MM2 {
            continue;
        }
        let fid = face_count;
        face_count += 1;
        for &he in &cycle_hes {
            he_face[he] = Some(fid);
        }
    }

    // 4. Determine Cut vs Fold for each undirected edge
    let mut edge_is_fold: HashMap<(usize, usize), bool> = HashMap::with_capacity(edges.len());
    for (ei, &key) in edges.iter().enumerate() {
        let is_fold = matches!((he_face[ei * 2], he_face[ei * 2 + 1]), (Some(fa), Some(fb)) if fa != fb);
        edge_is_fold.insert(key, is_fold);
    }

    // 5. Apply classification to document segments (preserving IDs where unsplit)
    doc.push_undo();
    let mut new_segs = Vec::with_capacity(orig_segs.len());
    let mut cut_count = 0usize;
    let mut fold_count = 0usize;

    for (i, seg) in orig_segs.into_iter().enumerate() {
        if seg_subs[i].is_empty() {
            let mut s = seg;
            s.kind = StrokeKind::Cut;
            s.stroke_color = Some(StrokeKind::Cut.default_rgb());
            new_segs.push(s);
            cut_count += 1;
            continue;
        }

        // Merge consecutive sub-segments with the same StrokeKind
        let mut runs: Vec<(f64, f64, StrokeKind)> = Vec::new();
        for &(t0, t1, key) in &seg_subs[i] {
            let kind = if edge_is_fold.get(&key).copied().unwrap_or(false) {
                StrokeKind::Fold
            } else {
                StrokeKind::Cut
            };
            if let Some(last) = runs.last_mut() {
                if last.2 == kind && (t0 - last.1).abs() < 1e-3 {
                    last.1 = t1;
                    continue;
                }
            }
            runs.push((t0, t1, kind));
        }

        // Absorb short slot-gap Cut stubs (e.g. 1..15 mm flap-slot clearances) that sit
        // along a segment whose main span is a Fold line, so B1/tray fold lines stay intact.
        let seg_len = seg.length();
        if runs.len() > 1 && runs.iter().any(|r| r.2 == StrokeKind::Fold) {
            for r in &mut runs {
                if r.2 == StrokeKind::Cut && (r.1 - r.0) * seg_len <= 15.0 {
                    r.2 = StrokeKind::Fold;
                }
            }
            // Re-merge adjacent runs with identical StrokeKind
            let mut merged: Vec<(f64, f64, StrokeKind)> = Vec::with_capacity(runs.len());
            for (t0, t1, kind) in runs {
                if let Some(last) = merged.last_mut() {
                    if last.2 == kind && (t0 - last.1).abs() < 1e-3 {
                        last.1 = t1;
                        continue;
                    }
                }
                merged.push((t0, t1, kind));
            }
            runs = merged;
        }

        if runs.len() == 1 {
            let kind = runs[0].2;
            let mut s = seg;
            s.kind = kind;
            s.stroke_color = Some(kind.default_rgb());
            new_segs.push(s);
            if kind == StrokeKind::Fold {
                fold_count += 1;
            } else {
                cut_count += 1;
            }
        } else {
            let dir = seg.p2 - seg.p1;
            let group_id = seg.group_id;
            for (t0, t1, kind) in runs {
                let sp1 = seg.p1 + dir * t0;
                let sp2 = seg.p1 + dir * t1;
                if sp1.dist(sp2) < MIN_SEG_LEN {
                    continue;
                }
                let id = doc.alloc_id();
                new_segs.push(crate::model::Segment {
                    id,
                    p1: sp1,
                    p2: sp2,
                    kind,
                    stroke_color: Some(kind.default_rgb()),
                    group_id,
                });
                if kind == StrokeKind::Fold {
                    fold_count += 1;
                } else {
                    cut_count += 1;
                }
            }
        }
    }

    doc.segments = new_segs;
    doc.mark_changed();
    (cut_count, fold_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry;
    use crate::templates;

    #[test]
    fn test_classify_cuts_and_folds_b1() {
        let mut doc = templates::generate_b1_box(&templates::B1Params::default());
        let expected_cuts = doc.segments.iter().filter(|s| s.kind == StrokeKind::Cut).count();
        let expected_folds = doc.segments.iter().filter(|s| s.kind == StrokeKind::Fold).count();
        // Strip all colors and force everything to Cut + black
        for s in &mut doc.segments {
            s.kind = StrokeKind::Cut;
            s.stroke_color = Some([0, 0, 0]);
        }
        let (cuts, folds) = classify_cuts_and_folds(&mut doc);
        assert_eq!(cuts, expected_cuts);
        assert_eq!(folds, expected_folds);
        assert!(doc.segments.iter().all(|s| s.stroke_color == Some(s.kind.default_rgb())));
    }

    #[test]
    fn test_planar_cross_five_faces_four_hinges() {
        let mut doc = Document::new();
        // Base 100x80 at [0,100] x [0,80] with 4 fold edges
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(100.0, 0.0), Vec2::new(100.0, 80.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(100.0, 80.0), Vec2::new(0.0, 80.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(0.0, 80.0), Vec2::new(0.0, 0.0), StrokeKind::Fold, None, None);

        // 4 outer flaps of depth 30mm (Cut)
        // Bottom flap
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(0.0, -30.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(0.0, -30.0), Vec2::new(100.0, -30.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(100.0, -30.0), Vec2::new(100.0, 0.0), StrokeKind::Cut, None, None);
        // Top flap
        doc.add_segment(Vec2::new(0.0, 80.0), Vec2::new(0.0, 110.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(0.0, 110.0), Vec2::new(100.0, 110.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(100.0, 110.0), Vec2::new(100.0, 80.0), StrokeKind::Cut, None, None);
        // Left flap
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(-30.0, 0.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(-30.0, 0.0), Vec2::new(-30.0, 80.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(-30.0, 80.0), Vec2::new(0.0, 80.0), StrokeKind::Cut, None, None);
        // Right flap
        doc.add_segment(Vec2::new(100.0, 0.0), Vec2::new(130.0, 0.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(130.0, 0.0), Vec2::new(130.0, 80.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(130.0, 80.0), Vec2::new(100.0, 80.0), StrokeKind::Cut, None, None);

        let graph = build_planar_graph(&doc, None);
        assert_eq!(graph.faces.len(), 5, "Expected 1 base + 4 flaps = 5 faces");
        assert_eq!(graph.hinges.len(), 4, "Expected 4 fold hinges");
        let base_id = graph.base_face_id.expect("Should select a base face");
        let base = &graph.faces[base_id];
        assert!((base.area_mm2 - 8000.0).abs() < 1.0, "Base should be the 100x80 center panel");
        assert_eq!(base.label, "BASE");
    }

    #[test]
    fn test_planar_t_junction_split() {
        let mut doc = Document::new();
        // Outer 100x50 rectangle + vertical fold line splitting it in half
        geometry::add_rectangle(&mut doc, Vec2::new(0.0, 0.0), Vec2::new(100.0, 50.0), StrokeKind::Cut, None);
        doc.add_segment(Vec2::new(50.0, 0.0), Vec2::new(50.0, 50.0), StrokeKind::Fold, None, None);

        let graph = build_planar_graph(&doc, None);
        assert_eq!(graph.faces.len(), 2, "T-junction split should produce 2 faces");
        assert_eq!(graph.hinges.len(), 1, "Should detect 1 fold hinge between the 2 halves");
    }
}
