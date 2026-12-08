use std::collections::{HashMap, HashSet};

use rstar::{PointDistance, RTree, RTreeObject, AABB};

use crate::geometry::{detect_circles, dist_point_to_segment, line_line_intersection, segment_intersects_box};
use crate::model::{Document, Guide, Vec2};

#[derive(Debug, Clone, Copy)]
pub struct IndexedSegment {
    pub id: u64,
    pub index: usize,
    pub p1: Vec2,
    pub p2: Vec2,
}

impl RTreeObject for IndexedSegment {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        let min_x = self.p1.x.min(self.p2.x);
        let min_y = self.p1.y.min(self.p2.y);
        let max_x = self.p1.x.max(self.p2.x);
        let max_y = self.p1.y.max(self.p2.y);
        AABB::from_corners([min_x, min_y], [max_x, max_y])
    }
}

impl PointDistance for IndexedSegment {
    fn distance_2(&self, point: &[f64; 2]) -> f64 {
        let d = dist_point_to_segment(Vec2::new(point[0], point[1]), self.p1, self.p2);
        d * d
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapKind {
    Endpoint,
    Midpoint,
    Intersection,
    Center,
    Edge,
    Guide,
    SmartGuide,
}

#[derive(Debug, Clone, Copy)]
pub struct SnapResult {
    pub point: Vec2,
    pub kind: Option<SnapKind>,
}

/// Active Adobe Illustrator-style Smart Guides for the current cursor position.
#[derive(Debug, Clone, Copy, Default)]
pub struct SmartGuidesResult {
    /// Virtual circle center hovered/snapped: `(center_mm, radius_mm)`.
    pub circle_center: Option<(Vec2, f64)>,
    /// Vertical smart guide (aligned X): `(x_mm, anchor_point)`.
    pub v_guide: Option<(f64, Vec2)>,
    /// Horizontal smart guide (aligned Y): `(y_mm, anchor_point)`.
    pub h_guide: Option<(f64, Vec2)>,
}

impl SmartGuidesResult {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.circle_center.is_some() || self.v_guide.is_some() || self.h_guide.is_some()
    }
}

pub struct SpatialIndex {
    revision: u64,
    tree: RTree<IndexedSegment>,
    circle_centers: Vec<(Vec2, f64)>,
    smart_anchors: Vec<Vec2>,
}

impl Default for SpatialIndex {
    fn default() -> Self {
        Self {
            revision: 0,
            tree: RTree::new(),
            circle_centers: Vec::new(),
            smart_anchors: Vec::new(),
        }
    }
}

impl SpatialIndex {
    pub fn ensure_fresh(&mut self, doc: &Document) {
        if self.revision == doc.revision {
            return;
        }
        let entries: Vec<IndexedSegment> = doc
            .segments
            .iter()
            .enumerate()
            .map(|(index, s)| IndexedSegment {
                id: s.id,
                index,
                p1: s.p1,
                p2: s.p2,
            })
            .collect();
        self.tree = RTree::bulk_load(entries);

        // Rebuild cached virtual circle centers & Illustrator-style smart guide anchors
        let circles = detect_circles(doc);
        self.circle_centers.clear();
        let mut circle_seg_ids: HashSet<u64> = HashSet::new();
        for c in &circles {
            self.circle_centers.push((c.center, c.radius));
            for &sid in &c.seg_ids {
                circle_seg_ids.insert(sid);
            }
        }

        let mut raw_anchors: Vec<Vec2> = Vec::new();
        // 1. Circle centers + 4 cardinal quadrant points (top, bottom, left, right)
        for &(center, r) in &self.circle_centers {
            raw_anchors.push(center);
            raw_anchors.push(Vec2::new(center.x - r, center.y));
            raw_anchors.push(Vec2::new(center.x + r, center.y));
            raw_anchors.push(Vec2::new(center.x, center.y - r));
            raw_anchors.push(Vec2::new(center.x, center.y + r));
        }
        // 2. Non-circle segment endpoints + group bounding-box centers
        let mut group_bounds: HashMap<u64, (f64, f64, f64, f64)> = HashMap::new();
        for s in &doc.segments {
            if circle_seg_ids.contains(&s.id) {
                continue;
            }
            raw_anchors.push(s.p1);
            raw_anchors.push(s.p2);
            if let Some(gid) = s.group_id {
                let b = group_bounds
                    .entry(gid)
                    .or_insert((f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY));
                b.0 = b.0.min(s.p1.x).min(s.p2.x);
                b.1 = b.1.max(s.p1.x).max(s.p2.x);
                b.2 = b.2.min(s.p1.y).min(s.p2.y);
                b.3 = b.3.max(s.p1.y).max(s.p2.y);
            }
        }
        for (_, (min_x, max_x, min_y, max_y)) in group_bounds {
            if min_x.is_finite() {
                raw_anchors.push(Vec2::new(0.5 * (min_x + max_x), 0.5 * (min_y + max_y)));
            }
        }
        for bp in &doc.bezier_paths {
            for n in &bp.nodes {
                raw_anchors.push(n.anchor);
            }
        }

        // Deduplicate anchors on a 0.2 mm grid so smart-guide scanning stays ultra-fast
        let mut seen: HashSet<(i64, i64)> = HashSet::with_capacity(raw_anchors.len());
        self.smart_anchors.clear();
        for pt in raw_anchors {
            if !pt.x.is_finite() || !pt.y.is_finite() {
                continue;
            }
            let key = ((pt.x * 5.0).round() as i64, (pt.y * 5.0).round() as i64);
            if seen.insert(key) {
                self.smart_anchors.push(pt);
            }
        }

        self.revision = doc.revision;
    }

    /// O(log N) nearest segment lookup within `max_dist` (in world mm).
    pub fn nearest_segment(&mut self, doc: &Document, pt: Vec2, max_dist: f64) -> Option<u64> {
        self.nearest_segment_with_dist(doc, pt, max_dist).map(|(id, _)| id)
    }

    /// O(log N) nearest segment lookup returning `(id, distance_mm)`.
    pub fn nearest_segment_with_dist(&mut self, doc: &Document, pt: Vec2, max_dist: f64) -> Option<(u64, f64)> {
        self.ensure_fresh(doc);
        let nearest = self.tree.nearest_neighbor(&[pt.x, pt.y])?;
        let d = dist_point_to_segment(pt, nearest.p1, nearest.p2);
        if d <= max_dist {
            Some((nearest.id, d))
        } else {
            None
        }
    }

    /// Guide hit-test within `max_dist`.
    pub fn nearest_guide<'a>(&self, doc: &'a Document, pt: Vec2, max_dist: f64) -> Option<&'a Guide> {
        self.nearest_guide_with_dist(doc, pt, max_dist).map(|(g, _)| g)
    }

    /// Guide hit-test returning `(guide, distance_mm)`.
    pub fn nearest_guide_with_dist<'a>(&self, doc: &'a Document, pt: Vec2, max_dist: f64) -> Option<(&'a Guide, f64)> {
        let mut best_d = max_dist;
        let mut best = None;
        for g in &doc.guides {
            let (p0, v) = g.line_def();
            let d = (pt.sub(p0).cross(v)).abs();
            if d < best_d {
                best_d = d;
                best = Some(g);
            }
        }
        best.map(|g| (g, best_d))
    }

    /// Returns all guide IDs whose infinite line crosses the AABB `[min, max]`.
    pub fn guides_in_box(&self, doc: &Document, min: Vec2, max: Vec2) -> Vec<u64> {
        let corners = [
            Vec2::new(min.x, min.y),
            Vec2::new(max.x, min.y),
            Vec2::new(max.x, max.y),
            Vec2::new(min.x, max.y),
        ];
        let mut out = Vec::new();
        for g in &doc.guides {
            let (p0, v) = g.line_def();
            let mut has_pos = false;
            let mut has_neg = false;
            for c in corners {
                let s = c.sub(p0).cross(v);
                if s >= -1e-6 {
                    has_pos = true;
                }
                if s <= 1e-6 {
                    has_neg = true;
                }
            }
            if has_pos && has_neg {
                out.push(g.id);
            }
        }
        out
    }

    /// O(log N + K) box-crossing selection using the R-Tree.
    pub fn segments_in_box(&mut self, doc: &Document, min: Vec2, max: Vec2) -> Vec<u64> {
        self.ensure_fresh(doc);
        let env = AABB::from_corners([min.x, min.y], [max.x, max.y]);
        self.tree
            .locate_in_envelope_intersecting(&env)
            .filter(|item| segment_intersects_box(item.p1, item.p2, min, max))
            .map(|item| item.id)
            .collect()
    }

    /// O(log N) magnetic snap: Endpoints > Midpoints > Guide Intersections > Edges > Guides.
    pub fn snap(&mut self, doc: &Document, pt: Vec2, tol: f64) -> SnapResult {
        self.ensure_fresh(doc);
        let search_env = AABB::from_corners([pt.x - tol, pt.y - tol], [pt.x + tol, pt.y + tol]);
        let candidates: Vec<&IndexedSegment> = self
            .tree
            .locate_in_envelope_intersecting(&search_env)
            .collect();

        // 1. Endpoints (highest priority)
        let mut best_d = tol;
        let mut best_pt = pt;
        let mut best_kind: Option<SnapKind> = None;

        for seg in &candidates {
            for ep in [seg.p1, seg.p2] {
                let d = pt.dist(ep);
                if d < best_d {
                    best_d = d;
                    best_pt = ep;
                    best_kind = Some(SnapKind::Endpoint);
                }
            }
        }
        for bp in &doc.bezier_paths {
            for n in &bp.nodes {
                let d = pt.dist(n.anchor);
                if d < best_d {
                    best_d = d;
                    best_pt = n.anchor;
                    best_kind = Some(SnapKind::Endpoint);
                }
            }
        }
        if best_kind.is_some() {
            return SnapResult {
                point: best_pt,
                kind: best_kind,
            };
        }

        // 2. Segment-segment, segment-guide, and guide-guide intersections
        {
            let mut int_best = tol;
            // Segment-segment intersections among nearby candidates
            for i in 0..candidates.len() {
                let a = candidates[i];
                let a_min_x = a.p1.x.min(a.p2.x) - 1e-5;
                let a_max_x = a.p1.x.max(a.p2.x) + 1e-5;
                let a_min_y = a.p1.y.min(a.p2.y) - 1e-5;
                let a_max_y = a.p1.y.max(a.p2.y) + 1e-5;
                let va = a.p2.sub(a.p1);
                for j in (i + 1)..candidates.len() {
                    let b = candidates[j];
                    let b_min_x = b.p1.x.min(b.p2.x);
                    let b_max_x = b.p1.x.max(b.p2.x);
                    let b_min_y = b.p1.y.min(b.p2.y);
                    let b_max_y = b.p1.y.max(b.p2.y);
                    if a_max_x < b_min_x || b_max_x < a_min_x || a_max_y < b_min_y || b_max_y < a_min_y {
                        continue;
                    }
                    let vb = b.p2.sub(b.p1);
                    if let Some((t, u, ip)) = line_line_intersection(a.p1, va, b.p1, vb) {
                        if (-1e-6..=1.0 + 1e-6).contains(&t) && (-1e-6..=1.0 + 1e-6).contains(&u) {
                            let d = pt.dist(ip);
                            if d < int_best {
                                int_best = d;
                                best_pt = ip;
                                best_kind = Some(SnapKind::Intersection);
                            }
                        }
                    }
                }
            }
            // Segment-guide intersections
            for a in &candidates {
                let va = a.p2.sub(a.p1);
                for g in &doc.guides {
                    let (gp, gv) = g.line_def();
                    if let Some((t, _, ip)) = line_line_intersection(a.p1, va, gp, gv) {
                        if (-1e-6..=1.0 + 1e-6).contains(&t) {
                            let d = pt.dist(ip);
                            if d < int_best {
                                int_best = d;
                                best_pt = ip;
                                best_kind = Some(SnapKind::Intersection);
                            }
                        }
                    }
                }
            }
            // Guide-guide intersections
            if doc.guides.len() >= 2 {
                for i in 0..doc.guides.len() {
                    let (p1, v1) = doc.guides[i].line_def();
                    for j in (i + 1)..doc.guides.len() {
                        let (p2, v2) = doc.guides[j].line_def();
                        if let Some((_, _, ip)) = line_line_intersection(p1, v1, p2, v2) {
                            let d = pt.dist(ip);
                            if d < int_best {
                                int_best = d;
                                best_pt = ip;
                                best_kind = Some(SnapKind::Intersection);
                            }
                        }
                    }
                }
            }
            if best_kind.is_some() {
                return SnapResult {
                    point: best_pt,
                    kind: best_kind,
                };
            }
        }

        // 2.5. Virtual circle centers (Illustrator Smart Guides: hover center of any circle)
        {
            let mut center_best = tol * 1.15;
            for &(center, _radius) in &self.circle_centers {
                let d = pt.dist(center);
                if d < center_best {
                    center_best = d;
                    best_pt = center;
                    best_kind = Some(SnapKind::Center);
                }
            }
            if best_kind.is_some() {
                return SnapResult {
                    point: best_pt,
                    kind: best_kind,
                };
            }
        }

        // 3. Midpoints
        let mut mid_best = tol * 0.85;
        for seg in &candidates {
            let mid = seg.p1.mid(seg.p2);
            let d = pt.dist(mid);
            if d < mid_best {
                mid_best = d;
                best_pt = mid;
                best_kind = Some(SnapKind::Midpoint);
            }
        }
        if best_kind.is_some() {
            return SnapResult {
                point: best_pt,
                kind: best_kind,
            };
        }

        // 4. Perpendicular projection on segment edges
        let mut edge_best = tol;
        for seg in &candidates {
            let v = seg.p2.sub(seg.p1);
            let l2 = v.len_sq();
            if l2 < 1e-8 {
                continue;
            }
            let t = pt.sub(seg.p1).dot(v) / l2;
            if (0.02..=0.98).contains(&t) {
                let proj = seg.p1.add(v.scale(t));
                let d = pt.dist(proj);
                if d < edge_best {
                    edge_best = d;
                    best_pt = proj;
                    best_kind = Some(SnapKind::Edge);
                }
            }
        }
        if best_kind.is_some() {
            return SnapResult {
                point: best_pt,
                kind: best_kind,
            };
        }

        // 5. Infinite guides
        let mut guide_best = tol;
        for g in &doc.guides {
            let (p0, v) = g.line_def();
            let rel = pt.sub(p0);
            let d = rel.cross(v).abs();
            if d < guide_best {
                guide_best = d;
                let t = rel.dot(v);
                best_pt = p0.add(v.scale(t));
                best_kind = Some(SnapKind::Guide);
            }
        }

        SnapResult {
            point: best_pt,
            kind: best_kind,
        }
    }

    /// Evaluates Adobe Illustrator-style Smart Guides for `pt`:
    /// - Detects virtual circle centers (`circle_center`).
    /// - Detects vertical (X) and horizontal (Y) alignment with other figures/anchors in the document.
    /// - If `base_snap.kind` is `None`, snaps `x` and/or `y` to the triggered smart guide axis.
    pub fn eval_smart_guides(
        &mut self,
        doc: &Document,
        mut snap: SnapResult,
        tol: f64,
    ) -> (SnapResult, SmartGuidesResult) {
        self.ensure_fresh(doc);
        let mut sg = SmartGuidesResult::default();
        let pt = snap.point;

        // 1. Check virtual circle center highlight
        let mut best_cd = tol * 1.25;
        for &(center, r) in &self.circle_centers {
            let d = pt.dist(center);
            if d < best_cd {
                best_cd = d;
                sg.circle_center = Some((center, r));
            }
        }

        // 2. Check X and Y axis alignment with other elements in the document
        let align_tol = (tol * 0.85).max(0.20);
        let min_sep = (tol * 0.85).max(0.5);
        let mut best_dx = align_tol;
        let mut best_dy = align_tol;
        let mut best_vx_dist = f64::INFINITY;
        let mut best_hy_dist = f64::INFINITY;

        for &anchor in &self.smart_anchors {
            let sep = pt.dist(anchor);
            if sep < min_sep {
                continue;
            }
            let dx = (pt.x - anchor.x).abs();
            if dx < best_dx || ((dx - best_dx).abs() < 1e-4 && sep < best_vx_dist) {
                if dx < best_dx - 1e-4 || sep < best_vx_dist {
                    best_dx = dx;
                    best_vx_dist = sep;
                    sg.v_guide = Some((anchor.x, anchor));
                }
            }
            let dy = (pt.y - anchor.y).abs();
            if dy < best_dy || ((dy - best_dy).abs() < 1e-4 && sep < best_hy_dist) {
                if dy < best_dy - 1e-4 || sep < best_hy_dist {
                    best_dy = dy;
                    best_hy_dist = sep;
                    sg.h_guide = Some((anchor.y, anchor));
                }
            }
        }

        // 3. Magnetic Illustrator-style snapping to triggered Smart Guides:
        //    - Free cursor (`None`): snaps to virtual circle center, or to X/Y smart guide lines (and their intersection).
        //    - Sliding along a segment (`OnSegment`): also snaps to an intersecting perpendicular smart guide!
        if snap.kind.is_none() {
            if let Some((center, _)) = sg.circle_center {
                if pt.dist(center) <= tol * 1.1 {
                    snap.point = center;
                    snap.kind = Some(SnapKind::Center);
                    return (snap, sg);
                }
            }
            let mut snapped = false;
            if let Some((gx, _)) = sg.v_guide {
                snap.point.x = gx;
                snapped = true;
            }
            if let Some((gy, _)) = sg.h_guide {
                snap.point.y = gy;
                snapped = true;
            }
            if snapped {
                snap.kind = Some(SnapKind::SmartGuide);
            }
        } else if matches!(snap.kind, Some(SnapKind::Edge | SnapKind::Guide)) {
            if let Some((gx, _)) = sg.v_guide {
                if (snap.point.x - gx).abs() <= align_tol {
                    snap.point.x = gx;
                    snap.kind = Some(SnapKind::SmartGuide);
                }
            }
            if let Some((gy, _)) = sg.h_guide {
                if (snap.point.y - gy).abs() <= align_tol {
                    snap.point.y = gy;
                    snap.kind = Some(SnapKind::SmartGuide);
                }
            }
        }

        (snap, sg)
    }

    /// Finds the exact nearest discrete point to `pt` across the entire document:
    /// segment endpoints, Bezier anchors, segment-segment intersections,
    /// segment-guide intersections, and guide-guide intersections.
    pub fn nearest_reference_point(&mut self, doc: &Document, pt: Vec2) -> Option<(Vec2, SnapKind)> {
        self.ensure_fresh(doc);
        let mut best_d = f64::INFINITY;
        let mut best_pt = pt;
        let mut best_kind: Option<SnapKind> = None;

        // 1. All segment endpoints
        for seg in &doc.segments {
            for ep in [seg.p1, seg.p2] {
                let d = pt.dist(ep);
                if d < best_d {
                    best_d = d;
                    best_pt = ep;
                    best_kind = Some(SnapKind::Endpoint);
                }
            }
        }

        // 2. All Bezier anchors
        for bp in &doc.bezier_paths {
            for n in &bp.nodes {
                let d = pt.dist(n.anchor);
                if d < best_d {
                    best_d = d;
                    best_pt = n.anchor;
                    best_kind = Some(SnapKind::Endpoint);
                }
            }
        }

        // 3. Guide-guide intersections
        if doc.guides.len() >= 2 {
            for i in 0..doc.guides.len() {
                let (p1, v1) = doc.guides[i].line_def();
                for j in (i + 1)..doc.guides.len() {
                    let (p2, v2) = doc.guides[j].line_def();
                    if let Some((_, _, ip)) = line_line_intersection(p1, v1, p2, v2) {
                        let d = pt.dist(ip);
                        if d < best_d {
                            best_d = d;
                            best_pt = ip;
                            best_kind = Some(SnapKind::Intersection);
                        }
                    }
                }
            }
        }

        // 4. Segment-guide intersections
        if !doc.guides.is_empty() {
            for seg in &doc.segments {
                let va = seg.p2.sub(seg.p1);
                for g in &doc.guides {
                    let (gp, gv) = g.line_def();
                    if let Some((t, _, ip)) = line_line_intersection(seg.p1, va, gp, gv) {
                        if (-1e-6..=1.0 + 1e-6).contains(&t) {
                            let d = pt.dist(ip);
                            if d < best_d {
                                best_d = d;
                                best_pt = ip;
                                best_kind = Some(SnapKind::Intersection);
                            }
                        }
                    }
                }
            }
        }

        // 5. Segment-segment intersections: any intersection strictly closer than `best_d`
        // must lie inside the AABB [pt - best_d, pt + best_d], so both segments must intersect it.
        let candidates: Vec<&IndexedSegment> = if best_d.is_finite() {
            let env = AABB::from_corners([pt.x - best_d, pt.y - best_d], [pt.x + best_d, pt.y + best_d]);
            self.tree.locate_in_envelope_intersecting(&env).collect()
        } else {
            self.tree.iter().collect()
        };

        for i in 0..candidates.len() {
            let a = candidates[i];
            let a_min_x = a.p1.x.min(a.p2.x) - 1e-5;
            let a_max_x = a.p1.x.max(a.p2.x) + 1e-5;
            let a_min_y = a.p1.y.min(a.p2.y) - 1e-5;
            let a_max_y = a.p1.y.max(a.p2.y) + 1e-5;
            let va = a.p2.sub(a.p1);
            for j in (i + 1)..candidates.len() {
                let b = candidates[j];
                let b_min_x = b.p1.x.min(b.p2.x);
                let b_max_x = b.p1.x.max(b.p2.x);
                let b_min_y = b.p1.y.min(b.p2.y);
                let b_max_y = b.p1.y.max(b.p2.y);
                if a_max_x < b_min_x || b_max_x < a_min_x || a_max_y < b_min_y || b_max_y < a_min_y {
                    continue;
                }
                let vb = b.p2.sub(b.p1);
                if let Some((t, u, ip)) = line_line_intersection(a.p1, va, b.p1, vb) {
                    if (-1e-6..=1.0 + 1e-6).contains(&t) && (-1e-6..=1.0 + 1e-6).contains(&u) {
                        let d = pt.dist(ip);
                        if d < best_d {
                            best_d = d;
                            best_pt = ip;
                            best_kind = Some(SnapKind::Intersection);
                        }
                    }
                }
            }
        }

        best_kind.map(|k| (best_pt, k))
    }
}
