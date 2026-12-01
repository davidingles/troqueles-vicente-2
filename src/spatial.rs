use rstar::{PointDistance, RTree, RTreeObject, AABB};

use crate::geometry::{dist_point_to_segment, line_line_intersection, segment_intersects_box};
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
    Edge,
    Guide,
}

#[derive(Debug, Clone, Copy)]
pub struct SnapResult {
    pub point: Vec2,
    pub kind: Option<SnapKind>,
}

pub struct SpatialIndex {
    revision: u64,
    tree: RTree<IndexedSegment>,
}

impl Default for SpatialIndex {
    fn default() -> Self {
        Self {
            revision: 0,
            tree: RTree::new(),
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

        // 2. Midpoints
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

        // 3. Guide intersections
        if doc.guides.len() >= 2 {
            let mut int_best = tol;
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
            if best_kind.is_some() {
                return SnapResult {
                    point: best_pt,
                    kind: best_kind,
                };
            }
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
}
