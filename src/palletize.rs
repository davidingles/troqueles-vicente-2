use crate::model::{Document, RegionFill, StrokeKind, TextItem, Vec2};

/// Distinct CAD colors for palletization geometry so `planar::is_pallet_segment`
/// excludes pallets cleanly from dieline face detection, 3D folding, and auto-cotas.
pub const PALLET_WOOD_RGB: [u8; 3] = [0xc2, 0x8b, 0x4e];   // #c28b4e Marco exterior del palé (madera)
pub const PALLET_SLAT_RGB: [u8; 3] = [0x9a, 0x6b, 0x38];   // #9a6b38 Tablas interiores vista cenital
pub const PALLET_BOX_0_RGB: [u8; 3] = [0x06, 0xb6, 0xd4];  // #06b6d4 Cajas/estuches a 0°
pub const PALLET_BOX_90_RGB: [u8; 3] = [0xf5, 0x9e, 0x0b]; // #f59e0b Cajas/estuches giradas 90°
pub const PALLET_SAMPLE_RGB: [u8; 3] = [0x38, 0xbd, 0xf8]; // #38bdf8 Rectángulo de referencia (Ancho × Largo)

const EPS: f64 = 1e-4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PalletKind {
    American, // 1200 × 1000 mm (ISO / Universal)
    European, // 1200 × 800 mm (EUR / EPAL)
}

impl PalletKind {
    pub fn label(self) -> &'static str {
        match self {
            PalletKind::American => "Palé Americano",
            PalletKind::European => "Palé Europeo",
        }
    }

    /// Top-down (vista en planta) dimensions `(width_mm, depth_mm)`.
    pub fn dimensions_mm(self) -> (f64, f64) {
        match self {
            PalletKind::American => (1200.0, 1000.0),
            PalletKind::European => (1200.0, 800.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacedBox {
    /// Bottom-left X relative to pallet origin (0..pallet_w)
    pub x: f64,
    /// Bottom-left Y relative to pallet origin (0..pallet_l)
    pub y: f64,
    /// Extent along pallet X
    pub w: f64,
    /// Extent along pallet Y
    pub h: f64,
    /// `false` = original (box_w × box_l), `true` = rotated 90° (box_l × box_w)
    pub rotated: bool,
}

#[derive(Debug, Clone)]
pub struct PalletSolution {
    pub kind: PalletKind,
    pub pallet_w: f64,
    pub pallet_l: f64,
    pub box_w: f64,
    pub box_l: f64,
    pub boxes: Vec<PlacedBox>,
    pub count_0: usize,
    pub count_90: usize,
    pub utilization_pct: f64,
}

/// Result of writing the pallet layout onto the 2D CAD document.
#[derive(Debug, Clone)]
pub struct PalletDrawResult {
    pub pallet_group_id: u64,
    pub sample_group_id: u64,
    pub fill_ids: Vec<u64>,
    pub text_ids: Vec<u64>,
    pub solution: PalletSolution,
}

#[inline]
fn fit_count(avail: f64, unit: f64) -> usize {
    if avail + EPS < unit || unit <= 1e-6 {
        0
    } else {
        ((avail + EPS) / unit).floor() as usize
    }
}

fn fill_grid(
    out: &mut Vec<PlacedBox>,
    x0: f64,
    y0: f64,
    rw: f64,
    rl: f64,
    w: f64,
    h: f64,
    rotated: bool,
) {
    let nx = fit_count(rw, w);
    let ny = fit_count(rl, h);
    for ix in 0..nx {
        for iy in 0..ny {
            out.push(PlacedBox {
                x: x0 + (ix as f64) * w,
                y: y0 + (iy as f64) * h,
                w,
                h,
                rotated,
            });
        }
    }
}

#[inline]
fn best_pure_count(rw: f64, rl: f64, bw: f64, bl: f64) -> (usize, bool) {
    let c0 = fit_count(rw, bw) * fit_count(rl, bl);
    let c90 = fit_count(rw, bl) * fit_count(rl, bw);
    if c90 > c0 {
        (c90, true)
    } else {
        (c0, false)
    }
}

fn fill_best_pure(out: &mut Vec<PlacedBox>, x0: f64, y0: f64, rw: f64, rl: f64, bw: f64, bl: f64) {
    let (cnt, rot) = best_pure_count(rw, rl, bw, bl);
    if cnt == 0 {
        return;
    }
    let (w, h) = if rot { (bl, bw) } else { (bw, bl) };
    fill_grid(out, x0, y0, rw, rl, w, h, rot);
}

#[derive(Debug, Clone, Copy)]
enum TwoZoneChoice {
    Pure { rotated: bool },
    HSplit { rows_a: usize, a_rotated: bool },
    VSplit { cols_a: usize, a_rotated: bool },
}

/// Fast zero-allocation solver for the best 1-zone or 2-zone split inside `rw × rl`.
/// Returns `(total_count, is_pure, choice)`.
fn best_2zone_plan(rw: f64, rl: f64, bw: f64, bl: f64) -> (usize, bool, TwoZoneChoice) {
    let (pure_c, pure_rot) = best_pure_count(rw, rl, bw, bl);
    let mut best_c = pure_c;
    let mut best_pure = true;
    let mut best_choice = TwoZoneChoice::Pure { rotated: pure_rot };

    let mut consider = |c: usize, is_pure: bool, choice: TwoZoneChoice| {
        if c > best_c || (c == best_c && is_pure && !best_pure) {
            best_c = c;
            best_pure = is_pure;
            best_choice = choice;
        }
    };

    // Horizontal splits: bottom strip of `k` rows in orientation A, top remainder in best pure
    for a_rot in [false, true] {
        let (wa, ha) = if a_rot { (bl, bw) } else { (bw, bl) };
        let nx_a = fit_count(rw, wa);
        let max_ny_a = fit_count(rl, ha);
        if nx_a == 0 || max_ny_a == 0 {
            continue;
        }
        for k in 1..max_ny_a {
            let used_h = (k as f64) * ha;
            let (top_c, top_rot) = best_pure_count(rw, rl - used_h, bw, bl);
            let tot = k * nx_a + top_c;
            consider(
                tot,
                top_c == 0 || top_rot == a_rot,
                TwoZoneChoice::HSplit {
                    rows_a: k,
                    a_rotated: a_rot,
                },
            );
        }
    }

    // Vertical splits: left strip of `k` cols in orientation A, right remainder in best pure
    for a_rot in [false, true] {
        let (wa, ha) = if a_rot { (bl, bw) } else { (bw, bl) };
        let ny_a = fit_count(rl, ha);
        let max_nx_a = fit_count(rw, wa);
        if ny_a == 0 || max_nx_a == 0 {
            continue;
        }
        for k in 1..max_nx_a {
            let used_w = (k as f64) * wa;
            let (right_c, right_rot) = best_pure_count(rw - used_w, rl, bw, bl);
            let tot = k * ny_a + right_c;
            consider(
                tot,
                right_c == 0 || right_rot == a_rot,
                TwoZoneChoice::VSplit {
                    cols_a: k,
                    a_rotated: a_rot,
                },
            );
        }
    }

    (best_c, best_pure, best_choice)
}

fn materialize_2zone(
    out: &mut Vec<PlacedBox>,
    x0: f64,
    y0: f64,
    rw: f64,
    rl: f64,
    bw: f64,
    bl: f64,
    choice: TwoZoneChoice,
) {
    match choice {
        TwoZoneChoice::Pure { rotated } => {
            let (w, h) = if rotated { (bl, bw) } else { (bw, bl) };
            fill_grid(out, x0, y0, rw, rl, w, h, rotated);
        }
        TwoZoneChoice::HSplit { rows_a, a_rotated } => {
            let (wa, ha) = if a_rotated { (bl, bw) } else { (bw, bl) };
            let used_h = (rows_a as f64) * ha;
            fill_grid(out, x0, y0, rw, used_h, wa, ha, a_rotated);
            fill_best_pure(out, x0, y0 + used_h, rw, rl - used_h, bw, bl);
        }
        TwoZoneChoice::VSplit { cols_a, a_rotated } => {
            let (wa, ha) = if a_rotated { (bl, bw) } else { (bw, bl) };
            let used_w = (cols_a as f64) * wa;
            fill_grid(out, x0, y0, used_w, rl, wa, ha, a_rotated);
            fill_best_pure(out, x0 + used_w, y0, rw - used_w, rl, bw, bl);
        }
    }
}

/// Generates canonical linear combinations `i * a + j * b <= limit` sorted & deduplicated.
fn canonical_cuts(limit: f64, a: f64, b: f64) -> Vec<f64> {
    let mut cuts = Vec::new();
    let max_i = fit_count(limit, a).min(40);
    let max_j = fit_count(limit, b).min(40);
    for i in 0..=max_i {
        let base = (i as f64) * a;
        for j in 0..=max_j {
            let v = base + (j as f64) * b;
            if v > EPS && v < limit - EPS {
                cuts.push(v);
            }
        }
    }
    cuts.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    cuts.dedup_by(|x, y| (*x - *y).abs() < 1e-3);
    cuts
}

#[derive(Debug, Clone, Copy)]
struct PinwheelPlan {
    o1: bool,
    o2: bool,
    o3: bool,
    o4: bool,
    w1: f64,
    h1: f64,
    h2: f64,
    w3: f64,
    case_a: bool,
}

/// Computes the maximum-count orthogonal mixed-orientation (0° & 90°) pallet packing
/// combining:
/// 1. Pure 0° and Pure 90° grids
/// 2. 2-zone Horizontal and Vertical mixed splits
/// 3. 3-zone and 4-zone Guillotine cuts over all canonical coordinates `i*W + j*L`
/// 4. 5-block Pinwheel / Steudel G5 interlocking patterns (non-guillotine!)
///
/// The resulting layer is centered neatly inside `[0, pallet_w] × [0, pallet_l]`.
pub fn solve_optimal_pallet(kind: PalletKind, box_w: f64, box_l: f64) -> PalletSolution {
    let (pw, pl) = kind.dimensions_mm();
    let bw = box_w.max(0.5);
    let bl = box_l.max(0.5);

    // 1. Baseline: best 1-zone or 2-zone split
    let (mut best_count, mut best_is_pure, base_choice) = best_2zone_plan(pw, pl, bw, bl);
    let mut best_boxes: Option<Vec<PlacedBox>> = None;

    // 2. 3-zone / 4-zone Guillotine splits along canonical X and Y cuts
    let mut best_x_cut: Option<(f64, TwoZoneChoice, TwoZoneChoice)> = None;
    let mut best_y_cut: Option<(f64, TwoZoneChoice, TwoZoneChoice)> = None;

    let min_side = bw.min(bl);
    let max_per_side = (pw.max(pl) / min_side).floor() as usize;

    if max_per_side <= 60 {
        for x in canonical_cuts(pw, bw, bl) {
            let (c_l, p_l, ch_l) = best_2zone_plan(x, pl, bw, bl);
            let (c_r, p_r, ch_r) = best_2zone_plan(pw - x, pl, bw, bl);
            let tot = c_l + c_r;
            let is_p = p_l && p_r && matches!((ch_l, ch_r), (TwoZoneChoice::Pure { rotated: r1 }, TwoZoneChoice::Pure { rotated: r2 }) if r1 == r2);
            if tot > best_count || (tot == best_count && is_p && !best_is_pure) {
                best_count = tot;
                best_is_pure = is_p;
                best_x_cut = Some((x, ch_l, ch_r));
                best_y_cut = None;
            }
        }

        for y in canonical_cuts(pl, bw, bl) {
            let (c_b, p_b, ch_b) = best_2zone_plan(pw, y, bw, bl);
            let (c_t, p_t, ch_t) = best_2zone_plan(pw, pl - y, bw, bl);
            let tot = c_b + c_t;
            let is_p = p_b && p_t && matches!((ch_b, ch_t), (TwoZoneChoice::Pure { rotated: r1 }, TwoZoneChoice::Pure { rotated: r2 }) if r1 == r2);
            if tot > best_count || (tot == best_count && is_p && !best_is_pure) {
                best_count = tot;
                best_is_pure = is_p;
                best_y_cut = Some((y, ch_b, ch_t));
                best_x_cut = None;
            }
        }
    }

    // 3. 5-Block Pinwheel (non-guillotine interlocking — Steudel / G5)
    let mut best_pinwheel: Option<PinwheelPlan> = None;
    if (bw - bl).abs() > 1e-3 && max_per_side <= 30 {
        for parity in [false, true] {
            let o1 = parity;
            let o2 = !parity;
            let o3 = parity;
            let o4 = !parity;
            let (w1_u, h1_u) = if o1 { (bl, bw) } else { (bw, bl) };
            let (w2_u, h2_u) = if o2 { (bl, bw) } else { (bw, bl) };
            let (w3_u, h3_u) = if o3 { (bl, bw) } else { (bw, bl) };
            let (w4_u, h4_u) = if o4 { (bl, bw) } else { (bw, bl) };

            let max_nx1 = fit_count(pw, w1_u).min(18);
            let max_ny1 = fit_count(pl, h1_u).min(18);
            let max_ny2 = fit_count(pl, h2_u).min(18);
            let max_nx3 = fit_count(pw, w3_u).min(18);

            for nx1 in 1..=max_nx1 {
                let w1 = (nx1 as f64) * w1_u;
                let nx2 = fit_count(pw - w1, w2_u);
                if nx2 == 0 {
                    continue;
                }
                for ny1 in 1..=max_ny1 {
                    let h1 = (ny1 as f64) * h1_u;
                    let c1 = nx1 * ny1;
                    let ny4 = fit_count(pl - h1, h4_u);
                    for ny2 in 1..=max_ny2 {
                        let h2 = (ny2 as f64) * h2_u;
                        let c2 = nx2 * ny2;
                        let ny3 = fit_count(pl - h2, h3_u);
                        if ny3 == 0 {
                            continue;
                        }
                        if h1 >= h2 - EPS {
                            // Case A: B3 must stay right of B1 (w3 <= pw - w1), center B5 = [w1, pw-w3] × [h2, h1]
                            let lim_nx3 = fit_count(pw - w1, w3_u).min(max_nx3);
                            for nx3 in 1..=lim_nx3 {
                                let w3 = (nx3 as f64) * w3_u;
                                let c3 = nx3 * ny3;
                                let nx4 = fit_count(pw - w3, w4_u);
                                let c4 = nx4 * ny4;
                                let cw = (pw - w3) - w1;
                                let ch = h1 - h2;
                                let c5 = if cw > EPS && ch > EPS {
                                    best_pure_count(cw, ch, bw, bl).0
                                } else {
                                    0
                                };
                                let tot = c1 + c2 + c3 + c4 + c5;
                                if tot > best_count {
                                    best_count = tot;
                                    best_is_pure = false;
                                    best_x_cut = None;
                                    best_y_cut = None;
                                    best_pinwheel = Some(PinwheelPlan {
                                        o1,
                                        o2,
                                        o3,
                                        o4,
                                        w1,
                                        h1,
                                        h2,
                                        w3,
                                        case_a: true,
                                    });
                                }
                            }
                        } else {
                            // Case B: h2 > h1, B3 sits above B1/B2, B4 must stay left of B2 (pw - w3 <= w1 => w3 >= pw - w1)
                            let min_w3 = (pw - w1).max(0.0);
                            let start_nx3 = ((min_w3 - EPS) / w3_u).ceil().max(1.0) as usize;
                            for nx3 in start_nx3..=max_nx3 {
                                let w3 = (nx3 as f64) * w3_u;
                                if w3 > pw + EPS {
                                    break;
                                }
                                let c3 = nx3 * ny3;
                                let w4_avail = (pw - w3).max(0.0);
                                let nx4 = fit_count(w4_avail, w4_u);
                                let c4 = nx4 * ny4;
                                let cw = w1 - w4_avail;
                                let ch = h2 - h1;
                                let c5 = if cw > EPS && ch > EPS {
                                    best_pure_count(cw, ch, bw, bl).0
                                } else {
                                    0
                                };
                                let tot = c1 + c2 + c3 + c4 + c5;
                                if tot > best_count {
                                    best_count = tot;
                                    best_is_pure = false;
                                    best_x_cut = None;
                                    best_y_cut = None;
                                    best_pinwheel = Some(PinwheelPlan {
                                        o1,
                                        o2,
                                        o3,
                                        o4,
                                        w1,
                                        h1,
                                        h2,
                                        w3,
                                        case_a: false,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Materialize winning layout
    let mut boxes = Vec::with_capacity(best_count);
    if let Some(pp) = best_pinwheel {
        let (w1_u, h1_u) = if pp.o1 { (bl, bw) } else { (bw, bl) };
        let (w2_u, h2_u) = if pp.o2 { (bl, bw) } else { (bw, bl) };
        let (w3_u, h3_u) = if pp.o3 { (bl, bw) } else { (bw, bl) };
        let (w4_u, h4_u) = if pp.o4 { (bl, bw) } else { (bw, bl) };

        fill_grid(&mut boxes, 0.0, 0.0, pp.w1, pp.h1, w1_u, h1_u, pp.o1);
        fill_grid(&mut boxes, pp.w1, 0.0, pw - pp.w1, pp.h2, w2_u, h2_u, pp.o2);
        fill_grid(
            &mut boxes,
            pw - pp.w3,
            pp.h2,
            pp.w3,
            pl - pp.h2,
            w3_u,
            h3_u,
            pp.o3,
        );
        fill_grid(
            &mut boxes,
            0.0,
            pp.h1,
            pw - pp.w3,
            pl - pp.h1,
            w4_u,
            h4_u,
            pp.o4,
        );
        if pp.case_a {
            let cw = (pw - pp.w3) - pp.w1;
            let ch = pp.h1 - pp.h2;
            if cw > EPS && ch > EPS {
                fill_best_pure(&mut boxes, pp.w1, pp.h2, cw, ch, bw, bl);
            }
        } else {
            let x_left = (pw - pp.w3).max(0.0);
            let cw = pp.w1 - x_left;
            let ch = pp.h2 - pp.h1;
            if cw > EPS && ch > EPS {
                fill_best_pure(&mut boxes, x_left, pp.h1, cw, ch, bw, bl);
            }
        }
    } else if let Some((x, ch_l, ch_r)) = best_x_cut {
        materialize_2zone(&mut boxes, 0.0, 0.0, x, pl, bw, bl, ch_l);
        materialize_2zone(&mut boxes, x, 0.0, pw - x, pl, bw, bl, ch_r);
    } else if let Some((y, ch_b, ch_t)) = best_y_cut {
        materialize_2zone(&mut boxes, 0.0, 0.0, pw, y, bw, bl, ch_b);
        materialize_2zone(&mut boxes, 0.0, y, pw, pl - y, bw, bl, ch_t);
    } else {
        materialize_2zone(&mut boxes, 0.0, 0.0, pw, pl, bw, bl, base_choice);
    }
    let _ = best_boxes.take();

    // Center the packed layer neatly on the pallet (balanced load!)
    if !boxes.is_empty() {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for b in &boxes {
            min_x = min_x.min(b.x);
            max_x = max_x.max(b.x + b.w);
            min_y = min_y.min(b.y);
            max_y = max_y.max(b.y + b.h);
        }
        let used_w = max_x - min_x;
        let used_h = max_y - min_y;
        let shift_x = ((pw - used_w) * 0.5 - min_x).max(-min_x);
        let shift_y = ((pl - used_h) * 0.5 - min_y).max(-min_y);
        for b in &mut boxes {
            b.x += shift_x;
            b.y += shift_y;
        }
    }

    let count_0 = boxes.iter().filter(|b| !b.rotated).count();
    let count_90 = boxes.iter().filter(|b| b.rotated).count();
    let utilization_pct = if pw * pl > 1.0 {
        (((boxes.len() as f64) * bw * bl) / (pw * pl) * 100.0).min(100.0)
    } else {
        0.0
    };

    PalletSolution {
        kind,
        pallet_w: pw,
        pallet_l: pl,
        box_w: bw,
        box_l: bl,
        boxes,
        count_0,
        count_90,
        utilization_pct,
    }
}

fn push_rect_segments(
    doc: &mut Document,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    rgb: [u8; 3],
    group_id: u64,
) {
    let pts = [
        Vec2::new(x0, y0),
        Vec2::new(x1, y0),
        Vec2::new(x1, y1),
        Vec2::new(x0, y1),
    ];
    for i in 0..4 {
        doc.add_segment(
            pts[i],
            pts[(i + 1) % 4],
            StrokeKind::Cut,
            Some(rgb),
            Some(group_id),
        );
    }
}

fn push_rect_fill(
    doc: &mut Document,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    color: [u8; 4],
    fill_ids: &mut Vec<u64>,
) {
    let id = doc.alloc_id();
    doc.fills.push(RegionFill {
        id,
        polygon: vec![
            Vec2::new(x0, y0),
            Vec2::new(x1, y0),
            Vec2::new(x1, y1),
            Vec2::new(x0, y1),
        ],
        color,
    });
    fill_ids.push(id);
}

/// Removes any previously drawn pallet diagram (segments, fills, and labels) from `doc`.
pub fn clear_pallet_from_doc(
    doc: &mut Document,
    pallet_group_id: Option<u64>,
    sample_group_id: Option<u64>,
    fill_ids: &[u64],
    text_ids: &[u64],
) {
    doc.segments.retain(|s| {
        if pallet_group_id.is_some() && s.group_id == pallet_group_id {
            return false;
        }
        if sample_group_id.is_some() && s.group_id == sample_group_id {
            return false;
        }
        // Also strip any orphaned pallet segments by color (e.g., loaded from a saved file)
        !matches!(
            s.stroke_color,
            Some(PALLET_WOOD_RGB)
                | Some(PALLET_SLAT_RGB)
                | Some(PALLET_BOX_0_RGB)
                | Some(PALLET_BOX_90_RGB)
                | Some(PALLET_SAMPLE_RGB)
        )
    });
    if !fill_ids.is_empty() {
        doc.fills.retain(|f| !fill_ids.contains(&f.id));
    }
    if !text_ids.is_empty() {
        doc.texts.retain(|t| !text_ids.contains(&t.id));
    }
    doc.mark_changed();
}

/// Draws the top-down (vista en planta / cenital) pallet below the current troquel,
/// together with:
/// - The wooden pallet perimeter + subtle top-down deck boards (tablas en vista cenital)
/// - A reference rectangle showing the box's `Ancho × Largo` footprint (to the left of the pallet)
/// - All optimally packed boxes (0° in cyan, 90° rotated in amber)
/// - Crisp CAD title & summary text labels
pub fn draw_pallet_layout_on_doc(
    doc: &mut Document,
    kind: PalletKind,
    box_w: f64,
    box_l: f64,
    old_pallet_group: Option<u64>,
    old_sample_group: Option<u64>,
    old_fill_ids: &[u64],
    old_text_ids: &[u64],
) -> PalletDrawResult {
    clear_pallet_from_doc(doc, old_pallet_group, old_sample_group, old_fill_ids, old_text_ids);

    // Compute bounding box of existing troquel/geometry (if any) so we place the pallet neatly BELOW it
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    for s in &doc.segments {
        min_x = min_x.min(s.p1.x).min(s.p2.x);
        max_x = max_x.max(s.p1.x).max(s.p2.x);
        min_y = min_y.min(s.p1.y).min(s.p2.y);
    }

    let solution = solve_optimal_pallet(kind, box_w, box_l);
    let pw = solution.pallet_w;
    let pl = solution.pallet_l;

    // Anchor pallet centered horizontally under the troquel, 80 mm below its lowest point
    // (or centered at origin if the canvas is empty)
    let (origin_x, origin_y) = if min_x.is_finite() && max_x.is_finite() && min_y.is_finite() {
        let cx = 0.5 * (min_x + max_x);
        (cx - pw * 0.5, min_y - 80.0 - pl)
    } else {
        (-pw * 0.5, -pl * 0.5)
    };

    let pallet_group_id = doc.alloc_id();
    let sample_group_id = doc.alloc_id();
    let mut fill_ids = Vec::new();
    let mut text_ids = Vec::new();

    // 1. Top-down wooden pallet deck planks (vista cenital — subtle translucent fills underneath)
    push_rect_fill(
        doc,
        origin_x,
        origin_y,
        origin_x + pw,
        origin_y + pl,
        [0xc2, 0x8b, 0x4e, 24],
        &mut fill_ids,
    );
    let plank_count = if kind == PalletKind::American { 7usize } else { 5usize };
    let plank_h = (pl / (plank_count as f64)) * 0.62;
    let step_y = if plank_count > 1 {
        (pl - plank_h) / ((plank_count - 1) as f64)
    } else {
        0.0
    };
    for i in 0..plank_count {
        let py0 = origin_y + (i as f64) * step_y;
        let py1 = py0 + plank_h;
        push_rect_fill(
            doc,
            origin_x,
            py0,
            origin_x + pw,
            py1,
            [0xc2, 0x8b, 0x4e, 26],
            &mut fill_ids,
        );
    }
    // 3 vertical top-down stringer / block bands (left, center, right) like a real EPAL/ISO pallet
    let block_w = 100.0;
    for bx0 in [
        origin_x,
        origin_x + (pw - block_w) * 0.5,
        origin_x + pw - block_w,
    ] {
        push_rect_fill(
            doc,
            bx0,
            origin_y,
            bx0 + block_w,
            origin_y + pl,
            [0x9a, 0x6b, 0x38, 22],
            &mut fill_ids,
        );
    }

    // 2. Outer pallet vector rectangle (1200 × 800 or 1200 × 1000 mm)
    push_rect_segments(
        doc,
        origin_x,
        origin_y,
        origin_x + pw,
        origin_y + pl,
        PALLET_WOOD_RGB,
        pallet_group_id,
    );

    // 3. Packed boxes (0° in cyan, 90° rotated in amber)
    for b in &solution.boxes {
        let x0 = origin_x + b.x;
        let y0 = origin_y + b.y;
        let x1 = x0 + b.w;
        let y1 = y0 + b.h;
        let (stroke_rgb, fill_rgba) = if b.rotated {
            (PALLET_BOX_90_RGB, [0xf5, 0x9e, 0x0b, 38])
        } else {
            (PALLET_BOX_0_RGB, [0x06, 0xb6, 0xd4, 34])
        };
        push_rect_fill(doc, x0, y0, x1, y1, fill_rgba, &mut fill_ids);
        push_rect_segments(doc, x0, y0, x1, y1, stroke_rgb, pallet_group_id);
    }

    // 4. Reference rectangle with the box's exact Ancho × Largo placed neatly to the left of the pallet
    let sample_gap = 60.0;
    let sx1 = origin_x - sample_gap;
    let sx0 = sx1 - solution.box_w;
    let sy0 = origin_y + (pl - solution.box_l) * 0.5;
    let sy1 = sy0 + solution.box_l;
    push_rect_fill(
        doc,
        sx0,
        sy0,
        sx1,
        sy1,
        [0x38, 0xbd, 0xf8, 30],
        &mut fill_ids,
    );
    push_rect_segments(doc, sx0, sy0, sx1, sy1, PALLET_SAMPLE_RGB, sample_group_id);

    // 5. Crisp CAD annotations (labels for pallet & reference box)
    let orient_detail = match (solution.count_0, solution.count_90) {
        (c0, 0) => format!("{c0} a 0°"),
        (0, c90) => format!("{c90} a 90°"),
        (c0, c90) => format!("{c0} a 0° + {c90} a 90°"),
    };
    let header_txt = format!(
        "{} ({:.0} × {:.0} mm) · {} uds/capa ({}) · {:.1}%",
        kind.label(),
        pw,
        pl,
        solution.boxes.len(),
        orient_detail,
        solution.utilization_pct
    );
    let t1_id = doc.alloc_id();
    doc.texts.push(TextItem {
        id: t1_id,
        pos: Vec2::new(origin_x + pw * 0.5, origin_y - 34.0),
        content: header_txt,
        size_mm: 24.0,
        color: PALLET_WOOD_RGB,
    });
    text_ids.push(t1_id);

    let sample_txt = format!(
        "Estuche/Caja: {:.1} × {:.1} mm",
        solution.box_w, solution.box_l
    );
    let t2_id = doc.alloc_id();
    doc.texts.push(TextItem {
        id: t2_id,
        pos: Vec2::new(0.5 * (sx0 + sx1), sy0 - 24.0),
        content: sample_txt,
        size_mm: 18.0,
        color: PALLET_SAMPLE_RGB,
    });
    text_ids.push(t2_id);

    doc.mark_changed();

    PalletDrawResult {
        pallet_group_id,
        sample_group_id,
        fill_ids,
        text_ids,
        solution,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_packing(sol: &PalletSolution) {
        for (i, a) in sol.boxes.iter().enumerate() {
            assert!(
                a.x >= -1e-3 && a.y >= -1e-3 && a.x + a.w <= sol.pallet_w + 1e-3 && a.y + a.h <= sol.pallet_l + 1e-3,
                "Box {i} out of pallet bounds: {a:?} on {}x{}",
                sol.pallet_w,
                sol.pallet_l
            );
            for (j, b) in sol.boxes.iter().enumerate().skip(i + 1) {
                let overlap_x = a.x + a.w > b.x + 1e-3 && b.x + b.w > a.x + 1e-3;
                let overlap_y = a.y + a.h > b.y + 1e-3 && b.y + b.h > a.y + 1e-3;
                assert!(
                    !(overlap_x && overlap_y),
                    "Boxes {i} ({a:?}) and {j} ({b:?}) overlap!"
                );
            }
        }
    }

    #[test]
    fn euro_pallet_exact_grid_300x200() {
        let sol = solve_optimal_pallet(PalletKind::European, 300.0, 200.0);
        assert_valid_packing(&sol);
        assert_eq!(sol.boxes.len(), 16);
        assert!((sol.utilization_pct - 100.0).abs() < 0.05);
    }

    #[test]
    fn mixed_0_and_90_beats_pure_orientations_on_euro() {
        // 340 x 220 on Euro 1200 x 800:
        // Pure 0° = 3*3 = 9, Pure 90° = 5*2 = 10, Mixed 0°+90° = 11!
        let sol = solve_optimal_pallet(PalletKind::European, 340.0, 220.0);
        assert_valid_packing(&sol);
        assert!(sol.boxes.len() >= 11, "Expected >=11 mixed boxes, got {}", sol.boxes.len());
        assert!(sol.count_0 > 0 && sol.count_90 > 0, "Should mix 0° and 90° boxes");
    }

    #[test]
    fn mixed_0_and_90_beats_pure_orientations_on_american() {
        // 320 x 210 on American 1200 x 1000:
        // Pure 0° = 3*4 = 12, Pure 90° = 5*3 = 15, Mixed >= 16!
        let sol = solve_optimal_pallet(PalletKind::American, 320.0, 210.0);
        assert_valid_packing(&sol);
        assert!(sol.boxes.len() >= 16, "Expected >=16 mixed boxes, got {}", sol.boxes.len());
        assert!(sol.count_0 > 0 && sol.count_90 > 0, "Should mix 0° and 90° boxes");
    }

    #[test]
    fn pinwheel_5block_packing_valid_and_beats_pure() {
        // 360 x 260 on American 1200 x 1000:
        // Pure 0° = 3*3 = 9, Pure 90° = 4*2 = 8, Mixed >= 11
        let sol = solve_optimal_pallet(PalletKind::American, 360.0, 260.0);
        assert_valid_packing(&sol);
        assert!(sol.boxes.len() >= 11, "Expected >=11 boxes, got {}", sol.boxes.len());
    }

    #[test]
    fn draw_pallet_places_below_troquel_and_replaces_cleanly() {
        let mut doc = Document::new();
        // Simple 200x150 box at y in [0, 150]
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(200.0, 0.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(200.0, 0.0), Vec2::new(200.0, 150.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(200.0, 150.0), Vec2::new(0.0, 150.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(0.0, 150.0), Vec2::new(0.0, 0.0), StrokeKind::Cut, None, None);

        let r1 = draw_pallet_layout_on_doc(&mut doc, PalletKind::European, 200.0, 150.0, None, None, &[], &[]);
        assert!(r1.solution.boxes.len() >= 30);
        // All pallet segments must be strictly below y = 0 (below the troquel)
        for s in &doc.segments {
            if s.group_id == Some(r1.pallet_group_id) {
                assert!(s.p1.y < -10.0 && s.p2.y < -10.0);
            }
        }
        let segs_after_1 = doc.segments.len();

        // Re-apply with American pallet -> replaces cleanly (no duplicates)
        let r2 = draw_pallet_layout_on_doc(
            &mut doc,
            PalletKind::American,
            200.0,
            150.0,
            Some(r1.pallet_group_id),
            Some(r1.sample_group_id),
            &r1.fill_ids,
            &r1.text_ids,
        );
        assert!(r2.solution.boxes.len() > r1.solution.boxes.len());
        assert!(doc.segments.len() > segs_after_1);
        assert_eq!(doc.texts.len(), 2);
    }
}
