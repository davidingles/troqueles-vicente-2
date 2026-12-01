use std::fs;
use std::path::{Path, PathBuf};

use crate::model::{Document, Segment, StrokeKind, Vec2};

#[derive(Debug, Clone)]
pub struct B1Params {
    pub length_mm: f64,
    pub width_mm: f64,
    pub height_mm: f64,
    pub glue_tab_mm: f64,
    pub slot_gap_mm: f64,
    pub setback_mm: f64,
}

impl Default for B1Params {
    fn default() -> Self {
        Self {
            length_mm: 300.0,
            width_mm: 200.0,
            height_mm: 150.0,
            glue_tab_mm: 35.0,
            slot_gap_mm: 4.0,
            setback_mm: 3.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrayParams {
    pub length_mm: f64,
    pub width_mm: f64,
    pub height_mm: f64,
    pub ear_mm: f64,
}

impl Default for TrayParams {
    fn default() -> Self {
        Self {
            length_mm: 260.0,
            width_mm: 180.0,
            height_mm: 55.0,
            ear_mm: 40.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TuckBoxParams {
    pub length_mm: f64,
    pub width_mm: f64,
    pub height_mm: f64,
    pub tuck_mm: f64,
    pub glue_tab_mm: f64,
}

impl Default for TuckBoxParams {
    fn default() -> Self {
        Self {
            length_mm: 120.0,
            width_mm: 60.0,
            height_mm: 180.0,
            tuck_mm: 22.0,
            glue_tab_mm: 15.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DividerParams {
    pub length_mm: f64,
    pub height_mm: f64,
    pub slots: usize,
    pub slot_width_mm: f64,
}

impl Default for DividerParams {
    fn default() -> Self {
        Self {
            length_mm: 240.0,
            height_mm: 100.0,
            slots: 3,
            slot_width_mm: 3.5,
        }
    }
}

fn center_document(doc: &mut Document) {
    if doc.segments.is_empty() {
        return;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in &doc.segments {
        min_x = min_x.min(s.p1.x).min(s.p2.x);
        max_x = max_x.max(s.p1.x).max(s.p2.x);
        min_y = min_y.min(s.p1.y).min(s.p2.y);
        max_y = max_y.max(s.p1.y).max(s.p2.y);
    }
    let off = Vec2::new(0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
    for s in &mut doc.segments {
        s.p1 = s.p1 - off;
        s.p2 = s.p2 - off;
    }
    doc.mark_changed();
}

/// Generates a parametric FEFCO 0201 (Caja Americana B1) with glue tab, flap slots, and setbacks.
pub fn generate_b1_box(p: &B1Params) -> Document {
    let mut doc = Document::new();
    let l = p.length_mm.max(20.0);
    let w = p.width_mm.max(20.0);
    let h = p.height_mm.max(20.0);
    let glue = p.glue_tab_mm.clamp(10.0, 120.0);
    let chamfer = (glue * 0.25).min(h * 0.2).max(4.0);
    let flap_h = (w * 0.5).max(15.0);
    let half_gap = (p.slot_gap_mm * 0.5).clamp(0.0, 10.0);
    let setback = p.setback_mm.clamp(0.0, 20.0);

    // X coordinates of the 4 body panels: [0..L], [L..L+W], [L+W..2L+W], [2L+W..2L+2W]
    let xs = [0.0, l, l + w, 2.0 * l + w, 2.0 * l + 2.0 * w];

    // 1. Glue tab on the left of Panel 0
    doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(0.0, h), StrokeKind::Fold, None, None);
    doc.add_segment(Vec2::new(0.0, h), Vec2::new(-glue, h - chamfer), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(-glue, h - chamfer), Vec2::new(-glue, chamfer), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(-glue, chamfer), Vec2::new(0.0, 0.0), StrokeKind::Cut, None, None);

    // 2. Vertical panel fold dividers and rightmost outer cut
    for i in 1..4 {
        doc.add_segment(Vec2::new(xs[i], 0.0), Vec2::new(xs[i], h), StrokeKind::Fold, None, None);
    }
    doc.add_segment(Vec2::new(xs[4], 0.0), Vec2::new(xs[4], h), StrokeKind::Cut, None, None);

    // 3. Top & Bottom flaps for all 4 panels (with slot gaps + outer panel setbacks)
    for i in 0..4 {
        let x0 = xs[i];
        let x1 = xs[i + 1];
        let is_outer = i == 0 || i == 2; // Length flaps are outer flaps
        let fl_h = if is_outer { flap_h } else { (flap_h - setback).max(10.0) };

        let left_inset = if i == 0 { 0.0 } else { half_gap };
        let right_inset = if i == 3 { 0.0 } else { half_gap };
        let fx0 = x0 + left_inset;
        let fx1 = x1 - right_inset;

        // Top fold line along panel
        doc.add_segment(Vec2::new(x0, h), Vec2::new(x1, h), StrokeKind::Fold, None, None);
        // Top flap cuts
        doc.add_segment(Vec2::new(fx0, h), Vec2::new(fx0, h + fl_h), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(fx0, h + fl_h), Vec2::new(fx1, h + fl_h), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(fx1, h + fl_h), Vec2::new(fx1, h), StrokeKind::Cut, None, None);

        // Bottom fold line along panel
        doc.add_segment(Vec2::new(x0, 0.0), Vec2::new(x1, 0.0), StrokeKind::Fold, None, None);
        // Bottom flap cuts
        doc.add_segment(Vec2::new(fx0, 0.0), Vec2::new(fx0, -fl_h), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(fx0, -fl_h), Vec2::new(fx1, -fl_h), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(fx1, -fl_h), Vec2::new(fx1, 0.0), StrokeKind::Cut, None, None);
    }

    center_document(&mut doc);
    doc
}

/// Generates a self-locking 4-wall tray (Bandeja Automontable FEFCO 0401/0421).
pub fn generate_tray(p: &TrayParams) -> Document {
    let mut doc = Document::new();
    let l = p.length_mm.max(30.0);
    let w = p.width_mm.max(30.0);
    let h = p.height_mm.max(15.0);
    let ear = p.ear_mm.clamp(10.0, w * 0.45);
    let ear_taper = (ear * 0.12).min(5.0);

    // Center base rectangle (4 fold edges)
    doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(l, 0.0), StrokeKind::Fold, None, None);
    doc.add_segment(Vec2::new(l, 0.0), Vec2::new(l, w), StrokeKind::Fold, None, None);
    doc.add_segment(Vec2::new(l, w), Vec2::new(0.0, w), StrokeKind::Fold, None, None);
    doc.add_segment(Vec2::new(0.0, w), Vec2::new(0.0, 0.0), StrokeKind::Fold, None, None);

    // Bottom wall (0..l, -h..0) + 2 corner ears
    doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(0.0, -h), StrokeKind::Fold, None, None);
    doc.add_segment(Vec2::new(0.0, -h), Vec2::new(l, -h), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(l, -h), Vec2::new(l, 0.0), StrokeKind::Fold, None, None);
    // Left bottom ear
    doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(-ear, -ear_taper), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(-ear, -ear_taper), Vec2::new(-ear, -h + ear_taper), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(-ear, -h + ear_taper), Vec2::new(0.0, -h), StrokeKind::Cut, None, None);
    // Right bottom ear
    doc.add_segment(Vec2::new(l, 0.0), Vec2::new(l + ear, -ear_taper), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(l + ear, -ear_taper), Vec2::new(l + ear, -h + ear_taper), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(l + ear, -h + ear_taper), Vec2::new(l, -h), StrokeKind::Cut, None, None);

    // Top wall (0..l, w..w+h) + 2 corner ears
    doc.add_segment(Vec2::new(0.0, w), Vec2::new(0.0, w + h), StrokeKind::Fold, None, None);
    doc.add_segment(Vec2::new(0.0, w + h), Vec2::new(l, w + h), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(l, w + h), Vec2::new(l, w), StrokeKind::Fold, None, None);
    // Left top ear
    doc.add_segment(Vec2::new(0.0, w), Vec2::new(-ear, w + ear_taper), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(-ear, w + ear_taper), Vec2::new(-ear, w + h - ear_taper), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(-ear, w + h - ear_taper), Vec2::new(0.0, w + h), StrokeKind::Cut, None, None);
    // Right top ear
    doc.add_segment(Vec2::new(l, w), Vec2::new(l + ear, w + ear_taper), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(l + ear, w + ear_taper), Vec2::new(l + ear, w + h - ear_taper), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(l + ear, w + h - ear_taper), Vec2::new(l, w + h), StrokeKind::Cut, None, None);

    // Left wall (-h..0, 0..w)
    doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(-h, 0.0), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(-h, 0.0), Vec2::new(-h, w), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(-h, w), Vec2::new(0.0, w), StrokeKind::Cut, None, None);

    // Right wall (l..l+h, 0..w)
    doc.add_segment(Vec2::new(l, 0.0), Vec2::new(l + h, 0.0), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(l + h, 0.0), Vec2::new(l + h, w), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(l + h, w), Vec2::new(l, w), StrokeKind::Cut, None, None);

    center_document(&mut doc);
    doc
}

/// Generates a Folding Carton / Estuche con Lengüeta (FEFCO 0215).
pub fn generate_tuck_box(p: &TuckBoxParams) -> Document {
    let mut doc = Document::new();
    let l = p.length_mm.max(25.0);
    let w = p.width_mm.max(20.0);
    let h = p.height_mm.max(30.0);
    let tuck = p.tuck_mm.clamp(10.0, 60.0);
    let glue = p.glue_tab_mm.clamp(8.0, 40.0);
    let dust_h = (w * 0.65).min(l * 0.45);
    let xs = [0.0, l, l + w, 2.0 * l + w, 2.0 * l + 2.0 * w];

    // Glue tab
    doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(0.0, h), StrokeKind::Fold, None, None);
    doc.add_segment(Vec2::new(0.0, h), Vec2::new(-glue, h - 5.0), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(-glue, h - 5.0), Vec2::new(-glue, 5.0), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(-glue, 5.0), Vec2::new(0.0, 0.0), StrokeKind::Cut, None, None);

    // Body folds & outer right cut
    for i in 1..4 {
        doc.add_segment(Vec2::new(xs[i], 0.0), Vec2::new(xs[i], h), StrokeKind::Fold, None, None);
    }
    doc.add_segment(Vec2::new(xs[4], 0.0), Vec2::new(xs[4], h), StrokeKind::Cut, None, None);

    // Top closure: lid + tuck on Panel 0, dust flaps on Panels 1 & 3, straight cut on Panel 2
    doc.add_segment(Vec2::new(xs[0], h), Vec2::new(xs[1], h), StrokeKind::Fold, None, None);
    doc.add_segment(Vec2::new(xs[0], h), Vec2::new(xs[0], h + w), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(xs[1], h), Vec2::new(xs[1], h + w), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(xs[0], h + w), Vec2::new(xs[1], h + w), StrokeKind::Fold, None, None);
    // Tuck tongue
    doc.add_segment(Vec2::new(xs[0], h + w), Vec2::new(xs[0] + 4.0, h + w + tuck), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(xs[0] + 4.0, h + w + tuck), Vec2::new(xs[1] - 4.0, h + w + tuck), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(xs[1] - 4.0, h + w + tuck), Vec2::new(xs[1], h + w), StrokeKind::Cut, None, None);

    // Dust flaps top (Panels 1 & 3)
    for i in [1usize, 3usize] {
        let a = xs[i];
        let b = xs[i + 1];
        doc.add_segment(Vec2::new(a, h), Vec2::new(b, h), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(a, h), Vec2::new(a + 3.0, h + dust_h), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(a + 3.0, h + dust_h), Vec2::new(b - 3.0, h + dust_h), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(b - 3.0, h + dust_h), Vec2::new(b, h), StrokeKind::Cut, None, None);
    }
    doc.add_segment(Vec2::new(xs[2], h), Vec2::new(xs[3], h), StrokeKind::Cut, None, None);

    // Bottom closure: lid + tuck on Panel 2, dust flaps on Panels 1 & 3, straight cut on Panel 0
    doc.add_segment(Vec2::new(xs[0], 0.0), Vec2::new(xs[1], 0.0), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(xs[2], 0.0), Vec2::new(xs[3], 0.0), StrokeKind::Fold, None, None);
    doc.add_segment(Vec2::new(xs[2], 0.0), Vec2::new(xs[2], -w), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(xs[3], 0.0), Vec2::new(xs[3], -w), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(xs[2], -w), Vec2::new(xs[3], -w), StrokeKind::Fold, None, None);
    doc.add_segment(Vec2::new(xs[2], -w), Vec2::new(xs[2] + 4.0, -w - tuck), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(xs[2] + 4.0, -w - tuck), Vec2::new(xs[3] - 4.0, -w - tuck), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(xs[3] - 4.0, -w - tuck), Vec2::new(xs[3], -w), StrokeKind::Cut, None, None);

    for i in [1usize, 3usize] {
        let a = xs[i];
        let b = xs[i + 1];
        doc.add_segment(Vec2::new(a, 0.0), Vec2::new(b, 0.0), StrokeKind::Fold, None, None);
        doc.add_segment(Vec2::new(a, 0.0), Vec2::new(a + 3.0, -dust_h), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(a + 3.0, -dust_h), Vec2::new(b - 3.0, -dust_h), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(b - 3.0, -dust_h), Vec2::new(b, 0.0), StrokeKind::Cut, None, None);
    }

    center_document(&mut doc);
    doc
}

/// Generates a slotted cardboard divider (Separador / Rejilla).
pub fn generate_divider(p: &DividerParams) -> Document {
    let mut doc = Document::new();
    let l = p.length_mm.max(30.0);
    let h = p.height_mm.max(20.0);
    let slots = p.slots.clamp(1, 20);
    let sw = p.slot_width_mm.clamp(1.0, 15.0);
    let slot_depth = h * 0.5;

    // Bottom, left, right edges
    doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(l, 0.0), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(0.0, h), StrokeKind::Cut, None, None);
    doc.add_segment(Vec2::new(l, 0.0), Vec2::new(l, h), StrokeKind::Cut, None, None);

    // Top edge with centered slots
    let step = l / ((slots + 1) as f64);
    let mut cur_x = 0.0;
    for k in 1..=slots {
        let cx = step * (k as f64);
        let sx0 = (cx - sw * 0.5).max(cur_x + 1.0);
        let sx1 = (cx + sw * 0.5).min(l - 1.0);
        doc.add_segment(Vec2::new(cur_x, h), Vec2::new(sx0, h), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(sx0, h), Vec2::new(sx0, h - slot_depth), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(sx0, h - slot_depth), Vec2::new(sx1, h - slot_depth), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(sx1, h - slot_depth), Vec2::new(sx1, h), StrokeKind::Cut, None, None);
        cur_x = sx1;
    }
    doc.add_segment(Vec2::new(cur_x, h), Vec2::new(l, h), StrokeKind::Cut, None, None);

    center_document(&mut doc);
    doc
}

// ============================================================================
// PIEZAS LIBRARY (Reusable sub-assemblies saved in ./piezas/)
// ============================================================================

pub fn piezas_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("piezas");
        }
    }
    PathBuf::from("piezas")
}

pub fn save_piece(name: &str, segs: &[Segment]) -> Result<PathBuf, String> {
    if segs.is_empty() {
        return Err("Selecciona al menos un trazo para guardar como pieza.".into());
    }
    let clean: String = name
        .trim()
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' || c == ' ' { c } else { '_' })
        .collect();
    if clean.is_empty() {
        return Err("Escribe un nombre válido para la pieza.".into());
    }
    let dir = piezas_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("Error creando carpeta piezas: {e}"))?;

    // Normalize segments around (0, 0)
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in segs {
        min_x = min_x.min(s.p1.x).min(s.p2.x);
        max_x = max_x.max(s.p1.x).max(s.p2.x);
        min_y = min_y.min(s.p1.y).min(s.p2.y);
        max_y = max_y.max(s.p1.y).max(s.p2.y);
    }
    let center = Vec2::new(0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
    let mut doc = Document::new();
    for s in segs {
        doc.add_segment(s.p1 - center, s.p2 - center, s.kind, s.stroke_color, None);
    }
    let path = dir.join(format!("{clean}.tv2.json"));
    let json = serde_json::to_string_pretty(&doc).map_err(|e| format!("Error JSON: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("Error guardando pieza: {e}"))?;
    Ok(path)
}

pub fn list_pieces() -> Vec<(String, PathBuf)> {
    let dir = piezas_dir();
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) == Some("json") {
            let label = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("pieza")
                .trim_end_matches(".tv2.json")
                .trim_end_matches(".json")
                .to_string();
            out.push((label, p));
        }
    }
    out.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
    out
}

pub fn load_piece_segments(path: &Path) -> Result<Vec<Segment>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Error leyendo pieza: {e}"))?;
    let doc: Document = serde_json::from_str(&text).map_err(|e| format!("Pieza inválida: {e}"))?;
    Ok(doc.segments)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planar::build_planar_graph;

    #[test]
    fn test_b1_box_generates_closed_faces_and_hinges() {
        let doc = generate_b1_box(&B1Params::default());
        assert!(doc.segments.len() >= 30);
        let graph = build_planar_graph(&doc, None);
        // 4 body panels + 1 glue tab + 8 flaps = 13 closed faces
        assert_eq!(graph.faces.len(), 13, "B1 should have 13 closed faces");
        assert!(graph.hinges.len() >= 12, "B1 should have at least 12 fold hinges");
    }

    #[test]
    fn test_tray_generates_9_faces_and_8_hinges() {
        let doc = generate_tray(&TrayParams::default());
        let graph = build_planar_graph(&doc, None);
        // 1 base + 4 walls + 4 corner ears = 9 faces
        assert_eq!(graph.faces.len(), 9, "Tray should have 9 faces");
        assert_eq!(graph.hinges.len(), 8, "Tray should have 8 fold hinges");
    }
}
