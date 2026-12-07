use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use crate::model::{BezierNode, BezierPath, Document, StrokeKind, Vec2};

// ============================================================================
// PROJECT SAVE / LOAD (.tv2.json)
// ============================================================================

pub fn save_project_json(doc: &Document, path: &Path) -> Result<(), String> {
    let data = serde_json::to_string_pretty(doc).map_err(|e| format!("Error serializando proyecto: {e}"))?;
    fs::write(path, data).map_err(|e| format!("Error escribiendo archivo: {e}"))
}

pub fn load_project_json(path: &Path) -> Result<Document, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Error leyendo archivo: {e}"))?;
    let mut doc: Document =
        serde_json::from_str(&text).map_err(|e| format!("Archivo de proyecto inválido: {e}"))?;
    doc.mark_changed();
    Ok(doc)
}

// ============================================================================
// EXPORT SVG 1:1 MILLIMETERS
// ============================================================================

pub fn export_svg_1to1(doc: &Document) -> String {
    if doc.segments.is_empty() {
        return r#"<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" viewBox="0 0 100 100"></svg>"#
            .to_string();
    }

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in &doc.segments {
        min_x = min_x.min(s.p1.x).min(s.p2.x);
        min_y = min_y.min(s.p1.y).min(s.p2.y);
        max_x = max_x.max(s.p1.x).max(s.p2.x);
        max_y = max_y.max(s.p1.y).max(s.p2.y);
    }

    let margin = 5.0;
    let w = (max_x - min_x + 2.0 * margin).max(1.0);
    let h = (max_y - min_y + 2.0 * margin).max(1.0);

    let mut out = String::with_capacity(doc.segments.len() * 96 + 512);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.3}mm\" height=\"{h:.3}mm\" viewBox=\"0 0 {w:.3} {h:.3}\">\n"
    ));
    out.push_str("  <!-- Troqueles Vicente 2.0 — Escala 1:1 mm (1 unidad = 1 mm) -->\n");

    let circles = crate::geometry::detect_circles(doc);
    let mut circle_seg_ids = std::collections::HashSet::new();
    for c in &circles {
        for &sid in &c.seg_ids {
            circle_seg_ids.insert(sid);
        }
    }

    // Cut layer
    out.push_str("  <g id=\"CUT\" fill=\"none\" stroke=\"#009ee3\" stroke-width=\"0.35\" stroke-linecap=\"round\">\n");
    for c in &circles {
        let first_seg = c.seg_ids.first().and_then(|id| doc.find_segment_index(*id)).map(|i| &doc.segments[i]);
        if first_seg.map_or(true, |s| s.kind == StrokeKind::Cut) {
            let cx = c.center.x - min_x + margin;
            let cy = max_y - c.center.y + margin;
            let r = c.radius;
            if let Some(Some([cr, cg, cb])) = first_seg.map(|s| s.stroke_color) {
                out.push_str(&format!(
                    "    <circle cx=\"{cx:.4}\" cy=\"{cy:.4}\" r=\"{r:.4}\" stroke=\"#{cr:02x}{cg:02x}{cb:02x}\"/>\n"
                ));
            } else {
                out.push_str(&format!(
                    "    <circle cx=\"{cx:.4}\" cy=\"{cy:.4}\" r=\"{r:.4}\"/>\n"
                ));
            }
        }
    }
    for s in &doc.segments {
        if s.kind != StrokeKind::Cut || circle_seg_ids.contains(&s.id) {
            continue;
        }
        let x1 = s.p1.x - min_x + margin;
        let y1 = max_y - s.p1.y + margin;
        let x2 = s.p2.x - min_x + margin;
        let y2 = max_y - s.p2.y + margin;
        if let Some([r, g, b]) = s.stroke_color {
            out.push_str(&format!(
                "    <line x1=\"{x1:.4}\" y1=\"{y1:.4}\" x2=\"{x2:.4}\" y2=\"{y2:.4}\" stroke=\"#{r:02x}{g:02x}{b:02x}\"/>\n"
            ));
        } else {
            out.push_str(&format!(
                "    <line x1=\"{x1:.4}\" y1=\"{y1:.4}\" x2=\"{x2:.4}\" y2=\"{y2:.4}\"/>\n"
            ));
        }
    }
    out.push_str("  </g>\n");

    // Fold / Crease layer
    out.push_str("  <g id=\"CREASE\" fill=\"none\" stroke=\"#e5007d\" stroke-width=\"0.35\" stroke-linecap=\"round\">\n");
    for c in &circles {
        let first_seg = c.seg_ids.first().and_then(|id| doc.find_segment_index(*id)).map(|i| &doc.segments[i]);
        if first_seg.map_or(false, |s| s.kind == StrokeKind::Fold) {
            let cx = c.center.x - min_x + margin;
            let cy = max_y - c.center.y + margin;
            let r = c.radius;
            out.push_str(&format!(
                "    <circle cx=\"{cx:.4}\" cy=\"{cy:.4}\" r=\"{r:.4}\"/>\n"
            ));
        }
    }
    for s in &doc.segments {
        if s.kind != StrokeKind::Fold || circle_seg_ids.contains(&s.id) {
            continue;
        }
        let x1 = s.p1.x - min_x + margin;
        let y1 = max_y - s.p1.y + margin;
        let x2 = s.p2.x - min_x + margin;
        let y2 = max_y - s.p2.y + margin;
        out.push_str(&format!(
            "    <line x1=\"{x1:.4}\" y1=\"{y1:.4}\" x2=\"{x2:.4}\" y2=\"{y2:.4}\"/>\n"
        ));
    }
    out.push_str("  </g>\n");
    out.push_str("</svg>\n");
    out
}

/// Generates a print-ready HTML document embedding the exact 1:1 mm vector SVG (including user
/// dimensions/cotas) that automatically opens the native OS Print / Save-as-PDF dialog.
pub fn export_printable_html(doc: &Document) -> String {
    let mut svg = export_svg_1to1(doc);
    // Inject user dimensions (cotas) into the SVG right before </svg> if any exist
    if !doc.dimensions.is_empty() && !doc.segments.is_empty() {
        let mut min_x = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for s in &doc.segments {
            min_x = min_x.min(s.p1.x).min(s.p2.x);
            max_y = max_y.max(s.p1.y).max(s.p2.y);
        }
        let margin = 5.0;
        let mut dims_svg = String::from("  <g id=\"DIMENSIONS\" fill=\"none\" stroke-width=\"0.28\" font-family=\"Arial, sans-serif\" font-size=\"3.5\">\n");
        for d in &doc.dimensions {
            let (p1, p2) = d.line_endpoints();
            let x1 = p1.x - min_x + margin;
            let y1 = max_y - p1.y + margin;
            let x2 = p2.x - min_x + margin;
            let y2 = max_y - p2.y + margin;
            let [r, g, b] = d.color;
            let hex = format!("#{r:02x}{g:02x}{b:02x}");
            if d.offset.len() > 0.15 {
                let ax1 = d.p1.x - min_x + margin;
                let ay1 = max_y - d.p1.y + margin;
                let ax2 = d.p2.x - min_x + margin;
                let ay2 = max_y - d.p2.y + margin;
                dims_svg.push_str(&format!(
                    "    <line x1=\"{ax1:.3}\" y1=\"{ay1:.3}\" x2=\"{x1:.3}\" y2=\"{y1:.3}\" stroke=\"{hex}\" stroke-opacity=\"0.55\"/>\n"
                ));
                dims_svg.push_str(&format!(
                    "    <line x1=\"{ax2:.3}\" y1=\"{ay2:.3}\" x2=\"{x2:.3}\" y2=\"{y2:.3}\" stroke=\"{hex}\" stroke-opacity=\"0.55\"/>\n"
                ));
            }
            dims_svg.push_str(&format!(
                "    <line x1=\"{x1:.3}\" y1=\"{y1:.3}\" x2=\"{x2:.3}\" y2=\"{y2:.3}\" stroke=\"{hex}\"/>\n"
            ));
            let tp = d.text_pos.unwrap_or_else(|| p1.mid(p2));
            let tx = tp.x - min_x + margin;
            let ty = max_y - tp.y + margin - 1.2;
            dims_svg.push_str(&format!(
                "    <text x=\"{tx:.3}\" y=\"{ty:.3}\" fill=\"{hex}\" text-anchor=\"middle\">{}</text>\n",
                d.label
            ));
        }
        dims_svg.push_str("  </g>\n");
        if let Some(pos) = svg.rfind("</svg>") {
            svg.insert_str(pos, &dims_svg);
        }
    }

    let cut_mm = doc.total_cut_length_mm();
    let fold_mm = doc.total_fold_length_mm();
    format!(
        r#"<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Imprimir — Troqueles Vicente 2.0</title>
<style>
  @page {{ margin: 8mm; }}
  body {{ margin: 0; padding: 16px; background: #ffffff; color: #0f172a; font-family: system-ui, -apple-system, sans-serif; }}
  .toolbar {{ display: flex; align-items: center; gap: 12px; margin-bottom: 14px; padding: 10px 14px; background: #0f172a; color: #e2e8f0; border-radius: 8px; }}
  .toolbar button {{ background: #0284c7; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; font-weight: 700; cursor: pointer; font-size: 14px; }}
  .toolbar button:hover {{ background: #0369a1; }}
  .sheet {{ display: flex; justify-content: center; align-items: center; }}
  svg {{ max-width: 100%; height: auto; }}
  @media print {{
    body {{ padding: 0; }}
    .toolbar {{ display: none !important; }}
    svg {{ max-width: 100%; max-height: 100vh; }}
  }}
</style>
</head>
<body>
  <div class="toolbar">
    <button onclick="window.print()">Imprimir / Guardar PDF</button>
    <span>Troqueles Vicente 2.0 · Escala vectorial 1:1 mm · Corte: {cut_mm:.1} mm · Hendido: {fold_mm:.1} mm</span>
  </div>
  <div class="sheet">
{svg}
  </div>
  <script>window.addEventListener('load', () => setTimeout(() => window.print(), 180));</script>
</body>
</html>
"#
    )
}

// ============================================================================
// IMPORT SVG 1:1 MILLIMETERS
// ============================================================================

fn extract_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let bytes = tag.as_bytes();
    let needle = format!("{name}=");
    let mut start = 0;
    while let Some(pos) = tag[start..].find(&needle) {
        let abs = start + pos;
        let prev_ok = abs == 0
            || matches!(
                bytes[abs - 1],
                b' ' | b'\t' | b'\n' | b'\r' | b'<'
            );
        if prev_ok {
            let after = &tag[abs + needle.len()..];
            let quote = after.chars().next()?;
            if quote == '"' || quote == '\'' {
                let rest = &after[1..];
                let end = rest.find(quote)?;
                return Some(&rest[..end]);
            }
        }
        start = abs + needle.len();
    }
    None
}

fn parse_length_mm(s: &str) -> Option<f64> {
    let s = s.trim();
    if let Some(v) = s.strip_suffix("mm") {
        v.trim().parse::<f64>().ok()
    } else if let Some(v) = s.strip_suffix("cm") {
        v.trim().parse::<f64>().ok().map(|x| x * 10.0)
    } else if let Some(v) = s.strip_suffix("in") {
        v.trim().parse::<f64>().ok().map(|x| x * 25.4)
    } else if let Some(v) = s.strip_suffix("pt") {
        v.trim().parse::<f64>().ok().map(|x| x * 25.4 / 72.0)
    } else if let Some(v) = s.strip_suffix("px") {
        v.trim().parse::<f64>().ok().map(|x| x * 25.4 / 96.0)
    } else {
        s.parse::<f64>().ok()
    }
}

fn parse_hex_color(s: &str) -> Option<[u8; 3]> {
    let hex = s.trim().strip_prefix('#')?;
    if hex.len() == 6 {
        let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
        let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
        let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
        Some([r, g, b])
    } else if hex.len() == 3 {
        let r = u8::from_str_radix(&hex[0..1], 16).ok()? * 17;
        let g = u8::from_str_radix(&hex[1..2], 16).ok()? * 17;
        let b = u8::from_str_radix(&hex[2..3], 16).ok()? * 17;
        Some([r, g, b])
    } else {
        None
    }
}

fn parse_css_color(raw: &str) -> Option<[u8; 3]> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s == "none" || s == "transparent" {
        return None;
    }
    if s.starts_with('#') {
        return parse_hex_color(&s);
    }
    if let Some(inner) = s.strip_prefix("rgb(").and_then(|v| v.strip_suffix(')')) {
        let nums = parse_nums(inner);
        if nums.len() >= 3 {
            return Some([
                nums[0].clamp(0.0, 255.0).round() as u8,
                nums[1].clamp(0.0, 255.0).round() as u8,
                nums[2].clamp(0.0, 255.0).round() as u8,
            ]);
        }
    }
    match s.as_str() {
        "black" => Some([0x00, 0x00, 0x00]),
        "white" => Some([0xff, 0xff, 0xff]),
        "red" => Some([0xef, 0x44, 0x44]),
        "green" => Some([0x22, 0xc5, 0x5e]),
        "lime" => Some([0x84, 0xcc, 0x16]),
        "blue" => Some([0x00, 0x9e, 0xe3]),
        "cyan" | "aqua" => Some([0x06, 0xb6, 0xd4]),
        "magenta" | "fuchsia" => Some([0xe5, 0x00, 0x7d]),
        "yellow" => Some([0xfa, 0xcc, 0x15]),
        "orange" => Some([0xf9, 0x73, 0x16]),
        "purple" => Some([0xa8, 0x55, 0xf7]),
        "gray" | "grey" => Some([0x94, 0xa3, 0xb8]),
        _ => None,
    }
}

fn extract_svg_stroke_color(tag: &str, inherited: Option<[u8; 3]>) -> Option<[u8; 3]> {
    if let Some(st) = extract_attr(tag, "stroke") {
        if let Some(rgb) = parse_css_color(st) {
            return Some(rgb);
        }
    }
    if let Some(style) = extract_attr(tag, "style") {
        for decl in style.split(';') {
            let mut parts = decl.splitn(2, ':');
            if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
                if k.trim().eq_ignore_ascii_case("stroke") {
                    if let Some(rgb) = parse_css_color(v) {
                        return Some(rgb);
                    }
                }
            }
        }
    }
    inherited
}

fn is_fold_hint(tag: &str, group_fold: bool) -> bool {
    let lower = tag.to_ascii_lowercase();
    if lower.contains("crease")
        || lower.contains("fold")
        || lower.contains("hendido")
        || lower.contains("dobl")
        || lower.contains("score")
        || lower.contains("stroke-dasharray")
        || lower.contains("#e5007d")
        || lower.contains("#ff00ff")
        || lower.contains("#ec4899")
        || lower.contains("magenta")
        || lower.contains("#e6007e")
        || lower.contains("rgb(229,0,125)")
        || lower.contains("rgb(229, 0, 125)")
    {
        return true;
    }
    if lower.contains("#009ee3") || lower.contains("#0000ff") || lower.contains("id=\"cut\"") {
        return false;
    }
    group_fold
}

fn parse_nums(s: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let is_sign = (c == '-' || c == '+')
            && (buf.is_empty() || buf.ends_with('e') || buf.ends_with('E'));
        if c.is_ascii_digit() || c == '.' || c == 'e' || c == 'E' || is_sign {
            if c == '.' && buf.contains('.') {
                if let Ok(v) = buf.parse::<f64>() {
                    out.push(v);
                }
                buf.clear();
            }
            buf.push(c);
        } else if !buf.is_empty() {
            if let Ok(v) = buf.parse::<f64>() {
                out.push(v);
            }
            buf.clear();
            if c == '-' || c == '+' {
                buf.push(c);
            }
        }
        i += 1;
    }
    if !buf.is_empty() {
        if let Ok(v) = buf.parse::<f64>() {
            out.push(v);
        }
    }
    out
}

struct ParsedSvgSubpath {
    nodes: Vec<BezierNode>,
    closed: bool,
    has_curves: bool,
}

fn parse_svg_path_subpaths(d: &str) -> Vec<ParsedSvgSubpath> {
    let mut subpaths: Vec<ParsedSvgSubpath> = Vec::new();
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in d.chars() {
        if ch.is_ascii_alphabetic() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else if ch == ',' || ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else if (ch == '-' || ch == '+') && !cur.is_empty() && !cur.ends_with('e') && !cur.ends_with('E') {
            tokens.push(std::mem::take(&mut cur));
            cur.push(ch);
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }

    let mut i = 0usize;
    let mut cmd = ' ';
    let mut prev_cmd = ' ';
    let mut pos = Vec2::ZERO;
    let mut start = Vec2::ZERO;
    let mut last_cubic_c2 = Vec2::ZERO;
    let mut last_quad_c = Vec2::ZERO;
    let mut cur_nodes: Vec<BezierNode> = Vec::new();
    let mut cur_has_curves = false;

    let flush_subpath = |subpaths: &mut Vec<ParsedSvgSubpath>,
                         nodes: &mut Vec<BezierNode>,
                         has_curves: &mut bool,
                         closed: bool| {
        if nodes.len() >= 2 {
            // If closed and last node duplicates the first anchor, merge its handle_in into node 0
            if closed && nodes.len() >= 3 && nodes.last().unwrap().anchor.dist(nodes[0].anchor) < 0.05 {
                let last_in = nodes.pop().unwrap().handle_in;
                if last_in.is_some() {
                    nodes[0].handle_in = last_in;
                }
            }
            subpaths.push(ParsedSvgSubpath {
                nodes: std::mem::take(nodes),
                closed,
                has_curves: *has_curves,
            });
        } else {
            nodes.clear();
        }
        *has_curves = false;
    };

    let next_f = |tokens: &[String], idx: &mut usize| -> Option<f64> {
        if *idx < tokens.len() {
            let v = tokens[*idx].parse::<f64>().ok()?;
            *idx += 1;
            Some(v)
        } else {
            None
        }
    };

    while i < tokens.len() {
        if tokens[i].len() == 1 && tokens[i].chars().next().unwrap().is_ascii_alphabetic() {
            cmd = tokens[i].chars().next().unwrap();
            i += 1;
            if cmd == 'Z' || cmd == 'z' {
                flush_subpath(&mut subpaths, &mut cur_nodes, &mut cur_has_curves, true);
                pos = start;
                prev_cmd = cmd;
                continue;
            }
        }
        match cmd {
            'M' | 'm' => {
                let (Some(x), Some(y)) = (next_f(&tokens, &mut i), next_f(&tokens, &mut i)) else {
                    break;
                };
                flush_subpath(&mut subpaths, &mut cur_nodes, &mut cur_has_curves, false);
                pos = if cmd == 'm' { pos + Vec2::new(x, y) } else { Vec2::new(x, y) };
                start = pos;
                cur_nodes.push(BezierNode {
                    anchor: pos,
                    handle_in: None,
                    handle_out: None,
                });
                prev_cmd = cmd;
                cmd = if cmd == 'm' { 'l' } else { 'L' };
            }
            'L' | 'l' => {
                let (Some(x), Some(y)) = (next_f(&tokens, &mut i), next_f(&tokens, &mut i)) else {
                    break;
                };
                let nxt = if cmd == 'l' { pos + Vec2::new(x, y) } else { Vec2::new(x, y) };
                if pos.dist(nxt) > 1e-4 {
                    cur_nodes.push(BezierNode {
                        anchor: nxt,
                        handle_in: None,
                        handle_out: None,
                    });
                }
                pos = nxt;
                prev_cmd = cmd;
            }
            'H' | 'h' => {
                let Some(x) = next_f(&tokens, &mut i) else { break };
                let nxt = if cmd == 'h' { Vec2::new(pos.x + x, pos.y) } else { Vec2::new(x, pos.y) };
                if pos.dist(nxt) > 1e-4 {
                    cur_nodes.push(BezierNode {
                        anchor: nxt,
                        handle_in: None,
                        handle_out: None,
                    });
                }
                pos = nxt;
                prev_cmd = cmd;
            }
            'V' | 'v' => {
                let Some(y) = next_f(&tokens, &mut i) else { break };
                let nxt = if cmd == 'v' { Vec2::new(pos.x, pos.y + y) } else { Vec2::new(pos.x, y) };
                if pos.dist(nxt) > 1e-4 {
                    cur_nodes.push(BezierNode {
                        anchor: nxt,
                        handle_in: None,
                        handle_out: None,
                    });
                }
                pos = nxt;
                prev_cmd = cmd;
            }
            'C' | 'c' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                ) else {
                    break;
                };
                let (c1, c2, p3) = if cmd == 'c' {
                    (pos + Vec2::new(x1, y1), pos + Vec2::new(x2, y2), pos + Vec2::new(x3, y3))
                } else {
                    (Vec2::new(x1, y1), Vec2::new(x2, y2), Vec2::new(x3, y3))
                };
                if let Some(prev) = cur_nodes.last_mut() {
                    prev.handle_out = Some(c1);
                }
                cur_nodes.push(BezierNode {
                    anchor: p3,
                    handle_in: Some(c2),
                    handle_out: None,
                });
                cur_has_curves = true;
                last_cubic_c2 = c2;
                pos = p3;
                prev_cmd = cmd;
            }
            'S' | 's' => {
                let (Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                ) else {
                    break;
                };
                let c1 = if matches!(prev_cmd, 'C' | 'c' | 'S' | 's') {
                    pos * 2.0 - last_cubic_c2
                } else {
                    pos
                };
                let (c2, p3) = if cmd == 's' {
                    (pos + Vec2::new(x2, y2), pos + Vec2::new(x3, y3))
                } else {
                    (Vec2::new(x2, y2), Vec2::new(x3, y3))
                };
                if let Some(prev) = cur_nodes.last_mut() {
                    prev.handle_out = Some(c1);
                }
                cur_nodes.push(BezierNode {
                    anchor: p3,
                    handle_in: Some(c2),
                    handle_out: None,
                });
                cur_has_curves = true;
                last_cubic_c2 = c2;
                pos = p3;
                prev_cmd = cmd;
            }
            'Q' | 'q' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2)) = (
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                    next_f(&tokens, &mut i),
                ) else {
                    break;
                };
                let (q1, p2) = if cmd == 'q' {
                    (pos + Vec2::new(x1, y1), pos + Vec2::new(x2, y2))
                } else {
                    (Vec2::new(x1, y1), Vec2::new(x2, y2))
                };
                let c1 = pos + (q1 - pos) * (2.0 / 3.0);
                let c2 = p2 + (q1 - p2) * (2.0 / 3.0);
                if let Some(prev) = cur_nodes.last_mut() {
                    prev.handle_out = Some(c1);
                }
                cur_nodes.push(BezierNode {
                    anchor: p2,
                    handle_in: Some(c2),
                    handle_out: None,
                });
                cur_has_curves = true;
                last_quad_c = q1;
                pos = p2;
                prev_cmd = cmd;
            }
            'T' | 't' => {
                let (Some(x2), Some(y2)) = (next_f(&tokens, &mut i), next_f(&tokens, &mut i)) else {
                    break;
                };
                let q1 = if matches!(prev_cmd, 'Q' | 'q' | 'T' | 't') {
                    pos * 2.0 - last_quad_c
                } else {
                    pos
                };
                let p2 = if cmd == 't' { pos + Vec2::new(x2, y2) } else { Vec2::new(x2, y2) };
                let c1 = pos + (q1 - pos) * (2.0 / 3.0);
                let c2 = p2 + (q1 - p2) * (2.0 / 3.0);
                if let Some(prev) = cur_nodes.last_mut() {
                    prev.handle_out = Some(c1);
                }
                cur_nodes.push(BezierNode {
                    anchor: p2,
                    handle_in: Some(c2),
                    handle_out: None,
                });
                cur_has_curves = true;
                last_quad_c = q1;
                pos = p2;
                prev_cmd = cmd;
            }
            _ => {
                i += 1;
            }
        }
    }
    flush_subpath(&mut subpaths, &mut cur_nodes, &mut cur_has_curves, false);
    subpaths
}

pub fn import_svg(svg_text: &str) -> Result<Document, String> {
    let mut doc = Document::new();
    let mut mm_per_unit = 1.0_f64;

    // Determine SVG scale to millimeters from <svg width="..." viewBox="...">
    if let Some(svg_start) = svg_text.find("<svg") {
        if let Some(rel_end) = svg_text[svg_start..].find('>') {
            let svg_tag = &svg_text[svg_start..svg_start + rel_end + 1];
            let width_mm = extract_attr(svg_tag, "width").and_then(parse_length_mm);
            let vb = extract_attr(svg_tag, "viewBox").map(parse_nums);
            if let (Some(w_mm), Some(vb_nums)) = (width_mm, vb) {
                if vb_nums.len() == 4 && vb_nums[2].abs() > 1e-6 {
                    mm_per_unit = w_mm / vb_nums[2];
                }
            }
        }
    }

    let mut raw_segs: Vec<(Vec2, Vec2, StrokeKind, Option<[u8; 3]>)> = Vec::new();
    let mut raw_beziers: Vec<(Vec<BezierNode>, bool, StrokeKind, Option<[u8; 3]>)> = Vec::new();
    let mut group_fold_stack: Vec<bool> = vec![false];
    let mut group_color_stack: Vec<Option<[u8; 3]>> = vec![None];

    let mut pos = 0usize;
    while let Some(lt) = svg_text[pos..].find('<') {
        let tag_start = pos + lt;
        let Some(gt_rel) = svg_text[tag_start..].find('>') else { break };
        let tag_end = tag_start + gt_rel + 1;
        let tag = &svg_text[tag_start..tag_end];
        pos = tag_end;

        let trimmed = tag.trim();
        if trimmed.starts_with("</g") {
            if group_fold_stack.len() > 1 {
                group_fold_stack.pop();
            }
            if group_color_stack.len() > 1 {
                group_color_stack.pop();
            }
            continue;
        }
        if trimmed.starts_with("<g") && !trimmed.ends_with("/>") {
            let parent = *group_fold_stack.last().unwrap_or(&false);
            let parent_col = *group_color_stack.last().unwrap_or(&None);
            group_fold_stack.push(is_fold_hint(trimmed, parent));
            group_color_stack.push(extract_svg_stroke_color(trimmed, parent_col));
            continue;
        }

        let group_fold = *group_fold_stack.last().unwrap_or(&false);
        let group_col = *group_color_stack.last().unwrap_or(&None);
        let stroke_col = extract_svg_stroke_color(trimmed, group_col);
        let kind = if is_fold_hint(trimmed, group_fold) {
            StrokeKind::Fold
        } else {
            StrokeKind::Cut
        };

        if trimmed.starts_with("<line") {
            let x1 = extract_attr(trimmed, "x1").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0);
            let y1 = extract_attr(trimmed, "y1").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0);
            let x2 = extract_attr(trimmed, "x2").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0);
            let y2 = extract_attr(trimmed, "y2").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0);
            let p1 = Vec2::new(x1 * mm_per_unit, y1 * mm_per_unit);
            let p2 = Vec2::new(x2 * mm_per_unit, y2 * mm_per_unit);
            if p1.dist(p2) > 0.05 {
                raw_segs.push((p1, p2, kind, stroke_col));
            }
        } else if trimmed.starts_with("<rect") {
            let x = extract_attr(trimmed, "x").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0) * mm_per_unit;
            let y = extract_attr(trimmed, "y").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0) * mm_per_unit;
            let w = extract_attr(trimmed, "width").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0) * mm_per_unit;
            let h = extract_attr(trimmed, "height").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0) * mm_per_unit;
            if w > 0.05 && h > 0.05 {
                let p0 = Vec2::new(x, y);
                let p1 = Vec2::new(x + w, y);
                let p2 = Vec2::new(x + w, y + h);
                let p3 = Vec2::new(x, y + h);
                raw_segs.push((p0, p1, kind, stroke_col));
                raw_segs.push((p1, p2, kind, stroke_col));
                raw_segs.push((p2, p3, kind, stroke_col));
                raw_segs.push((p3, p0, kind, stroke_col));
            }
        } else if trimmed.starts_with("<polyline") || trimmed.starts_with("<polygon") {
            let closed = trimmed.starts_with("<polygon");
            if let Some(pts_str) = extract_attr(trimmed, "points") {
                let nums = parse_nums(pts_str);
                let pts: Vec<Vec2> = nums
                    .chunks_exact(2)
                    .map(|c| Vec2::new(c[0] * mm_per_unit, c[1] * mm_per_unit))
                    .collect();
                for w in pts.windows(2) {
                    if w[0].dist(w[1]) > 0.05 {
                        raw_segs.push((w[0], w[1], kind, stroke_col));
                    }
                }
                if closed && pts.len() >= 3 && pts[0].dist(*pts.last().unwrap()) > 0.05 {
                    raw_segs.push((*pts.last().unwrap(), pts[0], kind, stroke_col));
                }
            }
        } else if trimmed.starts_with("<circle") {
            let cx = extract_attr(trimmed, "cx").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0) * mm_per_unit;
            let cy = extract_attr(trimmed, "cy").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0) * mm_per_unit;
            let r = extract_attr(trimmed, "r").and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0) * mm_per_unit;
            if r > 0.05 {
                let steps = 48usize;
                for k in 0..steps {
                    let a0 = (k as f64) * 2.0 * PI / (steps as f64);
                    let a1 = ((k + 1) as f64) * 2.0 * PI / (steps as f64);
                    raw_segs.push((
                        Vec2::new(cx + r * a0.cos(), cy + r * a0.sin()),
                        Vec2::new(cx + r * a1.cos(), cy + r * a1.sin()),
                        kind,
                        stroke_col,
                    ));
                }
            }
        } else if trimmed.starts_with("<path") {
            if let Some(d) = extract_attr(trimmed, "d") {
                for sp in parse_svg_path_subpaths(d) {
                    if sp.has_curves {
                        let scaled_nodes: Vec<BezierNode> = sp
                            .nodes
                            .into_iter()
                            .map(|n| BezierNode {
                                anchor: n.anchor * mm_per_unit,
                                handle_in: n.handle_in.map(|h| h * mm_per_unit),
                                handle_out: n.handle_out.map(|h| h * mm_per_unit),
                            })
                            .collect();
                        raw_beziers.push((scaled_nodes, sp.closed, kind, stroke_col));
                    } else {
                        let n = sp.nodes.len();
                        let spans = if sp.closed { n } else { n.saturating_sub(1) };
                        for k in 0..spans {
                            let p1 = sp.nodes[k].anchor * mm_per_unit;
                            let p2 = sp.nodes[(k + 1) % n].anchor * mm_per_unit;
                            if p1.dist(p2) > 0.05 {
                                raw_segs.push((p1, p2, kind, stroke_col));
                            }
                        }
                    }
                }
            }
        }
    }

    if raw_segs.is_empty() && raw_beziers.is_empty() {
        return Err("No se encontraron trazos vectoriales en el archivo SVG.".into());
    }

    // Flip Y (SVG +Y down -> CAD +Y up) and center around (0, 0)
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(a, b, _, _) in &raw_segs {
        min_x = min_x.min(a.x).min(b.x);
        max_x = max_x.max(a.x).max(b.x);
        min_y = min_y.min(a.y).min(b.y);
        max_y = max_y.max(a.y).max(b.y);
    }
    for (nodes, _, _, _) in &raw_beziers {
        for n in nodes {
            min_x = min_x.min(n.anchor.x);
            max_x = max_x.max(n.anchor.x);
            min_y = min_y.min(n.anchor.y);
            max_y = max_y.max(n.anchor.y);
        }
    }
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);

    for (a, b, kind, stroke_col) in raw_segs {
        let p1 = Vec2::new(a.x - cx, -(a.y - cy));
        let p2 = Vec2::new(b.x - cx, -(b.y - cy));
        doc.add_segment(p1, p2, kind, stroke_col, None);
    }

    for (nodes, closed, kind, stroke_col) in raw_beziers {
        let flip = |p: Vec2| Vec2::new(p.x - cx, -(p.y - cy));
        let cad_nodes: Vec<BezierNode> = nodes
            .into_iter()
            .map(|n| BezierNode {
                anchor: flip(n.anchor),
                handle_in: n.handle_in.map(flip),
                handle_out: n.handle_out.map(flip),
            })
            .collect();
        let bp_id = doc.alloc_id();
        doc.bezier_paths.push(BezierPath {
            id: bp_id,
            kind,
            stroke_color: stroke_col,
            nodes: cad_nodes,
            closed,
        });
        crate::geometry::rebuild_bezier_segments(&mut doc, bp_id);
    }

    Ok(doc)
}

// ============================================================================
// EXPORT DXF 1:1 MILLIMETERS (AC1009 / R12)
// ============================================================================

pub fn export_dxf_1to1(doc: &Document) -> String {
    let mut out = String::with_capacity(doc.segments.len() * 110 + 600);
    // Header
    out.push_str("0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n");
    // Layer table (CUT = color 5, CREASE = color 6 magenta)
    out.push_str(
        "0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n2\n\
         0\nLAYER\n2\nCUT\n70\n0\n62\n5\n6\nCONTINUOUS\n\
         0\nLAYER\n2\nCREASE\n70\n0\n62\n6\n6\nCONTINUOUS\n\
         0\nENDTAB\n0\nENDSEC\n",
    );
    // Entities
    out.push_str("0\nSECTION\n2\nENTITIES\n");
    let circles = crate::geometry::detect_circles(doc);
    let mut circle_seg_ids = std::collections::HashSet::new();
    for c in &circles {
        for &sid in &c.seg_ids {
            circle_seg_ids.insert(sid);
        }
        let kind = c
            .seg_ids
            .first()
            .and_then(|id| doc.find_segment_index(*id))
            .map(|i| doc.segments[i].kind)
            .unwrap_or(StrokeKind::Cut);
        let (layer, color) = match kind {
            StrokeKind::Cut => ("CUT", 5),
            StrokeKind::Fold => ("CREASE", 6),
        };
        out.push_str(&format!(
            "0\nCIRCLE\n8\n{layer}\n62\n{color}\n10\n{:.4}\n20\n{:.4}\n30\n0.0\n40\n{:.4}\n",
            c.center.x, c.center.y, c.radius
        ));
    }
    for s in &doc.segments {
        if circle_seg_ids.contains(&s.id) {
            continue;
        }
        let (layer, color) = match s.kind {
            StrokeKind::Cut => ("CUT", 5),
            StrokeKind::Fold => ("CREASE", 6),
        };
        out.push_str(&format!(
            "0\nLINE\n8\n{layer}\n62\n{color}\n10\n{:.4}\n20\n{:.4}\n30\n0.0\n11\n{:.4}\n21\n{:.4}\n31\n0.0\n",
            s.p1.x, s.p1.y, s.p2.x, s.p2.y
        ));
    }
    out.push_str("0\nENDSEC\n0\nEOF\n");
    out
}

// ============================================================================
// IMPORT DXF 1:1 MILLIMETERS
// ============================================================================

fn dxf_kind(layer: &str, color: i32, linetype: &str) -> StrokeKind {
    let l = layer.to_ascii_lowercase();
    let lt = linetype.to_ascii_lowercase();
    if l.contains("crease")
        || l.contains("fold")
        || l.contains("hendido")
        || l.contains("dobl")
        || l.contains("score")
        || color == 6
        || lt.contains("dash")
        || lt.contains("hidden")
    {
        StrokeKind::Fold
    } else {
        StrokeKind::Cut
    }
}

pub fn import_dxf(dxf_text: &str) -> Result<Document, String> {
    let lines: Vec<&str> = dxf_text.lines().map(|l| l.trim()).collect();
    let mut pairs: Vec<(i32, &str)> = Vec::with_capacity(lines.len() / 2);
    let mut i = 0;
    while i + 1 < lines.len() {
        if let Ok(code) = lines[i].parse::<i32>() {
            pairs.push((code, lines[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }

    let mut doc = Document::new();
    let mut in_entities = false;
    let mut idx = 0usize;

    while idx < pairs.len() {
        let (code, val) = pairs[idx];
        if code == 0 && val == "SECTION" {
            if idx + 1 < pairs.len() && pairs[idx + 1].0 == 2 && pairs[idx + 1].1 == "ENTITIES" {
                in_entities = true;
                idx += 2;
                continue;
            }
        }
        if code == 0 && val == "ENDSEC" {
            in_entities = false;
            idx += 1;
            continue;
        }
        if !in_entities {
            idx += 1;
            continue;
        }

        if code == 0 {
            let entity = val;
            idx += 1;
            let mut layer = "";
            let mut linetype = "";
            let mut color = 0i32;

            match entity {
                "LINE" => {
                    let (mut x1, mut y1, mut x2, mut y2) = (0.0, 0.0, 0.0, 0.0);
                    while idx < pairs.len() && pairs[idx].0 != 0 {
                        let (c, v) = pairs[idx];
                        match c {
                            8 => layer = v,
                            6 => linetype = v,
                            62 => color = v.parse().unwrap_or(0),
                            10 => x1 = v.parse().unwrap_or(0.0),
                            20 => y1 = v.parse().unwrap_or(0.0),
                            11 => x2 = v.parse().unwrap_or(0.0),
                            21 => y2 = v.parse().unwrap_or(0.0),
                            _ => {}
                        }
                        idx += 1;
                    }
                    let p1 = Vec2::new(x1, y1);
                    let p2 = Vec2::new(x2, y2);
                    if p1.dist(p2) > 0.05 {
                        doc.add_segment(p1, p2, dxf_kind(layer, color, linetype), None, None);
                    }
                }
                "LWPOLYLINE" => {
                    let mut pts: Vec<Vec2> = Vec::new();
                    let mut cur_x: Option<f64> = None;
                    let mut flags = 0i32;
                    while idx < pairs.len() && pairs[idx].0 != 0 {
                        let (c, v) = pairs[idx];
                        match c {
                            8 => layer = v,
                            6 => linetype = v,
                            62 => color = v.parse().unwrap_or(0),
                            70 => flags = v.parse().unwrap_or(0),
                            10 => cur_x = v.parse().ok(),
                            20 => {
                                if let (Some(x), Ok(y)) = (cur_x.take(), v.parse::<f64>()) {
                                    pts.push(Vec2::new(x, y));
                                }
                            }
                            _ => {}
                        }
                        idx += 1;
                    }
                    let kind = dxf_kind(layer, color, linetype);
                    for w in pts.windows(2) {
                        if w[0].dist(w[1]) > 0.05 {
                            doc.add_segment(w[0], w[1], kind, None, None);
                        }
                    }
                    if (flags & 1) != 0 && pts.len() >= 3 {
                        let last = *pts.last().unwrap();
                        if last.dist(pts[0]) > 0.05 {
                            doc.add_segment(last, pts[0], kind, None, None);
                        }
                    }
                }
                "POLYLINE" => {
                    let mut flags = 0i32;
                    while idx < pairs.len() && pairs[idx].0 != 0 {
                        let (c, v) = pairs[idx];
                        match c {
                            8 => layer = v,
                            6 => linetype = v,
                            62 => color = v.parse().unwrap_or(0),
                            70 => flags = v.parse().unwrap_or(0),
                            _ => {}
                        }
                        idx += 1;
                    }
                    let mut pts: Vec<Vec2> = Vec::new();
                    while idx < pairs.len() {
                        if pairs[idx].0 == 0 && pairs[idx].1 == "SEQEND" {
                            idx += 1;
                            break;
                        }
                        if pairs[idx].0 == 0 && pairs[idx].1 == "VERTEX" {
                            idx += 1;
                            let (mut vx, mut vy) = (0.0, 0.0);
                            while idx < pairs.len() && pairs[idx].0 != 0 {
                                match pairs[idx].0 {
                                    10 => vx = pairs[idx].1.parse().unwrap_or(0.0),
                                    20 => vy = pairs[idx].1.parse().unwrap_or(0.0),
                                    _ => {}
                                }
                                idx += 1;
                            }
                            pts.push(Vec2::new(vx, vy));
                        } else {
                            idx += 1;
                        }
                    }
                    let kind = dxf_kind(layer, color, linetype);
                    for w in pts.windows(2) {
                        if w[0].dist(w[1]) > 0.05 {
                            doc.add_segment(w[0], w[1], kind, None, None);
                        }
                    }
                    if (flags & 1) != 0 && pts.len() >= 3 {
                        let last = *pts.last().unwrap();
                        if last.dist(pts[0]) > 0.05 {
                            doc.add_segment(last, pts[0], kind, None, None);
                        }
                    }
                }
                "CIRCLE" => {
                    let (mut cx, mut cy, mut r) = (0.0, 0.0, 0.0);
                    while idx < pairs.len() && pairs[idx].0 != 0 {
                        let (c, v) = pairs[idx];
                        match c {
                            8 => layer = v,
                            6 => linetype = v,
                            62 => color = v.parse().unwrap_or(0),
                            10 => cx = v.parse().unwrap_or(0.0),
                            20 => cy = v.parse().unwrap_or(0.0),
                            40 => r = v.parse().unwrap_or(0.0),
                            _ => {}
                        }
                        idx += 1;
                    }
                    if r > 0.05 {
                        let kind = dxf_kind(layer, color, linetype);
                        let steps = 48usize;
                        for k in 0..steps {
                            let a0 = (k as f64) * 2.0 * PI / (steps as f64);
                            let a1 = ((k + 1) as f64) * 2.0 * PI / (steps as f64);
                            doc.add_segment(
                                Vec2::new(cx + r * a0.cos(), cy + r * a0.sin()),
                                Vec2::new(cx + r * a1.cos(), cy + r * a1.sin()),
                                kind,
                                None,
                                None,
                            );
                        }
                    }
                }
                "ARC" => {
                    let (mut cx, mut cy, mut r, mut a0_deg, mut a1_deg) =
                        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                    while idx < pairs.len() && pairs[idx].0 != 0 {
                        let (c, v) = pairs[idx];
                        match c {
                            8 => layer = v,
                            6 => linetype = v,
                            62 => color = v.parse().unwrap_or(0),
                            10 => cx = v.parse().unwrap_or(0.0),
                            20 => cy = v.parse().unwrap_or(0.0),
                            40 => r = v.parse().unwrap_or(0.0),
                            50 => a0_deg = v.parse().unwrap_or(0.0),
                            51 => a1_deg = v.parse().unwrap_or(0.0),
                            _ => {}
                        }
                        idx += 1;
                    }
                    if r > 0.05 {
                        let kind = dxf_kind(layer, color, linetype);
                        let mut sweep = a1_deg - a0_deg;
                        if sweep <= 0.0 {
                            sweep += 360.0;
                        }
                        let steps = ((sweep / 7.5).ceil() as usize).clamp(4, 64);
                        for k in 0..steps {
                            let t0 = (a0_deg + sweep * (k as f64 / steps as f64)).to_radians();
                            let t1 = (a0_deg + sweep * ((k + 1) as f64 / steps as f64)).to_radians();
                            doc.add_segment(
                                Vec2::new(cx + r * t0.cos(), cy + r * t0.sin()),
                                Vec2::new(cx + r * t1.cos(), cy + r * t1.sin()),
                                kind,
                                None,
                                None,
                            );
                        }
                    }
                }
                _ => {
                    while idx < pairs.len() && pairs[idx].0 != 0 {
                        idx += 1;
                    }
                }
            }
        } else {
            idx += 1;
        }
    }

    if doc.segments.is_empty() {
        return Err("No se encontraron entidades vectoriales en el archivo DXF.".into());
    }

    Ok(doc)
}

// ============================================================================
// EXPORT VECTOR PDF 1.4 (1:1 SCALE OR FIT A4 FOLIO, DARKENED PRINT LINES)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdfPageMode {
    Scale1to1,
    FitA4,
}

/// Darkens a stroke RGB color for crisp high-contrast printing/viewing on white PDF paper.
fn darken_rgb_for_pdf(rgb: [u8; 3]) -> (f64, f64, f64) {
    // Near-white strokes become dark slate on white PDF paper
    if rgb[0] > 230 && rgb[1] > 230 && rgb[2] > 230 {
        return (0.08, 0.11, 0.16);
    }
    // Deepen standard Cut blue (#009ee3) and Fold magenta (#e5007d) and all other strokes (~55% brightness)
    let f = 0.55_f64;
    (
        (rgb[0] as f64 / 255.0) * f,
        (rgb[1] as f64 / 255.0) * f,
        (rgb[2] as f64 / 255.0) * f,
    )
}

/// Generates a clean native PDF 1.4 vector file from `doc`:
/// - `PdfPageMode::Scale1to1`: exact millimeter dimensions (1:1 scale) + 10 mm margin.
/// - `PdfPageMode::FitA4`: fits proportionally centered on an A4 folio (210 × 297 mm, auto landscape/portrait).
/// - All lines use darkened high-contrast colors on white paper; fold lines are dashed.
pub fn export_pdf_bytes(doc: &Document, mode: PdfPageMode) -> Result<Vec<u8>, String> {
    if doc.segments.is_empty() && doc.texts.is_empty() {
        return Err("El lienzo está vacío. No hay trazos para exportar a PDF.".into());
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
    for t in &doc.texts {
        min_x = min_x.min(t.pos.x);
        max_x = max_x.max(t.pos.x);
        min_y = min_y.min(t.pos.y);
        max_y = max_y.max(t.pos.y);
    }
    if !min_x.is_finite() {
        min_x = 0.0;
        max_x = 100.0;
        min_y = 0.0;
        max_y = 100.0;
    }

    let design_w = (max_x - min_x).max(1.0);
    let design_h = (max_y - min_y).max(1.0);
    let pt_per_mm = 72.0 / 25.4;

    let (page_w_mm, page_h_mm, scale, off_x_mm, off_y_mm) = match mode {
        PdfPageMode::Scale1to1 => {
            let margin = 10.0;
            let pw = design_w + 2.0 * margin;
            let ph = design_h + 2.0 * margin;
            (pw, ph, 1.0, margin - min_x, margin - min_y)
        }
        PdfPageMode::FitA4 => {
            // Standard A4 folio: 210 x 297 mm; auto-rotate landscape if design is wider than tall
            let (pw, ph): (f64, f64) = if design_w > design_h {
                (297.0, 210.0)
            } else {
                (210.0, 297.0)
            };
            let margin = 12.0;
            let avail_w = (pw - 2.0 * margin).max(10.0);
            let avail_h = (ph - 2.0 * margin).max(10.0);
            let s = (avail_w / design_w).min(avail_h / design_h);
            let drawn_w = design_w * s;
            let drawn_h = design_h * s;
            let ox = (pw - drawn_w) * 0.5 - min_x * s;
            let oy = (ph - drawn_h) * 0.5 - min_y * s;
            (pw, ph, s, ox, oy)
        }
    };

    let page_w_pt = page_w_mm * pt_per_mm;
    let page_h_pt = page_h_mm * pt_per_mm;

    // Build PDF content stream (PDF coordinate system is already +X right, +Y up — exact match to CAD!)
    let mut stream = String::with_capacity(doc.segments.len() * 64 + 256);
    stream.push_str("1 J 1 j 0.90 w\n"); // round caps/joins, crisp 0.90 pt stroke

    for s in &doc.segments {
        let (r, g, b) = darken_rgb_for_pdf(s.effective_rgb());
        let x1 = (s.p1.x * scale + off_x_mm) * pt_per_mm;
        let y1 = (s.p1.y * scale + off_y_mm) * pt_per_mm;
        let x2 = (s.p2.x * scale + off_x_mm) * pt_per_mm;
        let y2 = (s.p2.y * scale + off_y_mm) * pt_per_mm;
        if s.kind == StrokeKind::Fold {
            stream.push_str("[5 3] 0 d ");
        } else {
            stream.push_str("[] 0 d ");
        }
        stream.push_str(&format!(
            "{r:.3} {g:.3} {b:.3} RG {x1:.3} {y1:.3} m {x2:.3} {y2:.3} l S\n"
        ));
    }

    // Also include text items using built-in Helvetica font
    if !doc.texts.is_empty() {
        stream.push_str("[] 0 d\n");
        for t in &doc.texts {
            let (r, g, b) = darken_rgb_for_pdf(t.color);
            let tx = (t.pos.x * scale + off_x_mm) * pt_per_mm;
            let ty = (t.pos.y * scale + off_y_mm) * pt_per_mm;
            let font_pt = ((t.size_mm as f64) * scale * pt_per_mm).clamp(5.0, 200.0);
            let escaped: String = t
                .content
                .chars()
                .map(|c| match c {
                    '\\' => "\\\\".to_string(),
                    '(' => "\\(".to_string(),
                    ')' => "\\)".to_string(),
                    c if c.is_ascii() => c.to_string(),
                    _ => "?".to_string(),
                })
                .collect();
            stream.push_str(&format!(
                "BT {r:.3} {g:.3} {b:.3} rg /F1 {font_pt:.2} Tf {tx:.3} {ty:.3} Td ({escaped}) Tj ET\n"
            ));
        }
    }

    let stream_bytes = stream.as_bytes();

    // Assemble PDF 1.4 objects with exact xref byte offsets
    let mut pdf: Vec<u8> = Vec::with_capacity(stream_bytes.len() + 1024);
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    let mut offsets: Vec<usize> = Vec::with_capacity(6);
    offsets.push(0); // obj 0 free entry

    // 1: Catalog
    offsets.push(pdf.len());
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    // 2: Pages
    offsets.push(pdf.len());
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    // 3: Page
    offsets.push(pdf.len());
    let page_obj = format!(
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w_pt:.3} {page_h_pt:.3}] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n"
    );
    pdf.extend_from_slice(page_obj.as_bytes());

    // 4: Content Stream
    offsets.push(pdf.len());
    let stream_hdr = format!("4 0 obj\n<< /Length {} >>\nstream\n", stream_bytes.len());
    pdf.extend_from_slice(stream_hdr.as_bytes());
    pdf.extend_from_slice(stream_bytes);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    // 5: Standard Helvetica Font
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    );

    // XRef table
    let xref_offset = pdf.len();
    let xref_hdr = format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len());
    pdf.extend_from_slice(xref_hdr.as_bytes());
    for &off in &offsets[1..] {
        let entry = format!("{off:010} 00000 n \n");
        pdf.extend_from_slice(entry.as_bytes());
    }

    let trailer = format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
        offsets.len()
    );
    pdf.extend_from_slice(trailer.as_bytes());

    Ok(pdf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_svg_roundtrip_1to1_mm() {
        let mut doc = Document::new();
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(120.0, 0.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(120.0, 0.0), Vec2::new(120.0, 80.0), StrokeKind::Fold, None, None);
        let svg = export_svg_1to1(&doc);
        assert!(svg.contains("mm\""));
        let imported = import_svg(&svg).expect("SVG import should succeed");
        assert_eq!(imported.segments.len(), 2);
        assert!((imported.total_cut_length_mm() - 120.0).abs() < 0.05);
        assert!((imported.total_fold_length_mm() - 80.0).abs() < 0.05);
    }

    #[test]
    fn test_dxf_roundtrip_1to1_mm() {
        let mut doc = Document::new();
        doc.add_segment(Vec2::new(10.0, 20.0), Vec2::new(110.0, 20.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(110.0, 20.0), Vec2::new(110.0, 70.0), StrokeKind::Fold, None, None);
        let dxf = export_dxf_1to1(&doc);
        let imported = import_dxf(&dxf).expect("DXF import should succeed");
        assert_eq!(imported.segments.len(), 2);
        assert!((imported.total_cut_length_mm() - 100.0).abs() < 0.05);
        assert!((imported.total_fold_length_mm() - 50.0).abs() < 0.05);
    }

    #[test]
    fn test_pdf_export_scale_1to1_and_fit_a4() {
        let mut doc = Document::new();
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(300.0, 0.0), StrokeKind::Cut, None, None);
        doc.add_segment(Vec2::new(0.0, 0.0), Vec2::new(0.0, 150.0), StrokeKind::Fold, None, None);

        let pdf_scale = export_pdf_bytes(&doc, PdfPageMode::Scale1to1).expect("PDF 1:1 should succeed");
        let s1 = String::from_utf8_lossy(&pdf_scale);
        assert!(s1.starts_with("%PDF-1.4"));
        assert!(s1.contains("%%EOF"));
        // 300 + 20 = 320 mm = 907.087 pt
        assert!(s1.contains("907.087"));

        let pdf_a4 = export_pdf_bytes(&doc, PdfPageMode::FitA4).expect("PDF A4 should succeed");
        let s2 = String::from_utf8_lossy(&pdf_a4);
        assert!(s2.starts_with("%PDF-1.4"));
        // Landscape A4: 297 x 210 mm = 841.890 x 595.276 pt
        assert!(s2.contains("841.890 595.276"));
    }

    #[test]
    fn test_svg_import_preserves_native_bezier_handles() {
        let svg = r##"<svg width="100mm" height="100mm" viewBox="0 0 100 100">
            <path d="M 50 90 C 10 60 20 10 50 10 C 80 10 90 60 50 90 Z" stroke="#009ee3" fill="none"/>
        </svg>"##;
        let doc = import_svg(svg).expect("SVG with cubic curves should import");
        assert_eq!(doc.bezier_paths.len(), 1, "Should preserve 1 native BezierPath");
        let bp = &doc.bezier_paths[0];
        assert!(bp.closed);
        assert_eq!(bp.nodes.len(), 2);
        assert!(bp.nodes[0].handle_out.is_some());
        assert!(bp.nodes[0].handle_in.is_some());
        assert!(bp.nodes[1].handle_in.is_some());
        assert!(bp.nodes[1].handle_out.is_some());
        assert!(!doc.segments.is_empty());
        assert!(doc.segments.iter().all(|s| s.group_id == Some(bp.id)));
    }
}
