use ort::{
    session::Session,
    value::Value,
};
use ndarray::{Array4, ArrayView, Axis};
use image::{
    imageops::FilterType, DynamicImage, GenericImageView,
    ImageBuffer, Rgb,
};
use std::cmp::Ordering;
use serde::Serialize;
use as_slice::AsSlice;

// ─── Konstanta ───────────────────────────────────────────────
const FACE_INPUT_SIZE:    u32 = 640;
const DEPRESI_INPUT_SIZE: u32 = 128;
const FACE_CONF_THRESH:   f32 = 0.45;
const FACE_CROP_PADDING:  f32 = 1.35;

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct Detection {
    x1: f32, y1: f32, x2: f32, y2: f32,
    confidence: f32,
    class_id: usize,
}

// ─── Struct output yang dikirim ke frontend via WebSocket ─────
#[derive(Debug, Clone, Serialize)]
pub struct FaceAnnotation {
    pub x:          f32,
    pub y:          f32,
    pub w:          f32,
    pub h:          f32,
    pub label:      String,
    pub confidence: f32,  // 0.0–100.0
}

#[derive(Debug, Serialize)]
pub struct FrameResult {
    pub faces:  Vec<FaceAnnotation>,
    pub width:  u32,
    pub height: u32,
}

// ─── Fungsi utama: terima bytes → kembalikan FrameResult ──────
//
// Perubahan dari versi lama:
//   • Tidak ada lagi draw bbox / encode JPEG di backend
//   • Font tidak dibaca dari disk (dihapus sepenuhnya)
//   • Depresi inference di-batch sekaligus (1 call untuk N wajah)
//   • Return FrameResult yang di-serialize ke JSON oleh websocket.rs
pub fn process_frame_detection(
    image_bytes:   &[u8],
    face_model:    &mut Session,
    depresi_model: &mut Session,
    class_names:   &[&'static str],
) -> Result<FrameResult, Box<dyn std::error::Error + Send + Sync>> {

    tracing::debug!("Received {} bytes", image_bytes.len());

    // ── Decode gambar ─────────────────────────────────────────
    let img = image::load_from_memory(image_bytes)
        .map_err(|e| format!("Gagal decode gambar: {e}"))?;
    let (org_w, org_h) = img.dimensions();

    if org_w == 0 || org_h == 0 {
        return Err("Gambar memiliki dimensi 0".into());
    }
    tracing::debug!("Image size: {}x{}", org_w, org_h);

    // ── Pipeline 1: Face Detection ────────────────────────────
    let face_resized = letterbox_resize(&img, FACE_INPUT_SIZE);
    let face_tensor  = image_to_tensor(&face_resized, FACE_INPUT_SIZE, FACE_INPUT_SIZE);
    let face_input   = Value::from_array(face_tensor)?;
    let face_outputs = face_model.run(ort::inputs!["images" => face_input])?;

    let (_, face_raw) = face_outputs["output0"].try_extract_tensor::<f32>()?;
    let num_anchors   = 8400usize;
    let face_rows     = face_raw.len() / num_anchors;
    let face_slice    = face_raw.as_slice();
    let face_view     = ArrayView::from_shape((1, face_rows, num_anchors), face_slice)?;

    let mut face_detections: Vec<Detection> = Vec::new();
    for i in 0..num_anchors {
        let conf = face_view[[0, 4, i]];
        if conf < FACE_CONF_THRESH { continue; }
        let cx = face_view[[0, 0, i]];
        let cy = face_view[[0, 1, i]];
        let w  = face_view[[0, 2, i]];
        let h  = face_view[[0, 3, i]];
        face_detections.push(Detection {
            x1: cx - w / 2.0, y1: cy - h / 2.0,
            x2: cx + w / 2.0, y2: cy + h / 2.0,
            confidence: conf, class_id: 0,
        });
    }
    let final_faces = nms(face_detections, FACE_CONF_THRESH);

    // Faktor skala letterbox → koordinat asli
    let scale = (FACE_INPUT_SIZE as f32 / org_w as f32)
        .min(FACE_INPUT_SIZE as f32 / org_h as f32);
    let x_pad = (FACE_INPUT_SIZE as f32 - org_w as f32 * scale) / 2.0;
    let y_pad = (FACE_INPUT_SIZE as f32 - org_h as f32 * scale) / 2.0;

    if final_faces.is_empty() {
        return Ok(FrameResult { faces: vec![], width: org_w, height: org_h });
    }

    // ── Pipeline 2: Depresi — batch semua crop sekaligus ─────
    //
    // Kumpulkan tensor [1, 3, 128, 128] per wajah → concat jadi
    // [N, 3, 128, 128] → satu kali inference.
    // Jauh lebih efisien dari N kali inference serial.

    let mut tensors:    Vec<Array4<f32>> = Vec::new();
    let mut face_boxes: Vec<(u32, u32, u32, u32)> = Vec::new(); // x1,y1,w,h original

    for face in &final_faces {
        let x1_a = ((face.x1 - x_pad) / scale).max(0.0) as u32;
        let y1_a = ((face.y1 - y_pad) / scale).max(0.0) as u32;
        let x2_a = ((face.x2 - x_pad) / scale).min(org_w as f32) as u32;
        let y2_a = ((face.y2 - y_pad) / scale).min(org_h as f32) as u32;
        let w_a  = x2_a.saturating_sub(x1_a);
        let h_a  = y2_a.saturating_sub(y1_a);
        if w_a == 0 || h_a == 0 { continue; }

        let crop = square_crop_with_padding(&img, x1_a, y1_a, w_a, h_a, org_w, org_h);
        let resized = crop
            .resize_exact(DEPRESI_INPUT_SIZE, DEPRESI_INPUT_SIZE, FilterType::Triangle)
            .into_rgb8();
        let tensor = image_to_tensor(
            &DynamicImage::ImageRgb8(resized),
            DEPRESI_INPUT_SIZE,
            DEPRESI_INPUT_SIZE,
        );
        tensors.push(tensor);
        face_boxes.push((x1_a, y1_a, w_a, h_a));
    }

    if tensors.is_empty() {
        return Ok(FrameResult { faces: vec![], width: org_w, height: org_h });
    }

    // Concat batch: [N, 3, 128, 128]
    let n = tensors.len();
    let views: Vec<_> = tensors.iter().map(|t| t.view()).collect();
    let batch = ndarray::concatenate(Axis(0), &views)?;

    // Satu kali inference untuk semua wajah
    let batch_input   = Value::from_array(batch)?;
    let dep_outputs   = depresi_model.run(ort::inputs!["images" => batch_input])?;
    let (_, dep_raw)  = dep_outputs["output0"].try_extract_tensor::<f32>()?;

    // dep_raw shape: [N, num_classes] — flatten dan potong per-wajah
    let num_classes = dep_raw.len() / n;
    let dep_slice   = dep_raw.as_slice();

    // ── Susun hasil ───────────────────────────────────────────
    let mut annotations: Vec<FaceAnnotation> = Vec::with_capacity(n);

    for (i, &(x1, y1, w, h)) in face_boxes.iter().enumerate() {
        let offset = i * num_classes;
        let scores = &dep_slice[offset..offset + num_classes];

        let (best_cls, &best_conf) = scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(Ordering::Equal))
            .unwrap_or((0, &0.0));

        // Softmax kalau output adalah logit (ada nilai < 0 atau > 1)
        let is_logit = scores.iter().any(|&v| v < 0.0 || v > 1.0);
        let conf_pct = if is_logit {
            let max_v = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&x| (x - max_v).exp()).collect();
            let sum: f32 = exps.iter().sum();
            (exps[best_cls] / sum) * 100.0
        } else {
            best_conf * 100.0
        };

        let label = class_names.get(best_cls).copied().unwrap_or("unknown");

        annotations.push(FaceAnnotation {
            x: x1 as f32,
            y: y1 as f32,
            w: w as f32,
            h: h as f32,
            label: label.to_string(),
            confidence: conf_pct,
        });
    }

    Ok(FrameResult {
        faces:  annotations,
        width:  org_w,
        height: org_h,
    })
}

// ─── Helper functions ─────────────────────────────────────────

pub fn get_depression_classes() -> Vec<&'static str> {
    vec!["0_tidak_depresi", "1_rendah", "2_sedang", "3_tinggi"]
}

fn square_crop_with_padding(
    img: &DynamicImage,
    x1: u32, y1: u32, w: u32, h: u32,
    org_w: u32, org_h: u32,
) -> DynamicImage {
    let cx        = x1 + w / 2;
    let cy        = y1 + h / 2;
    let max_side  = w.max(h) as f32;
    let crop_size = ((max_side * FACE_CROP_PADDING) as u32)
        .min(org_w).min(org_h);
    let half   = crop_size / 2;
    let crop_x = cx.saturating_sub(half).min(org_w.saturating_sub(crop_size));
    let crop_y = cy.saturating_sub(half).min(org_h.saturating_sub(crop_size));
    img.crop_imm(crop_x, crop_y, crop_size, crop_size)
}

fn letterbox_resize(img: &DynamicImage, target: u32) -> DynamicImage {
    let (w, h)  = img.dimensions();
    let scale   = (target as f32 / w as f32).min(target as f32 / h as f32);
    let new_w   = (w as f32 * scale).round() as u32;
    let new_h   = (h as f32 * scale).round() as u32;
    let resized = img.resize_exact(new_w, new_h, FilterType::Triangle).into_rgb8();
    let mut canvas = ImageBuffer::from_pixel(target, target, Rgb([114u8, 114, 114]));
    let x_off = (target.saturating_sub(new_w)) / 2;
    let y_off = (target.saturating_sub(new_h)) / 2;
    image::imageops::overlay(&mut canvas, &resized, x_off as i64, y_off as i64);
    DynamicImage::ImageRgb8(canvas)
}

fn image_to_tensor(img: &DynamicImage, width: u32, height: u32) -> Array4<f32> {
    let total = (width * height) as usize;
    let mut r = Vec::with_capacity(total);
    let mut g = Vec::with_capacity(total);
    let mut b = Vec::with_capacity(total);
    for pixel in img.to_rgb8().pixels() {
        r.push(pixel[0] as f32 / 255.0);
        g.push(pixel[1] as f32 / 255.0);
        b.push(pixel[2] as f32 / 255.0);
    }
    let mut flat = r;
    flat.extend(g);
    flat.extend(b);
    Array4::from_shape_vec((1, 3, height as usize, width as usize), flat).unwrap()
}

fn nms(mut detections: Vec<Detection>, iou_thresh: f32) -> Vec<Detection> {
    if detections.is_empty() { return Vec::new(); }
    detections.sort_by(|a, b| {
        b.confidence.partial_cmp(&a.confidence).unwrap_or(Ordering::Equal)
    });
    let mut keepers: Vec<Detection> = Vec::new();
    while !detections.is_empty() {
        let best = detections.remove(0);
        detections.retain(|d| calculate_iou(&best, d) < iou_thresh);
        keepers.push(best);
    }
    keepers
}

fn calculate_iou(a: &Detection, b: &Detection) -> f32 {
    let ix1   = a.x1.max(b.x1); let iy1 = a.y1.max(b.y1);
    let ix2   = a.x2.min(b.x2); let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let union = (a.x2 - a.x1) * (a.y2 - a.y1)
              + (b.x2 - b.x1) * (b.y2 - b.y1)
              - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}