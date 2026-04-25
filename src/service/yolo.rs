use ort::{
    session::{Session},
    value::Value,
};
use ndarray::{Array4, ArrayView3};
use image::{
    imageops::FilterType, DynamicImage, GenericImageView,
    ImageBuffer, Rgb, ImageFormat,
};
use imageproc::drawing::{draw_hollow_rect_mut, draw_text_mut};
use imageproc::rect::Rect;
use ab_glyph::{FontRef, PxScale};
use as_slice::AsSlice;
use std::cmp::Ordering;
use std::io::Cursor;

// ─── Konstanta ───────────────────────────────────────────────
const FACE_INPUT_SIZE:  u32 = 640;
const DEPRESI_INPUT_SIZE: u32 = 128;
const FACE_CONF_THRESH: f32 = 0.45;
const FACE_CROP_PADDING: f32 = 1.35;

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct Detection {
    x1: f32, y1: f32, x2: f32, y2: f32,
    confidence: f32,
    class_id: usize,
}

// ─── Fungsi utama: terima bytes → kembalikan JPEG bytes ───────
pub fn process_frame(
    image_bytes: &[u8],
    face_model:    &mut Session,
    depresi_model: &mut Session,
    class_names:   &[&'static str],
) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
        // Debug: cek ukuran bytes yang diterima
    tracing::debug!("Received {} bytes", image_bytes.len());

    // Coba guess format dari magic bytes
    let format = image::guess_format(image_bytes)
        .map_err(|e| format!("Format tidak dikenali: {e}"))?;
    tracing::debug!("Detected image format: {:?}", format);

    let img = image::load_from_memory(image_bytes)
        .map_err(|e| format!("Gagal decode gambar: {e}"))?;

    let (org_w, org_h) = img.dimensions();
    tracing::debug!("Image size: {}x{}", org_w, org_h);
    

    // Pastikan gambar tidak kosong
    if org_w == 0 || org_h == 0 {
        return Err("Gambar memiliki dimensi 0".into());
    }

    // 1. Decode binary → DynamicImage
    let img = image::load_from_memory(image_bytes)?;
    // let _ = img.save("Debug_Image.jpeg");
    let (org_w, org_h) = img.dimensions();

    // ── Pipeline 1: Face Detection ────────────────────────────
    let face_resized = letterbox_resize(&img, FACE_INPUT_SIZE);
    let face_tensor  = image_to_tensor(&face_resized, FACE_INPUT_SIZE, FACE_INPUT_SIZE);
    let face_input   = Value::from_array(face_tensor)?;
    let face_outputs = face_model.run(ort::inputs!["images" => face_input])?;

    let (_, face_raw) = face_outputs["output0"].try_extract_tensor::<f32>()?;
    let num_anchors = 8400usize;
    let face_rows   = face_raw.len() / num_anchors;
    let face_slice  = face_raw.as_slice();
    let face_view   = ArrayView3::from_shape((1, face_rows, num_anchors), face_slice)?;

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

    // Siapkan canvas output untuk anotasi
    let mut output_img = img.to_rgb8();

    // Load font untuk anotasi
    let font_data = std::fs::read("DejaVuSans.ttf")?;
    let font = FontRef::try_from_slice(&font_data)?;

    // ── Pipeline 2: Klasifikasi Depresi per Wajah ─────────────
    for face in &final_faces {
        let x1_asli = ((face.x1 - x_pad) / scale).max(0.0) as u32;
        let y1_asli = ((face.y1 - y_pad) / scale).max(0.0) as u32;
        let x2_asli = ((face.x2 - x_pad) / scale).min(org_w as f32) as u32;
        let y2_asli = ((face.y2 - y_pad) / scale).min(org_h as f32) as u32;

        let w_asli = x2_asli.saturating_sub(x1_asli);
        let h_asli = y2_asli.saturating_sub(y1_asli);
        if w_asli == 0 || h_asli == 0 { continue; }

        let face_crop = square_crop_with_padding(
            &img, x1_asli, y1_asli, w_asli, h_asli, org_w, org_h,
        );
        let depresi_resized = face_crop
            .resize_exact(DEPRESI_INPUT_SIZE, DEPRESI_INPUT_SIZE, FilterType::Triangle)
            .into_rgb8();

        let depresi_dyn    = DynamicImage::ImageRgb8(depresi_resized);
        let depresi_tensor = image_to_tensor(&depresi_dyn, DEPRESI_INPUT_SIZE, DEPRESI_INPUT_SIZE);
        let depresi_input  = Value::from_array(depresi_tensor)?;
        let depresi_outputs = depresi_model.run(ort::inputs!["images" => depresi_input])?;

        let (_, dep_raw) = depresi_outputs["output0"].try_extract_tensor::<f32>()?;
        let scores = dep_raw.as_slice();

        let mut best_conf = f32::NEG_INFINITY;
        let mut best_cls  = 0usize;
        for (i, &s) in scores.iter().enumerate() {
            if s > best_conf { best_conf = s; best_cls = i; }
        }

        let is_logit = scores.iter().any(|&v| v < 0.0 || v > 1.0);
        let conf_pct = if is_logit {
            let max_v = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&x| (x - max_v).exp()).collect();
            let sum: f32 = exps.iter().sum();
            (exps[best_cls] / sum) * 100.0
        } else {
            best_conf * 100.0
        };

        let label  = class_names.get(best_cls).copied().unwrap_or("unknown");
        let weight = map_depression_weight(label);
        let color  = depression_color(weight);

        // Gambar bounding box
        draw_hollow_rect_mut(
            &mut output_img,
            Rect::at(x1_asli as i32, y1_asli as i32).of_size(w_asli, h_asli),
            color,
        );

        // Gambar label
        let display_text = format!("{} {:.0}%", label, conf_pct);
        let font_scale   = PxScale { x: 18.0, y: 18.0 };
        let text_y       = if y1_asli >= 22 { y1_asli - 22 } else { 0 };
        draw_text_mut(
            &mut output_img, color,
            x1_asli as i32, text_y as i32,
            font_scale, &font, &display_text,
        );
    }

    // Save Image
    // let img_to_save = output_img.clone();
    // std::thread::spawn(move || {
    //     let timestamp = chrono::Utc::now()
    //         .format("%Y%m%d_%H%M%S_%6f")
    //         .to_string();
    //     let path = format!("detections/frame_{}.jpg", timestamp);
        
    //     if let Err(e) = image::save_buffer(
    //         &path,
    //         &img_to_save,
    //         img_to_save.width(),
    //         img_to_save.height(),
    //         image::ColorType::Rgb8,
    //     ) {
    //         tracing::error!("Gagal simpan frame: {}", e);
    //     } else {
    //         tracing::debug!("Frame disimpan: {}", path);
    //     }
    // });
    
    // ── Encode hasil → JPEG bytes ──────────────────────────────
    let mut buf = Cursor::new(Vec::new());
    
    DynamicImage::ImageRgb8(output_img)
        .write_to(&mut buf, ImageFormat::Jpeg)?;

    Ok(buf.into_inner())
}


// ─── Helper functions (sama seperti sebelumnya) ───────────────

pub fn get_depression_classes() -> Vec<&'static str> {
    vec!["0_tidak_depresi", "1_rendah", "2_sedang", "3_tinggi"]
}

fn map_depression_weight(label: &str) -> i32 {
    match label {
        "0_tidak_depresi" => 0,
        "1_rendah"        => 1,
        "2_sedang"        => 2,
        "3_tinggi"        => 3,
        _                 => -1,
    }
}

fn depression_color(weight: i32) -> Rgb<u8> {
    match weight {
        0 => Rgb([0,   220,   0]),
        1 => Rgb([255, 220,   0]),
        2 => Rgb([255, 140,   0]),
        3 => Rgb([220,   0,   0]),
        _ => Rgb([150, 150, 150]),
    }
}

fn square_crop_with_padding(
    img: &DynamicImage,
    x1: u32, y1: u32, w: u32, h: u32,
    org_w: u32, org_h: u32,
) -> DynamicImage {
    let cx = x1 + w / 2;
    let cy = y1 + h / 2;
    let max_side  = w.max(h) as f32;
    let crop_size = ((max_side * FACE_CROP_PADDING) as u32)
        .min(org_w).min(org_h);
    let half   = crop_size / 2;
    let crop_x = cx.saturating_sub(half).min(org_w.saturating_sub(crop_size));
    let crop_y = cy.saturating_sub(half).min(org_h.saturating_sub(crop_size));
    img.crop_imm(crop_x, crop_y, crop_size, crop_size)
}

fn letterbox_resize(img: &DynamicImage, target: u32) -> DynamicImage {
    let (w, h) = img.dimensions();
    let scale  = (target as f32 / w as f32).min(target as f32 / h as f32);
    let new_w  = (w as f32 * scale).round() as u32;
    let new_h  = (h as f32 * scale).round() as u32;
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
    let ix1 = a.x1.max(b.x1); let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2); let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let union = (a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}