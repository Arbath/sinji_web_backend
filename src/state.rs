use std::sync::Arc;

use crate::{config::Config, service::yolo::get_depression_classes};
use tokio::sync::Mutex;
use ort::{
    session::{Session, builder::GraphOptimizationLevel}
};

pub struct YoloModels {
    pub face_model:    Session,
    pub depresi_model: Session,
    pub class_names:   Vec<&'static str>,
}

#[derive(Clone)]
pub struct AppConfig {
    pub db_url: String,
    pub jwt_secret: String
}

#[derive(Clone)]
pub struct AppState {
    pub app_config: Arc<AppConfig>,
    pub models: Arc<Mutex<YoloModels>>,
}

impl AppState {
    pub fn new(config: Config) -> Self {
        let app_config = Arc::new(AppConfig {
            db_url: config.db_url,
            jwt_secret: config.jwt_secret
        });
        let (face_model, depresi_model) = load_models()
            .expect("Gagal load model ONNX");

        let models = Arc::new(Mutex::new(YoloModels {
            face_model,
            depresi_model,
            class_names: get_depression_classes(),
        }));
    
    Self {
        app_config,
        models
    }
    }
}

// ─── Inisialisasi model (dipanggil sekali di main) ────────────
pub fn load_models() -> Result<(Session, Session), Box<dyn std::error::Error>> {
    ort::init().with_name("Dual_YOLO_Pipeline").commit();

    let face_model = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?
        // Simpan hasil optimasi ke file cache
        .with_optimized_model_path("yolov8_face_optimized.onnx")?
        .commit_from_file("yolov8_face.onnx")?;

    let depresi_model = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?
        .with_optimized_model_path("yolov8s_depresi_optimized.onnx")?
        .commit_from_file("yolov8s_depresi_best.onnx")?;

    Ok((face_model, depresi_model))
}