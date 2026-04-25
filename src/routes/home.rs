use axum::{Router, routing::get};
use crate::{handler::websocket::{ws_hand, yolo_detection}, state::AppState};

async fn home() -> &'static str {
    "Sinji service is running..."
}

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/", get(home))
        .route("/ws", get(ws_hand))
        .route("/detection", get(yolo_detection))
}