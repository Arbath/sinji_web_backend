use axum::{
    extract::{State, WebSocketUpgrade},
    extract::ws::{Message, WebSocket},
    response::Response,
};
use tracing::{debug, error, info};

use crate::{service::yolo_detection::process_frame_detection, state::{AppState, YoloModels}};
use crate::service::yolo::process_frame;

pub async fn ws_hand(
    State(state): State<AppState>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

async fn handle_ws(mut socket: WebSocket, state: AppState) {
    info!("WebSocket client connected");

    while let Some(msg) = socket.recv().await {
        let msg = match msg {
            Ok(m)  => m,
            Err(_) => { info!("WebSocket disconnected"); return; }
        };

        // Hanya proses pesan Binary
        let image_bytes = match msg {
            Message::Binary(b) => b,
            Message::Close(_)  => { info!("Client closed connection"); return; }
            _ => continue, // abaikan Text / Ping / Pong
        };

        // Jalankan inferensi di thread blocking agar tidak memblok Tokio runtime
        let state_clone = state.clone();
        let result = tokio::task::spawn_blocking(move || {
            let mut models = state_clone.models.blocking_lock();

            // Destructure field-field yang dibutuhkan lebih dulu
            let YoloModels { face_model, depresi_model, class_names } = &mut *models;

            process_frame(
                &image_bytes,
                face_model,
                depresi_model,
                class_names,
            )
        }).await;

        match result {
            Ok(Ok(jpeg_bytes)) => {
                if socket.send(Message::Binary(jpeg_bytes.into())).await.is_err() {
                    error!("Gagal mengirim respons ke client");
                    return;
                }
            }
            Ok(Err(e)) => {
                error!("Inferensi gagal: {}", e);
                // Kirim pesan error text agar client tahu
                let _ = socket.send(Message::Text(
                    format!("error: {}", e).into()
                )).await;
            }
            Err(e) => {
                error!("spawn_blocking panic: {}", e);
                return;
            }
        }
    }
}

pub async fn yolo_detection(
    State(state): State<AppState>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.on_upgrade(move |socket| handle_yolo_detection(socket, state))
}
 
async fn handle_yolo_detection(mut socket: WebSocket, state: AppState) {
    info!("WebSocket client connected");
 
    while let Some(msg) = socket.recv().await {
        let msg = match msg {
            Ok(m)  => m,
            Err(_) => { info!("WebSocket disconnected"); return; }
        };
 
        let image_bytes = match msg {
            Message::Binary(b) => b,
            Message::Close(_)  => { info!("Client closed connection"); return; }
            _ => continue,
        };
 
        // Jalankan inference di thread blocking agar tidak memblok Tokio runtime
        let state_clone = state.clone();
        let result = tokio::task::spawn_blocking(move || {
            let mut models = state_clone.models.blocking_lock();
            let YoloModels { face_model, depresi_model, class_names } = &mut *models;
            process_frame_detection(&image_bytes, face_model, depresi_model, class_names)
        }).await;
 
        match result {
            Ok(Ok(frame_result)) => {
                // Serialize FrameResult ke JSON — ukuran ~200 bytes vs ~50KB JPEG
                match serde_json::to_string(&frame_result) {
                    Ok(json) => {
                        debug!(
                            "Mengirim {} wajah | {}x{}",
                            frame_result.faces.len(),
                            frame_result.width,
                            frame_result.height
                        );
                        if socket.send(Message::Text(json.into())).await.is_err() {
                            error!("Gagal mengirim respons ke client");
                            return;
                        }
                    }
                    Err(e) => {
                        error!("Gagal serialize JSON: {}", e);
                        let _ = socket.send(Message::Text(
                            format!("{{\"error\":\"serialize gagal: {}\"}}", e).into()
                        )).await;
                    }
                }
            }
            Ok(Err(e)) => {
                error!("Inferensi gagal: {}", e);
                let _ = socket.send(Message::Text(
                    format!("{{\"error\":\"{}\"}}", e).into()
                )).await;
            }
            Err(e) => {
                error!("spawn_blocking panic: {}", e);
                return;
            }
        }
    }
}
 