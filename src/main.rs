use axum::serve;
use dotenvy::dotenv;
use sinji::{config::Config, routes::create_app, state::AppState};
use tracing::{error, info};

#[tokio::main]
async fn main() {
    dotenv().ok();
    let config = Config::init();
    tracing_subscriber::fmt().with_target(false).with_max_level(config.log_level).compact().init();

    let state = AppState::new(config.clone());

    run_axum_server(state, &config).await;
}

async fn run_axum_server(state: AppState, config: &Config) {
    let addr = format!("0.0.0.0:{}", config.port);
    let app = create_app(state);
    
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            error!("Failed to bind port {}: {:?}", config.port, e);
            return;
        }
    };

    info!("Axum Server listening on {}", addr);
    info!("Log level: {}", config.log_level);

    if let Err(e) = serve(listener, app).await {
        error!("Fatal Server Error: {:?}", e);
    }
}