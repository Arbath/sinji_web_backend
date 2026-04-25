use std::env;
use tracing::Level;

#[derive(Clone)]
pub struct Config{
    pub port: u16,
    pub jwt_secret: String,
    pub db_url: String,
    pub log_level: Level
}

impl Config {
    pub fn init()-> Config {
        let port_str = env::var("APP_PORT").unwrap_or_else(|_| "8000".to_string());
        let port = port_str.trim().parse::<u16>().expect(&format!("Invalid APP_PORT: '{}'", port_str));
        let jwt_secret = env::var("JWT_SECRET").expect("JWT_SECRET requered!");
        let db_url = env::var("DATABASE_URL").expect("DATABASE_URL requered!");
        let log_level_str = env::var("LOG_LEVEL").unwrap_or_else(|_| "INFO".to_string()).to_uppercase();

        let log_level = match log_level_str.as_str() {
            "TRACE" => Level::TRACE,
            "DEBUG" => Level::DEBUG,
            "WARN" => Level::WARN,
            "ERROR" => Level::ERROR,
            _ => Level::INFO
        };

        Config { port, jwt_secret, db_url, log_level }
    }
}