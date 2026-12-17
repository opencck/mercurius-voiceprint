//! Start: settings, the models loaded in the background (health answers 503 meanwhile), the server, a stop on SIGTERM
//! and SIGINT. A bad setting stops the service with code 78 and names the variable, never its value.
// spec: services/voiceprint/BRIEF.md#как-устроено
// ref: services/parakeet/src/main.rs — the same order of start

use std::collections::HashMap;
use std::sync::Arc;

use mercurius_voiceprint::config::Settings;
use mercurius_voiceprint::http;
use mercurius_voiceprint::service::Service;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_target(false)
        .with_ansi(false)
        .init();
    let env: HashMap<String, String> = std::env::vars().collect();
    let settings = match Settings::from_env(&env) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("configuration error: {e}");
            std::process::exit(78);
        }
    };
    let port = settings.port;
    let service = Service::new(settings);
    load(service.clone());
    let listener = match tokio::net::TcpListener::bind(("0.0.0.0", port)).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cannot listen on port {port}: {e}");
            std::process::exit(1);
        }
    };
    tracing::info!(port, "listening");
    let served = axum::serve(listener, http::router(service))
        .with_graceful_shutdown(stop())
        .await;
    if let Err(e) = served {
        eprintln!("server stopped: {e}");
        std::process::exit(1);
    }
}

#[cfg(feature = "model")]
fn load(service: Arc<Service>) {
    tokio::task::spawn_blocking(move || {
        let started = std::time::Instant::now();
        match mercurius_voiceprint::model::load(service.settings()) {
            Ok(models) => {
                tracing::info!(seconds = started.elapsed().as_secs(), "models loaded");
                service.ready(models);
            }
            Err(e) => {
                tracing::error!(error = %e, "models not loaded");
                service.fail(e.split(':').next().unwrap_or("load").to_string());
            }
        }
    });
}

#[cfg(not(feature = "model"))]
fn load(service: Arc<Service>) {
    service.fail("built without the models".into());
}

async fn stop() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! { _ = ctrl_c => {}, _ = term => {} }
}
