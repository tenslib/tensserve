//! Serves one model on this machine's own address: the least a program needs to embed the server.
//!
//! ```text
//!   cargo run --release --features cuda --example serve -- model.gguf [port]
//!   curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hi"}]}'
//! ```
//!
//! `tensrun serve` is the full program: names for models, settings, a Unix socket, an API key, an idle exit.

use std::path::Path;
use std::sync::Arc;

use tenslib::session::{Session, SessionOptions};
use tensserve::{Engine, Listener, Options, Server};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("usage: serve <model> [port]")?;
    let port = args.next().unwrap_or_else(|| "8080".to_string());
    let session = Session::open(Path::new(&model), SessionOptions::default())?;
    for warning in session.warnings() {
        eprintln!("warning: {warning}");
    }
    let name = Path::new(&model).file_stem().map_or(model.clone(), |n| n.to_string_lossy().into_owned());
    let server = Server::new(Arc::new(Engine::new(session, &name)), Options::default());
    let listener = Listener::tcp(&format!("127.0.0.1:{port}"))?;
    eprintln!("serving {name} at {}/v1", listener.address());
    server.serve(listener)?;
    Ok(())
}
