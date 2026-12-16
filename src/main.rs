//! Native `opensense` executable.

#[tokio::main]
async fn main() {
    let code = opensense::cli::run().await;
    std::process::exit(code);
}
