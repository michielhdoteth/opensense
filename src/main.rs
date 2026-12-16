//! Native `opense` executable.

#[tokio::main]
async fn main() {
    let code = opense::cli::run().await;
    std::process::exit(code);
}
