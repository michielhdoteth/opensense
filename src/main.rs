//! Native `openvision` executable.

#[tokio::main]
async fn main() {
    let code = openvision::cli::run().await;
    std::process::exit(code);
}
