//! Qwen4-35B-A3B inference on Apple Silicon: Rust + MLX + hand-written Metal kernels.

pub mod dashboard;
pub mod discover;
pub mod engine;
pub mod gguf;
pub mod grammar;
pub mod gui;
pub mod kernels;
pub mod kv_store;
pub mod model;
pub mod mx;
pub mod quant;
pub mod sam;
pub mod sampler;
pub mod selftest;
pub mod server;
pub mod tokenizer;
pub mod usage;
pub mod vision;
