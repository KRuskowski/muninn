//! Fuzz harnesses for muninn, shared by the libFuzzer targets in
//! `fuzz_targets/` and the seed generator in `examples/seeds.rs`.
//!
//! The contract every harness checks: bad bytes, in a file or in a
//! request, produce an error, never a panic, a hang or unbounded memory.
//! Where an input is accepted, the harness also uses the result (search,
//! look up, merge, write back) so that lazily read data is reached too.

pub mod auth;
pub mod engine;
pub mod files;
pub mod json;
pub mod mcp;
pub mod seeds;
pub mod server;
pub mod util;
pub mod wal;
