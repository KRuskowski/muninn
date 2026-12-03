#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
  muninn_fuzz::mcp::mcp(data);
});
