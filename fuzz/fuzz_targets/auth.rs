#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
  muninn_fuzz::auth::auth(data);
});
