#![no_main]

libfuzzer_sys::fuzz_target!(|case: muninn_fuzz::wal::WalCase| {
  muninn_fuzz::wal::wal(&case);
});
