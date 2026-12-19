# netcdf-rust fuzz harness

Standalone `cargo-fuzz` crate (excluded from the root workspace, wheels and
default CI builds). Every target caps the input size and the number of
elements it materialises so a single iteration stays bounded.

```bash
cargo install cargo-fuzz
cargo +nightly fuzz run fuzz_netcdf_open_and_read -- -max_len=65536 -rss_limit_mb=2048
```

Targets: `fuzz_hdf5_open_and_read`, `fuzz_netcdf_open_and_read`,
`fuzz_classic_cdf_parse`, `fuzz_hdf5_filters`, `fuzz_nc4_mutated_roundtrip`.
