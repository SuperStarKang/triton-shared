The mock vendor uses the built-in Python mock adapter.

It intentionally has no `libmock_pim_adapter.so`, so `TRITON_PIM_VENDOR=MOCK`
can exercise `PIMBackend`, `BinaryCatalog`, `PlanVerifier`, deterministic
measurements, and cache behavior without PIM hardware.
