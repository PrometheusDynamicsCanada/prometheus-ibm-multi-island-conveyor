# Data Dictionary (`prometheus-ibm-multi-island-conveyor`)

- `data/ALL_153_IBM_CONVEYOR_CAMPAIGN_JOBS_LEDGER.csv`: Flat 153-row hardware receipt ledger with `hardware_job_id`, `campaign_stage`, `backend`, `workload_key`, `compiler_arm`, `physical_pubs`, `distinct_islands_visited`, `physical_shots`, `settled_resource_units`, `qpu_seconds`, `compiled_2q_gates`, `compiled_depth`, `bhattacharyya_fb`, `kl_divergence_bits`, and `stream_archive_sha256`.
- `data/SANITIZED_CAMPAIGN_STAGE_LEDGERS.json`: Structured JSON stage records containing all distributional observables (`fb`, `fh`, `kl_bits`, `tvd`, `hop`, `xeb`, `shannon_entropy_bits`, `ideal_shannon_entropy_bits`) and anonymized Stage 4 island trajectory aliases (`Island_1` .. `Island_7`).
- `data/LOGICAL_BENCHMARK_WORKLOADS.json`: Unrouted logical OpenQASM 2.0 benchmark circuits (`8Q` to `22Q`) and SHA-256 digests for independent noiseless `Statevector` reference verification.
- `data/streams/<job_id>.json.gz`: Chronological per-shot bitstring archives (`pub_bitstrings`) and exact per-PUB histograms (`pub_counts`) for all `153` completed IBM Heron jobs (`300` PUBs, `3,779,712` physical shots).
