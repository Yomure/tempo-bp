# Gross-code saved-return supplement

`BB144-single-path.npz` contains the saved shot IDs, convergence flags, logical-correctness flags and iteration counts used by current Figure 2c,d. Its arrays were extracted from the frozen BB and Relay-BP-1 archives with the original receipt-aware loader. The accompanying JSON records the array-file SHA-256, source archive SHA-256 values, source archive sizes and the source cell for each record.

The public loader verifies the NPZ digest and archive identities. It then checks every included cohort against the published aggregate counts, invalid and logical-failure split, mean, linear 99th percentile and saved convergence budgets. The loader reads this small supplement directly.
