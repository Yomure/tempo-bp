# LP20 BP+OSD timing evidence

This directory contains the cost-stage records for the 20-shot BP+OSD+CS-10 timing point in main Figure 4e. The `summary.json`, `completed.json`, block receipts and NPZ files were extracted byte-for-byte from the original LP20 archive. `source.json` records the archive member prefix and original SHA-256 of every included member.

`manuscript/figscripts/extra_loaders.py` validates those member hashes, the per-block NPZ receipt hashes, unique shot identities, one-worker settings, the sample count, mean, median and total API seconds. It obtains the timing quantities from the saved returns. The figure's source-table timing values are checked against the same saved shots.
