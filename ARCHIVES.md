# R4 classical control archives

The 2026-12-09 delivery pairs the current MuJoCo controller with the 35 N·m ONNX export in `exports/isaacsim-onnx-leg35`. The MuJoCo climb state machine continues monitoring wheel contact and uses its existing stage timeouts and standing criteria.

The [2026-12-09 release](https://github.com/HAN011/wheelleg-classical-control/releases/tag/r4-baselines-20261209) contains thirteen historical simulation snapshots and two current delivery packages. Each archive has a unique portable directory name. Original file contents and relative paths below that directory are preserved.

Download the desired archive, `archive-index.json`, and `SHA256SUMS`. Match the archive SHA-256 to the checksum before extracting. The index records a digest for every archived regular file, including historical snapshots that had pre-existing discrepancies in an inherited source manifest.
