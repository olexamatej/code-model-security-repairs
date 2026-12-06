# CPU reanalysis of repair directions

This reanalysis averages paired scores across fixed depth bands, decomposes
the final-site projection into residual block increments, and compares native
binary decisions with continuous paired ordering. The compared datasets were
already examined. Separately identified test rows are included alongside
mixed-split results.

- [Paired ordering and native classification](tables/unified_detector_benchmark.csv)
- [Cross-mechanism transfer by readout](tables/depth_band_sqli_r5.csv)
- [Conversion relevance control](tables/depth_band_sqli_r5_relevance.csv)
- [Historical repair versus placebo results](tables/depth_band_n4_placebo.csv)
- [Per-block projection gaps](tables/n4_block_summary.csv)
- [Depth-band figure](figures/depth_band_transfer.pdf) and [block decomposition figure](figures/block_placebo_attribution.pdf)

The tables were regenerated locally from the archived activations. To regenerate
the analysis, point `--root` at a directory containing the project caches under
`runs/`. The expected relative paths are specified in
[the script](analyze_upgrades_cpu.py). The latter takes the archived r5 v1/v2 caches,
the N3/N4/N5 extraction outputs, and each model's margins run as inputs. The
large caches and the underlying code are held with the experiment records.

```sh
python -m pip install -r finalization/analysis/requirements.txt
python finalization/analysis/analyze_upgrades_cpu.py --root /path/to/cache-root --output /path/to/output
```
