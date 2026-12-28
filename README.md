# treegptq: fewer bits for your fitted trees

Post-training quantization for fitted tree ensembles. Bring your trained
XGBoost or scikit-learn model, get back the same model with leaf values on
a low-bit grid, a compact `.tgq` artifact, and a report stating exactly how much
space you saved and how much accuracy it cost.

The method adapts GPTQ's error-compensation idea from LLM quantization to
additive tree models: trees are quantized in ensemble order, and each tree's
leaf values are adjusted to cancel the accumulated quantization error of its
predecessors before being quantized themselves. No retraining. A calibration
sample and seconds of CPU.

## Quickstart

```python
import treegptq as tq

# model: a fitted xgboost.Booster / XGBRegressor / XGBClassifier (binary),
#        sklearn RandomForestRegressor, or GradientBoostingRegressor
qmodel, report = tq.quantize(model, X_cal, y_cal, bits=3,
                             X_eval=X_test, y_eval=y_test)
print(report.summary())

qmodel.predict(X)        # same class as your model; your pipeline unchanged

assert report.save("model.tgq") == report.bytes_after
ir = tq.load("model.tgq"); ir.predict(X)    # numpy-only inference
```

`sweep()` produces the full method-by-bits frontier on held-out data so the
size/accuracy trade is a table, not a guess. Run `quantize()` at the chosen
setting to keep a compressed snapshot. `report.save()` writes that snapshot
even if you later edit the native model. The separate `tq.save(native, ...,
X_ref=...)` converts again, checks the base margin, and has no codebook
metadata. Its size can differ and conversion can fail the margin check.

## Methods

`rtn`, `rtn_global` (uniform grids), `kmeans`, `wkmeans` (global codebooks,
the latter weighted by calibration traffic times hessian mass), `gptq`
(sequential error compensation, stability-clipped), `gptq_cb` (compensation
onto the weighted codebook), `gptq_alloc` (compensation plus per-tree bit
allocation). Bits specify grid resolution. Uniform
grids store float32 leaves, and global codebooks store integer indices.
The file size includes the tree structure and compression.

In the [saved runs](benchmarks/results_full.csv), compensation reduced excess
loss versus rounding in all ten 2- and 3-bit comparisons. Subtract the
full-precision score from each score (RMSE for regression, log loss for
classification), then divide the rounding excess by the compensated excess.

| Dataset and model | 2 bits | 3 bits |
| --- | ---: | ---: |
| California forest | 177.44 | 9.04 |
| California XGBoost | 25.02 | 3.09 |
| Cover type XGBoost | 19.44 | 2.84 |
| Friedman forest | 49.55 | 5.54 |
| Friedman XGBoost | 1.73 | 1.71 |

The largest ratio comes from a small denominator. At 2 bits the California
forest's RMSE rose from 0.541234 by 0.050414 with rounding and 0.000284
with compensation. These are single splits at equal nominal bits. At a
similar byte budget, truncating the ensemble beat 3-bit compensation on
California and Friedman XGBoost and lost on the other three comparisons.

For California XGBoost at 3 bits, RMSE rose from 0.4582 to 0.4641.
The 187,208-byte artifact was 2.96× smaller than the compressed native
model (553,720 bytes) and 1.39× smaller than the float32 artifact
(260,832 bytes). Scores use the in-memory representation before export.
The archived runs predate tie-aware AUC, full container accounting for
float16, and preservation of double-precision sklearn thresholds.
Treat those AUC and size columns as historical.

## Design

- One IR, thin adapters. Vector-valued leaves in the IR from day one so
  multiclass lands without a rewrite.
- Patch-back, not a new runtime: `quantize()` returns your model's own class
  with quantized values written into it. Inference code, latency, and serving
  paths are untouched.
- The report is the product: bytes before/after (both post-compression) and
  task metrics when evaluation data are supplied.

## Supported (v0.1)

xgboost `reg:squarederror` and `binary:logistic`; sklearn
`RandomForestRegressor` and `GradientBoostingRegressor`. Roadmap: LightGBM,
HistGradientBoosting, multiclass, threshold quantization, pruning and
distillation baselines for matched-byte comparisons, CatBoost, EBM.

## License

MIT
