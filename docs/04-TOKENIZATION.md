# Numerical and discrete tokenization (normative)

Greek tokenization remains an explicit experimental path. Do not decimal-to-text tokenize or quantize away exact market prices for execution. Represent a surface with learned continuous tokens and optional discrete IDs; levels maintain provenance and be replaceable.

## Interfaces
```python
class Tokenizer(Protocol):
    def fit(self, train_iter, *, train_manifest, seed: int): ...
    def transform(self, snapshot_batch) -> TokenBatch: ...
    def manifest(self) -> dict: ...
```
TokenBatch fields: values float32[B,T,R,M,E,C], mask bool same; context float32[B,T,12] and context_mask; asset_id int64[B], decision_ts int64[B,T]; optional patch_ids int64[B,T,32] (PAD=0, UNK=1, codebook IDs >=2); version, train_hash, feature_version. Masked values zero; no hidden labels. All fitted objects recorded per fold.

## T0 continuous patch representation (primary)
Surface fixed order R,M,E,C. Nonoverlapping patch spans 4 moneyness x 2 expiry x 16 channels, 8 cells *16=128 numeric, append 128 masks => 256 features. 2 rights x 4 moneyness groups x 4 expiry groups=32 patches per snapshot, order right then moneyness then expiry. Apply Linear(256,128), GELU, Linear(128,128); add learned right, patch m and patch e embeddings (dim 128); zero invalid patches, masked mean pooling (all-invalid => learned missing-surface embedding with explicit availability flag). A patch valid when ANY economics-relevant valid numeric feature (exclude cell-count-only). Global/context 12 values + 12 masks -> Linear(24,128), GELU. Concatenate pooled surface, context and learned 16-d asset vector + 1 availability flag; linear 273->128 + LayerNorm. Asset vector optional, universal variant zero it. No attention over raw contract sequence yet. One token per asset per time step after fusion; optional detailed patch embeddings retained. Independent Greek-only branch / attention across Greeks deferred to ablation; expensive 3D tubelets not needed until positive evidence.

## T1 human bins baseline
For each valid patch channel, training-only empirical quantile thresholds [0.1,0.3,0.5,0.7,0.9] of valid patch means. Encode low..high ordinal 0..5, separate missing; ties deterministic searchsorted right. Generate discrete feature tokens with channel, patch position, bucket; do not replace numeric model except explicit ablation. Use embedding sum/pooling to match 128-d capacity. Audit bin frequencies/coverage and ties, compare training/test shifts. This tests hand-engineered discrete vocabulary, not causal economic effects.

## T2 learned discrete codes
Fit KMeans (scikit-learn MiniBatchKMeans, seeds and exact row sample fixed, k=64 first, then 256 only preregistered) to training-only normalized patch vectors with masks appended; only valid patches, scale mask block separately fixed (0.25); sample balanced across assets and sessions, max 100k patches. Distances Euclidean; use same normalization on transform; code IDs index+2; all-missing PAD, distance above training 99th percentile assigned UNK (record). Compare token-only representation vs continuous+embedding and continuous baseline under matched input, budget, output and split. No target-column clustering. Report occupancy, entropy, dead codes (<0.1% train usage), out-of-distribution fraction, reconstruction distortion and downstream skill. Code meanings inferred by training examples (describe observational associations only). Fitting codebook to entire history leaks test information; fold-specific fit mandatory. Semantic ID not globally stable; version namespace.
Optional after M07: cluster frozen JEPA embeddings (128-d) using same fold policy for market-state memory and retrieval, VQ-VAE only if T2 useful. Learned vector quantizer commitment loss ||sg[z]-e||²+beta||z-sg[e]||² with beta=.25, straight-through z+sg[e-z]; track utilization and reconstruction of masked channels; must not alter JEPA default or bypass collapse safeguards. No assumption quantization improves forecasting.

## Tests
Enumerate 2x16x8 grid sentinel values to verify patch mapping and inverse. Verify PAD/UNK, all invalid no NaN, deterministic fit/hash, unseen future extremes do not change thresholds/centroids, no gradients into code assignment, no centroids fit on test. Compare flattened raw and patch-based model on identical surface partitions. Downstream retrieval always excludes self, overlaps and future candidates. Negative results preserved.
