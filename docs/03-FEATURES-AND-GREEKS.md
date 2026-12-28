# Feature and Greek construction (normative)
Goal: preserve observable dynamics of the entire chain rather than aggregate Greek values over incomparable strikes. V1 intentionally small. All features causal; scalers trained only on fold training rows.

## Pricing conventions and units
Option price V is per share. S spot, K strike, T actual year fraction (ACT/365F seconds/31536000 unless source explicitly declares other), volatility sigma decimal annualized, r/q continuous annual decimals. Preserve source model/clock/units. For European reference with positive S,K,T,sigma:
d1=(ln(S/K)+(r-q+sigma^2/2)T)/(sigma sqrt(T)); d2=d1-sigma sqrt(T)
C=S exp(-qT)N(d1)-K exp(-rT)N(d2)
P=K exp(-rT)N(-d2)-S exp(-qT)N(-d1)
delta=dV/dS, gamma=d²V/dS², vega=dV/dsigma (per 1.0 absolute vol), theta=-dV/dT (per calendar year passing holding spot/IV/r/q fixed), rho=dV/dr (per 1.0 absolute rate).
Gamma=exp(-qT)phi(d1)/(S sigma sqrt(T)); vega=S exp(-qT)phi(d1)sqrt(T). Signs for long calls/puts. Put delta typically negative. Never silently treat provider theta/day or vega per point as canonical: multiply *365 or *100 as appropriate after documented unit checks, do not guess. Keep long-contract values; position quantity sign and multiplier applied only in portfolio module.
Higher-order definitions: vanna=d²V/(dS dsigma), vomma=d²V/dsigma², charm=-d(delta)/dT, speed=d(gamma)/dS, color=-d(gamma)/dT, zomma=d(gamma)/dsigma. Use consistent units; defer as M15 ablation unless needed; central differences with relative bumps and convergence checks, one-sided only near boundary and mark unreliable. No derivative of rounded quote treated as analytic Greek. Clamp invalid IV inputs by masking, not silently modifying price.

Reference numerical tests (European zero rates, q=0,S=100,K=100,T=1,sigma=.2): call=put=7.9655674554, call delta=.5398278373, put delta=-.4601721627, gamma=.0198476274, vega=39.69525475, annual theta=-3.969525475. rho call=46.01721627, put=-53.98278373. Tolerance 1e-6 for analytic outputs per unit; finite differences relative 1e-3 away from singularities. Call-put parity C-P=S exp(-qT)-K exp(-rT); check monotonicity, convexity, long vega >=0, IV solver recovers sigma within 1e-5. IV bracketing Brent [1e-4,5] for European reference, reject no-root and price outside no-arbitrage bounds; never feed stale IV/zero-T. Tests at boundary T=0 return intrinsic payoff and Greeks invalid; don't assign arbitrary finite near-expiry values. Use QuantLib binomial/reference for American options with known point-in-time dividends and exercise style; European reference is diagnostic/approximation only, not production mark/fill for early-exercise instruments. Use actual vendor first-order values initially if conventions verified; if cannot match, mask Greek channels until fixed. For later local American IV, pin tree/calibration method, test refinement N=200,400,800, near-exercise cases, discrete dividends; decline if unknown. No source model assumed correct by default.

## Surface layout
For each asset/t, right R in [C,P], 16 fixed log spot-moneyness bins equally spaced edges -0.20 to +0.20 inclusive last endpoint, x=ln(K/S_t); 8 fixed TTE-day bins edges [0,1,3,7,14,21,30,45,60], upper last inclusive; interior intervals left closed/right open. V1 excludes expiry on session date (0DTE) and invalid T<=0, though bin 0 can include next-day fractional TTE. Store actual expiry and exact contracts independently. Use median of valid per-contract values within cell (unweighted, per feature). Each cell count, missing mask per feature, age, no interpolation/future leakage, and report missingness. Out-of-range contracts remain raw but not surface. No aggregation gives dealer position sign. Weighting by OI/volume optional separate ablation; OI is prior-day unsigned exposure only.

Surface value tensor [R=2, M=16, E=8, C=16], mask same bool. Channel order and transformations:
| i | Feature | transform per contract before median | valid |
|---:|---|---|---|
| 0 | mid relative | (bid+ask)/(2*S) | valid spot/quote |
| 1 | relative spread | (ask-bid)/mid | mid>0 |
| 2 | IV | sigma | valid vendor/model |
| 3 | delta | delta | valid |
| 4 | gamma scaled | S*gamma | valid |
| 5 | theta normalized daily | theta/(365*S) | valid |
| 6 | vega normalized | vega/S | valid |
| 7 | rho normalized | rho/S | valid |
| 8 | OI | log1p(OI) | available prior report |
| 9 | option interval trade volume | log1p(contracts) | known interval; zero only explicit no trades |
| 10 | quote depth proxy bid | log1p(bid_size) | quote size known |
| 11 | quote depth proxy ask | log1p(ask_size) | quote size known |
| 12 | quote age | log1p(age_seconds) | event time known |
| 13 | cell contract count | log1p(count) | identifiable chain coverage; otherwise mask |
| 14 | IV change | sigma_t - sigma_previous same contract | previous grid valid, same session |
| 15 | mid log change | ln(mid_t/mid_prev) | prior same contract/valid mid |

Channel 13 calculated once per cell, valid only when cell universe coverage known; actual empty known cell count=0 valid. For all other absent channels mask false. Exclude channels 3–7 for H2 IV-only condition; keep masks false and same architecture. H1 price-only sets whole surface mask false and disables surface branch, compare same dimensional/head budget. For price+quotes+IV allow channels 0–2,8–15, then add Greeks; run dedicated IV-only variant with channel 2 plus identical price/context to isolate information. Report correlations and mask coverage by modality.

## Context vector 12 (plus masks)
Order: log return 1 bar, 3 bars, 6 bars; trailing 12-bar realized variance (sum log returns²); log1p underlying 5-min volume, trailing 12-bar mean log1p volume, (high-low)/close, (close-open)/open, session elapsed fraction, sin(2pi*elapsed), cos(2pi*elapsed), days to next known earnings (masked if not sourced; V1 optional). No future session close price/volume. Use full lookback and same session, mask if unavailable. Context values from known bars only. Asset id lookup, explicit UNKNOWN=0. Future labels separate namespace. Price and volume not required to be discretized.

## Normalization
Fit per channel global robust median and IQR over valid training values only (equal sampling across symbols/days, deterministic seed). scale=max(IQR,1e-6), standardize and clip to [-8,8], replace invalid with zero AFTER scaling, append binary mask. Store train range/hash, counts, median, scale and clipping fractions. No test recalibration. If train channel entirely missing, keep mask false; record and reject unexpected semantics. Training sample masks used to decide loss coverage; V1 pre-register threshold >=25% populated surface cells with valid IV and quote, and sufficient underlying context; compare all methods on identical common set. Report coverage by asset/day and all-price-only denominator, avoiding selective reporting.

## Costs and efficiency
Precompute surface once per feature version; store float32+bool after normalization transformations (raw exact data remain float64), memory-map chunked by day, no repeated provider retrieval. Batch [B,T,2,16,8,16]; M06 may patch locally on device. Record median row counts and disk bytes from pilot. Feature normalization and Greek calculation must run independent of model training.
