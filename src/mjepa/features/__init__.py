"""Option Greeks, masked surfaces, context features and fold-only normalization (M03)."""

from .context import CONTEXT_CHANNELS, ContextVector, compute_context
from .dataset import (
    SURFACE_FEATURE_VERSION,
    SURFACE_SHAPE,
    audit_features,
    build_features,
    load_feature_manifest,
)
from .greeks import (
    adapt_vendor_greeks,
    black_scholes,
    bs_greeks,
    bs_price,
    greeks_european,
    implied_volatility,
    intrinsic_value,
    map_vendor_greeks,
    normalize_vendor_greeks,
    price_european,
    put_call_parity_error,
)
from .normalization import (
    RobustScaler,
    RobustScalerAccumulator,
    fit_robust_scaler,
    load_scaler,
    save_scaler,
)
from .surface import (
    RIGHTS,
    SURFACE_CHANNELS,
    SurfaceResult,
    build_surface,
    moneyness_bin,
    surface_meets_primary_coverage,
    tte_bin,
)

__all__ = [
    "CONTEXT_CHANNELS",
    "RIGHTS",
    "SURFACE_CHANNELS",
    "SURFACE_FEATURE_VERSION",
    "SURFACE_SHAPE",
    "ContextVector",
    "RobustScaler",
    "RobustScalerAccumulator",
    "SurfaceResult",
    "adapt_vendor_greeks",
    "audit_features",
    "black_scholes",
    "bs_greeks",
    "bs_price",
    "build_features",
    "build_surface",
    "compute_context",
    "fit_robust_scaler",
    "greeks_european",
    "implied_volatility",
    "intrinsic_value",
    "load_feature_manifest",
    "load_scaler",
    "map_vendor_greeks",
    "moneyness_bin",
    "normalize_vendor_greeks",
    "price_european",
    "put_call_parity_error",
    "save_scaler",
    "surface_meets_primary_coverage",
    "tte_bin",
]
