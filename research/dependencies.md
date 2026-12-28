# Dependency and environment record — M00

Recorded after the actual CPU-only editable install smoke on 2026-12-27.
Host: Windows, Python 3.12.0 (`C:\Program Files\Python312\python.exe`), x86-64.
No GPU wheel, CUDA driver change, paid service, cloud endpoint or network test
is required by the package or test suite.

## Runtime dependency closure

| Package | Tested version | SPDX / license note | Source | Rights / use |
|---|---:|---|---|---|
| numpy | 2.5.2 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | https://numpy.org | Open-source; deterministic RNG and numerical arrays |
| exchange_calendars | 4.13.4 | Apache-2.0 | https://github.com/gerrymanoim/exchange_calendars | Open-source; XNYS calendar/session lookup |
| pandas | 3.1.2 | BSD-3-Clause | https://pandas.pydata.org | Transitive dependency of exchange_calendars |
| python-dateutil | 4.0.0 | BSD-3-Clause in metadata; bundled notice also references Apache-2.0 | https://github.com/dateutil/dateutil | Transitive dependency of exchange_calendars/pandas |
| tzdata | 2026.6 | Apache-2.0 | https://github.com/python/tzdata | IANA timezone database for Windows/Linux |
| pyarrow | 27.0.0 | Apache-2.0 | https://arrow.apache.org/ | Canonical Arrow schemas and Parquet partitions (M02) |
| duckdb | 2.0.1 | MIT (classifier) | https://github.com/duckdb/duckdb-python | Local SQL audit over canonical Parquet (M02) |
| scikit-learn | 1.10.0 | BSD-3-Clause | https://scikit-learn.org | Ridge and quantile GradientBoosting baselines (M04) |
| scipy | 1.18.1 | BSD-3-Clause (bundled OpenBLAS BSD-3-Clause; GCC runtime exception notices) | https://scipy.org | Transitive dependency of scikit-learn |
| joblib | 1.6.0 | BSD-3-Clause | https://joblib.readthedocs.io | Transitive dependency of scikit-learn |
| threadpoolctl | 3.8.0 | BSD-3-Clause | https://github.com/joblib/threadpoolctl | Transitive dependency of scikit-learn |
| cloudpickle | 3.1.3 | BSD-3-Clause | https://github.com/cloudpipe/cloudpickle | Transitive dependency of joblib |
| narwhals | 2.31.0 | MIT | https://narwhals-dev.github.io/narwhals/ | Transitive dependency of scikit-learn |
| torch | 2.16.0 (2.16.0+cpu wheel) | BSD-3-Clause plus bundled third-party notices | https://pytorch.org | CPU PyTorch for MJEPA/B3 encoders and training (M06) |
| filelock | 4.7.0 | MIT | https://github.com/tox-dev/filelock | Transitive dependency of torch |
| fsspec | 2026.9.0 | BSD-3-Clause | https://github.com/fsspec/filesystem_spec | Transitive dependency of torch |
| Jinja2 | 3.1.6 | BSD-3-Clause | https://jinja.palletsprojects.com | Transitive dependency of torch |
| MarkupSafe | 3.0.4 | BSD-3-Clause | https://github.com/pallets/markupsafe | Transitive dependency of Jinja2 |
| mpmath | 1.3.0 | BSD-3-Clause | https://mpmath.org | Transitive dependency of sympy/torch |
| networkx | 3.7 | BSD-3-Clause | https://networkx.org | Transitive dependency of torch |
| sympy | 1.14.0 | BSD-3-Clause | https://sympy.org | Transitive dependency of torch |
| pyluach | 2.3.0 | MIT | https://github.com/simlist/pyluach | Transitive dependency of exchange_calendars |
| korean_lunar_calendar | 0.4.0 | MIT (license file) | https://github.com/usingsky/korean_lunar_calendar_py | Transitive dependency of exchange_calendars |
| toolz | 1.2.0 | BSD-3-Clause (license file) | https://github.com/pytoolz/toolz | Transitive dependency of exchange_calendars |

Exact tested pins are in `pyproject.toml` and `requirements.lock`.

## Development / validation dependency closure

| Package | Tested version | SPDX / license note | Source |
|---|---:|---|---|
| pytest | 9.2.0 | MIT | https://docs.pytest.org |
| ruff | 0.17.8 | MIT | https://docs.astral.sh/ruff |
| mypy | 2.5.0 | MIT | https://www.mypy-lang.org |
| mypy_extensions | 1.2.0 | MIT | https://github.com/python/mypy_extensions |
| typing_extensions | 4.16.0 | PSF-2.0 | https://github.com/python/typing_extensions |
| pathspec | 1.1.1 | MPL-2.0 (license file) | https://github.com/cpburnz/python-pathspec |
| pluggy | 1.7.0 | MIT | https://github.com/pytest-dev/pluggy |
| iniconfig | 2.3.1 | MIT | https://github.com/pytest-dev/iniconfig |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | https://packaging.pypa.io |
| Pygments | 2.21.1 | BSD-2-Clause | https://pygments.org |
| colorama | 0.4.6 | BSD-3-Clause (classifier/license file; Windows marker) | https://github.com/tartley/colorama |
| setuptools | 84.2.1 | MIT | https://github.com/pypa/setuptools |
| wheel | 0.48.0 | MIT | https://github.com/pypa/wheel |
| ast-serialize | 0.13.1 | MIT | https://github.com/mypyc/ast_serialize |
| librt | 0.17.0 | MIT | https://github.com/mypyc/librt |

## Deferred / not installed in M00

- PyTorch is **not** a runtime requirement of M00 and is not installed in the
  tested environment. `mjepa doctor` detects it optionally and reports CPU-only
  availability if absent. No GPU driver upgrade or CUDA wheel is forced.
- Polars/Arrow, DuckDB, scikit-learn and QuantLib are deliberately deferred to
  the milestones that require them (M02–M06/M09). Any addition requires the
  normal dependency/ADR review.
- No provider SDK, cloud client, brokerage client, paid API or Jev client is
  installed or imported.
- M01 added no dependency: provider contracts, CSV parsing, retries, rights
  checks and mock transports use Python stdlib plus existing packages. Theta
  Terminal v3 route fields were reviewed from public documentation on
  2026-12-28 (`docs/operations/*` / `openapiv3.yaml`), not from a live terminal
  or licensed sample; synthetic/mock fixtures are fabricated.
- M02 added `pyarrow==27.0.0` (Apache-2.0; Arrow/Parquet) and `duckdb==2.0.1`
  (MIT; local in-memory audit SQL), both CPU-only and tested locally. No
  Polars/scikit-learn/cloud/provider dependency was added.
- M04 added `scikit-learn==1.10.0` (BSD-3-Clause; baselines) with its pinned
  CPU closure (`scipy==1.18.1`, `joblib==1.6.0`, `threadpoolctl==3.8.0`,
  `cloudpickle==3.1.3`, `narwhals==2.31.0`).
- M06 added the CPU-only `torch==2.16.0` (`2.16.0+cpu` wheel, BSD-3-Clause
  with bundled third-party notices) and its pinned closure (`filelock==4.7.0`,
  `fsspec==2026.9.0`, `Jinja2==3.1.6`, `MarkupSafe==3.0.4`, `mpmath==1.3.0`,
  `networkx==3.7`, `sympy==1.14.0`). `torch.cuda.is_available()` is false on
  this host; no GPU wheel, CUDA driver change, cloud or paid service was used.

## Reproducibility and rights notes

- Synthetic fixtures are deterministic from `numpy.random.default_rng(seed)` and
  include hashes in their manifest. No licensed market records are present.
- The package contains no hidden network access; tests block/forbid outbound
  imports and run with synthetic data only.
- Dependency licenses above are engineering notes, not legal advice; verify
  notices at redistribution time.
