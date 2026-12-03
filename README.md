# CropRisk — Punjab rice and wheat

A local Streamlit dashboard backed by SQLite. It explores Wheat/Rabi and
Rice/Kharif yield histories in Punjab, with data reliability review and historical regression evaluation.

## Run

Use Python 3.14. From this project directory:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m croprisk run
```

Open the local URL printed by Streamlit, usually http://localhost:8501.
The first launch creates `data/croprisk.sqlite` and imports the bundled snapshot.
No database server, credentials, or MySQL installation is needed. An existing
initialized database can be read without the source CSVs.

To import explicitly or reload edited source files:

```bash
python -m croprisk load
```

The sidebar's **Reload source files** button performs the same import.
Unchanged sources are skipped; changed sources replace the active observations
in one transaction. Failed replacements roll back to the previous snapshot.
Successful load history and quality checks remain in SQLite.

Set `CROPRISK_DB_PATH` to use a different SQLite file. This is the only database
configuration; relative paths resolve against the current working directory.

## Data and scope

- **Crops:** 442 observations: 17 historical districts × 2 crops × 13 years,
  1998–99 through 2010–11. Wheat always uses Rabi; Rice always uses Kharif.
- Crop source: `data/raw/normalised/`, with lookup CSVs joined by their IDs.
- Full original files remain available as provenance. Only the Punjab subset is
  imported, analysed, and exported by the application.

Area is hectares, production is assumed tonnes according to source metadata,
and yield is converted from tonnes/hectare to kg/hectare. Identical repeated
measurements are collapsed; unresolved conflicting business keys are excluded.
Missing/nonpositive yields, nonpositive area, and crops with uncertain units are
withheld from yield calculations. Missing values are never filled with zero.
The current scoped snapshot has 442 usable yield observations and no duplicate
or conflicting crop keys; completeness does not guarantee source accuracy.

## Architecture

```text
Bundled CSVs → ingest.py → transactional SQLite import
                                   ↓
                       SQLAlchemy Core SELECT queries
                                   ↓
                  pandas → basic_analytics.py → Streamlit
```

- `app.py`: controls, charts, exports, and data/load-history display.
- `croprisk/ingest.py`: CSV parsing, scope filtering, and quality policy.
- `croprisk/database.py`: SQLAlchemy Core tables and SQLite connections;
  foreign-key enforcement is enabled on every connection. No ORM model classes.
- `croprisk/storage.py`: atomic/idempotent loading, source fingerprints, and queries.
- `croprisk/basic_analytics.py`: the sole historical indicator implementation.
- `croprisk/reliability.py`: boundary annotations, measurement checks, and review decisions.
- `croprisk/forecasting.py`: past-only regression backtests and saved evaluations.
- `croprisk/ui_reliability.py` / `ui_forecast.py`: feature-specific Streamlit views.
- `croprisk/__main__.py`: `load` and `run` commands.

SQLite stores states, historical districts, crop/season definitions, years, crop
observations, successful loads, and
quality checks. Each active observation references its load. Foreign keys,
unique observation keys, and crop/season checks constrain the stored data.
Historic load counts/checks are retained; previous observation versions are not.
SHA-256 covers the input files plus a schema/import version marker. Source updates
require an explicit reload, not a dashboard refresh. Database files are ignored by Git.

## Data reliability and review

The **Crop explorer** marks affected years and provides expandable explanations.
Its yield chart also shows a dashed regression trend by default when at least
ten usable years remain in the selected range under the analysis policy. The
reported points remain unchanged. A missing fit has an explicit explanation;
area and production charts do not reuse the yield regression.
The **Data reliability** tab lists flags and supports evidence notes and review
decisions. The initial snapshot produces six boundary annotations (two crops
each for Amritsar, Rupnagar, and Sangrur) and eleven measurement checks.

- Boundary explanations cite official sources. The first affected reporting
  years (2006–07 for Amritsar/Rupnagar, 2007–08 for Sangrur) are inferred from
  the CSV breaks; they are not assertions that every change was caused by a split.
- Measurement checks flag consecutive-year area changes greater than 25% in
  either direction. This is a screening rule, not a statistical proof of error.
  One spike can flag both the jump and its following reversal. Genuine changes
  must not be silently corrected or discarded.
- Reviewers can retain a measurement, exclude it from analysis, or leave it
  unresolved. A boundary event can be acknowledged, but cannot be treated as a
  measurement exclusion. Every decision requires a note and appends a history
  record; source observations are never edited by this workflow.
- Explicit measurement exclusions affect stability calculations and backtests.
  An optional sidebar sensitivity setting also excludes unresolved measurement
  flags. The explorer and its observation export always show reported data.
- **Respect boundary changes** is on by default: current stability comparisons
  use the latest boundary period, and each backtest uses only its target year's
  applicable period. Acknowledging an event does not remove this restriction.
  Affected districts can legitimately have insufficient comparable history.
- Reviewer names are unauthenticated local labels. Review flags/decisions are
  tied to their source load; a changed import receives fresh flags and does not
  inherit exclusions from a different source snapshot. Older reviews are retained.

## Historical regression lab

**Regression lab** compares four one-year-ahead methods separately for each crop:
last-year yield, the previous three-year mean, per-district linear trend, and
pooled Ridge regression. All methods use the same eligible cases. At least ten
usable training years and three consecutive lag years are required; no missing
lags are filled or bridged. With this snapshot only 2008–09 through 2010–11 can
be held out, giving three test years. District errors within a year are correlated.

Ridge uses district indicators plus year, previous yield, and a trailing
three-year mean. Scaling is fitted only on training samples. Coefficients are
solved using NumPy with a fixed L2 penalty of 1 (unpenalized intercept); no test
years select the penalty. Training always precedes the target year. Same-year
production and area are not predictors.
Negative predictions are clipped to zero.

The lab reports MAE/RMSE in kg/ha, per-district observed-versus-predicted curves,
training windows, downloadable predictions, and a sensitivity comparison on
cases shared by the reported and review-filtered policies. Review decisions
are retrospective data audit choices; improved scores after those decisions
are not prospective validation. The historical trend equation/fit is shown
separately and is not counted as a held-out forecast.

**Save evaluation to SQLite** stores an immutable run, its predictions, model
version, source load, policy/review configuration, and the input observations
needed to replay the computation even after a source reload. Identical runs
are reused. Saved runs can be inspected and their predictions downloaded.
This feature makes no 2026+ forecast, calibrated prediction interval, or
future crop-failure probability claim.

## Historical indicators

Each district/crop/season series needs at least ten distinct usable years.
A linear regression removes the yield trend. Detrended variability is residual
standard deviation (n−2 degrees of freedom) divided by mean yield × 100.
Downside frequency is the percentage of years more than 15% below the fitted
trend. A nonpositive fitted trend invalidates percentage-anomaly calculations.

Labels are project definitions: Low <10%, Medium ≥10%, High ≥30%, Critical ≥50%
downside frequency. These describe historical observations, not forecasts,
official risk ratings, or evidence of current crop damage.

## Verify

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

Tests cover numerical definitions, scope, source reconciliation, SQLite data
fidelity, constraints, idempotency, failed-import rollback, database-only reads,
and real dashboard interactions through Streamlit AppTest.
Feature tests additionally cover flag evidence, append-only review history,
source preservation, boundary policies, past-only feature generation, model
leakage checks, saved-run replay, and UI review/evaluation persistence.

## Archived code

`archive/legacy-code.zip` preserves the previous MySQL scripts, duplicate analytics,
old dashboards/configuration, and original README/dependencies, including local
edits present before cleanup. It is reference material, not an execution path.
`archive/retired-data-artifacts.zip` preserves unused monitor datasets and old
mixed-scope cleaning reports outside the active data directory. The application
imports only normalized crop CSVs.

Existing SQLite databases are migrated automatically: obsolete monitor tables
and their load-count column are dropped while crop data, load history, review
decisions, and saved model evaluations are retained. Historical source hashes
are preserved as originally recorded; the next explicit import uses the current
crop-only source fingerprint.

## ZIP distribution

This package includes a consistent SQLite snapshot and the active crop-only application.
The retired archives mentioned above and the local virtual environment are intentionally omitted.
Install dependencies using the Run instructions after extraction.
