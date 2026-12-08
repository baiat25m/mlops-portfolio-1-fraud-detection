# Week 1 walkthrough: the data quality pipeline

How raw transactions become clean, checked data. For every part: **why** it exists,
**when** you'd build it in a real team, **what** it is, and **how** the code works, plus
the problems we hit. Read it once top to bottom, then use the drill at the end.

## The big picture

```
data/raw/fraudTrain.csv
   |  load.py        read it exactly as it is
   v
checks on RAW     (validate.py)  report only: raw data is expected to be messy
   |  clean.py       row-level fixes, every change counted
   v
checks on CLEAN   (validate.py)  any ERROR stops the pipeline
   |  pipeline.py    also stops if cleaning dropped more than 5% of rows
   v
data/processed/clean.parquet  +  reports/data_quality.md
```

Everything the pipeline enforces is written down once, in `schema.py`.

```bash
uv run python -m fraud_detection.data.pipeline      # run it
uv run pytest                                       # 19 tests at the end of week 1
```

## Results on the real data

| | |
| --- | --- |
| Rows in / out | 1,296,675 / 1,296,675 (0 dropped) |
| Columns in / out | 23 / 22 (`Unnamed: 0` dropped) |
| Checks on clean data | All passed |
| Fraud rate | 0.58% (7,506 frauds) |

---

## Part 0: the repo itself

### Why

Every later week builds on this setup: the same layout, tools and habits from day one mean
nothing has to be redone when Docker, CI or Kubernetes arrive.

### What and how

| Piece | What it does |
| --- | --- |
| `uv` + `pyproject.toml` + `uv.lock` | Python version, dependencies and exact versions; `uv sync` rebuilds the same environment anywhere |
| `src/fraud_detection/` | The **src layout**: shipped code lives under `src/`, tests and docs outside it. Tests import the *installed* package, the way production will |
| `fraud_detection` | The import name. Underscore, because Python names can't contain hyphens |
| `.pre-commit-config.yaml` | Runs ruff (lint + format) on every commit |
| `.gitignore` | Keeps data, models, reports and environments out of git |
| `docs/decisions.md` | Why each choice was made. These become interview answers |

### Problem we hit

`.gitignore` had `data/` to ignore the dataset, but that pattern also matched
**`src/fraud_detection/data/`**, the pipeline code. GitHub had none of it. Fix: `/data/`
(the leading `/` means "only at the repo root"). Lesson: after adding ignore rules, check
with `git status` and `git check-ignore -v <file>` that code is still tracked.

---

## Part 1: `schema.py`, the data contract

### Why

Rules scattered across files drift apart. One file that says what good data looks like
means one place to read, review and change. It's the same idea as an API contract, for
data.

### When

Before writing any cleaning or checks, and whenever the source data changes shape.

### What

| Name | Holds |
| --- | --- |
| `ID_COLUMN = "trans_num"` | The unique transaction id |
| `TARGET_COLUMN = "is_fraud"` | The label: 1 fraud, 0 legitimate |
| `TIMESTAMP_COLUMN` | `trans_date_trans_time` |
| `NUMERIC_COLUMNS` | `amt`, `lat`, `long`, `city_pop`, `merch_lat`, `merch_long` |
| `CATEGORIES` | The 14 merchant categories |
| `ALLOWED_VALUES` | Column -> allowed set: category, gender (`M`, `F`), `is_fraud` (`0`, `1`) |
| `VALUE_RANGES` | Column -> (min, max): `amt` 0.01-50,000, latitudes -90..90, longitudes -180..180, `city_pop` >= 1 |
| `DROP_COLUMNS` | `Unnamed: 0`, a row number left over from the CSV export |
| `REQUIRED_COLUMNS` | Columns that must exist and be filled |
| `MAX_MISSING_SHARE_CLEAN = 0.0` | No missing values allowed after cleaning |
| `MAX_ROWS_DROPPED_SHARE = 0.05` | Cleaning may drop at most 5% of rows |
| `FRAUD_RATE_RANGE = (0.001, 0.05)` | Added this week: 0.1%-5% fraud, otherwise the labels are broken |

---

## Part 2: `load.py`, read it as it is

### Why

Loading and fixing are different jobs. If `load` silently fixed things, you could never
see what the raw data really looked like.

### How

```python
df = pd.read_csv(path, dtype={"cc_num": "string", schema.ID_COLUMN: "string"})
```

- **IDs are read as text.** A card number or transaction id is a label, not a quantity. As
  a number, a model could treat a "bigger" card number as meaningful, and long ids can lose
  digits.
- A missing file raises `FileNotFoundError` with the path and a hint (`RAW_DATA_PATH`),
  instead of pandas' generic error.

---

## Part 3: `clean.py`, row-level fixes only

### Why

Raw data has junk: whitespace, numbers stored as text, duplicates, impossible values.
Cleaning fixes what can be fixed **without guessing**, and counts every change, so nothing
is fixed silently.

### When

Every time new data arrives, before any check that blocks or any model sees it.

### The rule: no statistics

`clean.py` never fills in medians or caps outliers. Those use statistics of the whole
dataset; computed before the train/test split, they leak test information into training.
They belong in the model pipeline, fitted on train only (week 2). This is recorded in
`docs/decisions.md`.

### How: the steps, in order

```python
df = (
    raw.pipe(drop_export_columns, log)
    .pipe(strip_text, log)
    .pipe(coerce_types, log)
    .pipe(drop_incomplete_rows, log)
    .pipe(drop_exact_duplicates, log)
    .pipe(drop_conflicting_ids, log)
    .pipe(drop_invalid_rows, log)
    .astype({schema.TARGET_COLUMN: "int64"})
    .reset_index(drop=True)
)
```

`.pipe(f, log)` calls `f(df, log)` and passes the result to the next step: a readable
pipeline, top to bottom.

| Step | Does | Why |
| --- | --- | --- |
| `drop_export_columns` | Removes `Unnamed: 0` | It's a row number, not data |
| `strip_text` | Trims spaces in text cells | `" grocery_pos "` would fail the category check |
| `coerce_types` | Text -> numbers (`errors="coerce"` turns junk into NaN) and text -> datetime with a fixed format | A CSV stores everything as text |
| `drop_incomplete_rows` | Drops rows missing amount, time, label or merchant | Filling them in would be inventing data |
| `drop_exact_duplicates` | Drops identical copies | The same transaction twice |
| `drop_conflicting_ids` | Drops **all** copies of an id with different values | No way to know which one is true; logged, never guessed |
| `drop_invalid_rows` | Drops values outside ranges or allowed sets | Impossible values, like a latitude of 123 |

**`CleaningLog`** records how many rows or cells each step touched; the counts go into the
report. On the real data every step changed 0 rows: the dataset is clean, and now you
*know* it is.

---

## Part 4: `validate.py`, tests for data

### Why

Code has unit tests; data needs them too. A model trained on broken data fails quietly,
which is worse than failing loudly.

### When

Twice per run: on raw data (to report) and on clean data (to block).

### How

**Checks return problems instead of raising:**

```python
@dataclass(frozen=True)
class Issue:
    dimension: str  # completeness / validity / uniqueness
    check: str
    column: str
    failing_rows: int
    severity: str = "error"  # "error" blocks, "warning" is only reported
```

Because checks *return* `Issue` objects, the same code can **report** everything on raw
data and **fail** on clean data. If they raised, the first problem would hide the rest.

| Check | Catches |
| --- | --- |
| `check_required_columns` | A required column missing (runs first; nothing else makes sense without it) |
| `check_unique_id` | Duplicate `trans_num` |
| `check_dtypes` | Numbers or timestamps stored as text |
| `check_ranges` | Values outside `VALUE_RANGES` |
| `check_allowed_values` | Values outside `ALLOWED_VALUES` |
| `check_fraud_rate` | Fraud rate outside 0.1%-5% (added this week) |
| `check_missing` | Missing values above the allowed share |

`run_checks` runs them all and returns one list; `errors_only` keeps the blocking ones;
`validate_or_raise` raises `DataValidationError` listing every error.

**The data quality dimensions**, a standard vocabulary worth using in interviews:
completeness (is it there?), validity (is it allowed?), uniqueness (is it there once?).

---

## Part 5: the fraud-rate check (your addition)

### Why

If an upstream bug sets every label to 0, or flips them, every other check still passes:
the types, ranges and categories are all fine. Only the **share** of fraud reveals it.

### How

```python
def check_fraud_rate(df):
    low, high = schema.FRAUD_RATE_RANGE
    rate = df[schema.TARGET_COLUMN].mean()  # mean of a 0/1 column = share of 1s
    if rate < low or rate > high:
        return [
            Issue("validity", f"fraud rate {rate:.2%} outside ...", schema.TARGET_COLUMN, len(df))
        ]
    return []
```

Then `*check_fraud_rate(df),` in the list inside `run_checks`.

### Problems we hit

| Problem | Lesson |
| --- | --- |
| The function was written but not added to `run_checks`, so it never ran | The two new tests failed with an empty list and caught it: a test that must fail without the code proves the code is wired in |
| The test data has exactly 5.0% fraud (2 of 40 rows) | "Above 5%" means `>`, not `>=`; otherwise every good-data test fails |

Tests: one with no fraud at all (too low), one with about half the rows marked fraud (too
high). The real data (0.58%) passes.

---

## Part 6: `profiling.py`, the report

### What

`profile(df)` collects rows, columns, duplicates, missing values, dtypes, a numeric summary,
IQR outliers and constant columns. `write_report` writes it all to
`reports/data_quality.md`: raw checks, cleaning steps, clean checks, then both profiles.

### Reading the report (the questions from week 1)

| Number | Meaning |
| --- | --- |
| 1,296,675 rows in and out; 23 -> 22 columns | Nothing dropped; `Unnamed: 0` removed |
| ERROR on `trans_date_trans_time` in the raw checks | A CSV stores dates as text. Cleaning parses them and the clean checks pass. Raw checks only report, so this is expected |
| Every cleaning step: 0 | The dataset is clean; the 5% guard never came close |
| `is_fraud: 7506` "outliers" | Not outliers: the fraud rows. IQR outliers mean nothing on a 0/1 column. 7,506 / 1,296,675 = 0.58% |
| `amt: 67290` outliers | Real large purchases ($1-$28,949, median $47.52). Not removed: fraud hides in large amounts |
| `cc_num`, `trans_num` as text | IDs, not quantities |

---

## Part 7: `pipeline.py`, putting it together

### How

```python
raw = load_raw(raw_path)
raw_issues = run_checks(raw, max_missing_share=1.0)  # report only
cleaned, log = clean(raw)
clean_issues = run_checks(cleaned)
if dropped > MAX_ROWS_DROPPED_SHARE * len(raw):  # the 5% guard
    clean_issues.append(Issue(...))
write_report(...)  # always, even on failure
if errors_only(clean_issues):
    raise DataValidationError(...)  # never save bad data
cleaned.to_parquet(clean_path)
```

- **The report is written even when the pipeline fails**, so you can see why.
- **The 5% guard:** if an upstream export breaks, cleaning might drop half the rows and
  "succeed" on the rest. Failing loudly beats training on a fraction of the data.
- **Config from environment variables** (`RAW_DATA_PATH`, `CLEAN_DATA_PATH`,
  `REPORT_PATH`, `LOG_LEVEL`): in Docker or on AWS you change paths without changing code.
- **Exit code:** `main()` returns 1 on a missing file or failed checks, 0 on success, so
  Airflow or CI can tell the run failed.
- **Parquet**, not CSV: column types are stored with the data (dates stay dates), and the
  file is smaller and faster to read.

---

## Part 8: the tests (`tests/test_data_quality.py`)

### How

- **`make_row(i, **overrides)`** builds one row shaped like `fraudTrain.csv`; overrides
  let a test change one field. 40 rows become the `raw_good` fixture; `clean_good` is
  `raw_good` after `clean()`.
- **Positive cases:** clean good data passes every check; cleaning keeps all good rows
  and fixes types.
- **Cleaning cases:** whitespace stripped, an unparseable timestamp row dropped, duplicates
  dropped and conflicting ids quarantined.
- **Negative cases:** one `@pytest.mark.parametrize` test corrupts one value at a time
  (negative amount, zero amount, latitude 123, unknown category, `is_fraud = 2`, missing
  merchant) and expects the right check to fire. Plus duplicate ids, text amounts, text
  timestamps, a missing column, and the two fraud-rate tests.
- **End to end:** the whole pipeline on a temp folder writes the parquet and a report
  saying "all checks passed"; and refuses (no parquet) when cleaning drops too many rows.

Each corruption test is a **negative test case for data**: the same thinking as negative
testing in QA, applied to datasets.

---

## Workflow problems we hit this week

| Problem | Fix |
| --- | --- |
| A commit made in the learning repo instead of the fraud repo | Read the folder name in the prompt before committing |
| Pre-commit "stashed changes conflicted" | `uv run ruff format .` then `git add -A`, right before every commit |
| `__init__.py` moved into `model/` instead of a new one created | Each package folder needs its own `__init__.py` |
| Dataset not found | Downloaded from Kaggle (kartik2112), `fraudTrain.csv` into `data/raw/` |

---

## Drill: say these out loud

1. Why have a separate `schema.py`?
2. Why does `load.py` read `cc_num` and `trans_num` as text?
3. Why doesn't `clean.py` fill missing values with the median?
4. Why do checks return `Issue` objects instead of raising?
5. Raw checks vs clean checks: what's the difference?
6. What would the fraud-rate check catch that no other check would?
7. Why does the pipeline stop if cleaning drops more than 5% of rows?
8. Why is the report written even when the pipeline fails?
9. Why Parquet and not CSV for the clean data?
10. What are the three data quality dimensions?

<details><summary>Short answers</summary>

1. One place for every rule: no drift, easy to review and change.
2. They're labels, not quantities; as numbers they could become fake features or lose digits.
3. Medians use the whole dataset; before the split that leaks test data into training.
4. So the same checks can report everything on raw data and block on clean data.
5. Raw: report only (messy is expected). Clean: any error blocks.
6. Broken labels (all 0, or flipped): types, ranges and categories all still pass.
7. A big drop means upstream broke; failing beats training on a fraction of the data.
8. So you can see why it failed.
9. Types are kept, files are smaller and faster.
10. Completeness, validity, uniqueness.

</details>
