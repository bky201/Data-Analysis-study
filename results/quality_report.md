# Data Quality Report

**Generated:** 2026-12-10T03:12:04.020254

**Source:** D:\pro\Data-Analysis-study\data\1_raw\salesworkload.xlsx

**Shape:** 7651 rows × 14 columns

## Issues Found

### Missing Values
- `Time index`: 0.1% missing
- `Country`: 0.1% missing
- `StoreID`: 0.1% missing
- `City`: 0.1% missing
- `Dept_ID`: 0.1% missing
- `Dept. Name`: 0.1% missing
- `HoursOwn`: 0.1% missing
- `HoursLease`: 0.1% missing
- `Sales units`: 0.1% missing
- `Turnover`: 0.1% missing
- `Customer`: 100.0% missing
- `Area (m2)`: 0.1% missing
- `Opening hours`: 0.1% missing

### Duplicates
- Full-row duplicates: 7 (0.09%)
- StoreID/Dept_ID: 7658 rows share values → **Not true duplicates** (composite key includes MonthYear)
- True duplicates (full key): 8 → resolved via completeness-based dedup

### Outliers (IQR method)
- `HoursLease`: 478 outliers (6.25%)
- `Turnover`: 1413 outliers (18.47%)

### Potential Leakage
  🟡 'Turnover': |corr| with target = 0.9474 → SUSPICIOUS (verify causality)
  ℹ️  Time columns detected: ['Time index'] → verify no post-prediction timestamps

### Dtype Issues
  ⚠️  'HoursOwn': object dtype but 99.9% values are numeric → likely parsing error
  ⚠️  'Area (m2)': object dtype but 88.8% values are numeric → likely parsing error

## Preprocessing Plan

| Issue | Action | Method |
|-------|--------|--------|

| `Time index` missing (0.1%) | Impute | median imputation |
| `Country` missing (0.1%) | Impute | mode imputation |
| `StoreID` missing (0.1%) | Impute | median imputation |
| `City` missing (0.1%) | Impute | mode imputation |
| `Dept_ID` missing (0.1%) | Impute | median imputation |
| `Dept. Name` missing (0.1%) | Impute | mode imputation |
| `HoursOwn` missing (0.1%) | Impute | mode imputation |
| `HoursLease` missing (0.1%) | Impute | median imputation |
| `Sales units` missing (0.1%) | Impute | median imputation |
| `Turnover` missing (0.1%) | Impute | median imputation |
| `Customer` missing (100.0%) | Drop | drop column |
| `Area (m2)` missing (0.1%) | Impute | mode imputation |
| `Opening hours` missing (0.1%) | Impute | mode imputation |
| 7 duplicates | Drop | `df.drop_duplicates()` |

---
*End of quality report.*
