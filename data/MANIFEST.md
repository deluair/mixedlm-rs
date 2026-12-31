# Empirical inputs

Verified 2026-12-31 against the supplied staging directory `/tmp/sota-data/`. Counts exclude headers. These snapshots are derived extracts. The publisher catalogs establish the series and vintage. They do not identify the staging scripts or the download timestamps.

| Committed file | Vintage | Rows | Columns | SHA-256 of committed bytes |
|---|---|---:|---:|---|
| cms_hcris_fy2024_sth.csv | FY 2024 | 2,977 | 18 | `610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3` |
| ff49_daily_2000_2026.csv.gz | 2000-01-03 through 2026-10-30 | 6,748 | 50 | `4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33` |

- [CMS HCRIS Hospital 2010, FY 2024](https://www.cms.gov/data-research/statistics-trends-and-reports/cost-reports/cost-reports-fiscal-year/hospital-2010-fy-2024). Byte copy of the identically named staged hospital CSV. Keep provider IDs as strings. The analysis uses the supplied rural and teaching indicators and state codes including territories. The upstream selection and indicator recoding could not be confirmed. Interpret findings within this extract only.
- [Kenneth R. French Data Library, 49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html). Compressed the staged `ff49_daily_2000_2026.csv` with `gzip -nc`. Uncompressed SHA-256 is `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`. Each YYYYMMDD row has 49 decimal returns in source header order. The benchmark stacks each row once in that order, preserving the original decimal strings, producing 330,652 date-return pairs. No imputation or sampling. The staged file does not identify portfolio weighting.
