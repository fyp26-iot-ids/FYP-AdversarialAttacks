# Seasonality and balance investigation

Run from the repository root:

```powershell
.venv/Scripts/python.exe -B investigations/seasonality_balance/audit.py --data-dir Raw_DATASET --output-dir model_results/seasonality_balance_audit
```

The output directory must not already exist; choose a new name for repeat runs. Outputs are under the existing ignored model_results directory. No raw data, baseline model, existing results or preprocessing are modified. No fitting or oversampling occurs.

The audit scans all 23 files in 100,000-row chunks, reading ts, label and type. JSON contains per-file schemas, counts, timestamp ranges, backwards steps and exact daily/hourly class counts. Markdown provides the summary. UTC assumes Unix-second timestamps, not a verified capture timezone. Missing intervals cannot be interpreted as zero traffic. Seasonal repetition is not established by count variation alone.

Next: review temporal coverage and fold-local preprocessing, then perform a separate small memory test for training-only resampling. Treat 60/40 Attack/Normal as provisional. Random oversampling and SMOTENC are distinct methods; do not silently substitute one for the other. Keep evaluation rows fixed and do not tune on test performance.
