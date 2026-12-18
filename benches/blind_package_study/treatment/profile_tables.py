from pathlib import Path

import onceover
import polars as pl

for path in sorted(Path('tables').glob('*.csv')):
    report = onceover.profile(
        pl.read_csv(path, try_parse_dates=True),
        budget='standard',
        detectors=('keys', 'sortedness', 'functional_dependencies', 'missingness', 'series',
                   'panel_coverage', 'hotspots', 'numeric_dependence', 'identities', 'outliers',
                   'content_anomalies', 'level_contrasts', 'regimes', 'order_constraints', 'row_duplicates'),
        max_findings=85,
    )
    if not isinstance(report, dict):
        print(path.name, [n for n in dir(report) if n[0] != '_'])
        merged = {'findings': report.findings}
    else:
        merged = report
    if isinstance(merged, dict):
        print(merged.keys())
        for item in merged.get('findings', []):
            print(str(item)[:900])
    else:
        print(str(merged)[:13000])
