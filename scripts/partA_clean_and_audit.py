import pandas as pd
from pathlib import Path
from src.cleaning import clean_orders, check_orders

raw = pd.read_csv(
    'data/orders.csv',
    keep_default_na=False,
    na_values=['']
)

clean, log = clean_orders(raw)
check_orders(clean)

Path('reports').mkdir(exist_ok=True)

with open('reports/partA_data_audit.md', 'w') as report:
    report.write('# Part A - Data Foundation and Statistical Audit\n\n')
    report.write('## Cleaning log\n\n')
    report.write('| Stage | Rows | Missing cells |\n')
    report.write('|---|---:|---:|\n')

    for stage, rows, missing in log:
        report.write(f'| {stage} | {rows} | {missing} |\n')
        print(f'{stage}: {rows} rows, {missing} missing cells')

    report.write(f'\nCleaned row count: {len(clean)}.\n')
    report.write('All cleaning assertions passed.\n')

print(f'Cleaned row count: {len(clean)}')
print('All cleaning assertions passed.')
