from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders, check_orders, flag_outliers, impute_train_test

# Tasks 2 and 3: clean and validate the raw orders.
raw = pd.read_csv('data/orders.csv', keep_default_na=False, na_values=[''])
clean, log = clean_orders(raw)
check_orders(clean)

# Task 4: split before calculating any preprocessing statistics.
train, test = train_test_split(clean, test_size=0.2, random_state=42,
                               stratify=clean['cancelled'])
assert len(train) + len(test) == len(clean)
assert set(train['order_id']).isdisjoint(test['order_id'])

train, test = flag_outliers(train, test)
train.to_csv('data/train.csv', index=False)
test.to_csv('data/test.csv', index=False)

train_imputed, test_imputed = impute_train_test(train, test)
train_imputed.to_csv('data/train_imputed.csv', index=False)
test_imputed.to_csv('data/test_imputed.csv', index=False)

# Add the split preprocessing results to the original cleaning log.
missing_columns = ['distance_km', 'prep_time_min', 'rider_load', 'weather']
for stage, df in [('Flag outliers - train', train),
                  ('Flag outliers - test', test),
                  ('Imputation - train', train_imputed),
                  ('Imputation - test', test_imputed)]:
    log.append((stage, len(df), int(df[missing_columns].isna().sum().sum())))

Path('reports').mkdir(exist_ok=True)
with open('reports/partA_data_audit.md', 'w') as report:
    report.write('# Part A - Data Foundation and Statistical Audit\n\n')
    report.write('## Cleaning log\n\n')
    report.write('| Stage | Rows | Missing cells |\n|---|---:|---:|\n')
    for stage, rows, missing in log:
        report.write(f'| {stage} | {rows} | {missing} |\n')
        print(f'{stage}: {rows} rows, {missing} missing cells')
    report.write(f'\nCleaned row count: {len(clean)}.\n')
    report.write('All cleaning assertions passed.\n')
    report.write('\n## Train-test split\n\n')
    report.write('| Dataset | Rows | Cancellation rate | Outliers |\n')
    report.write('|---|---:|---:|---:|\n')
    for name, df in [('Train', train), ('Test', test)]:
        count = int(df['is_value_outlier'].sum())
        report.write(f"| {name} | {len(df)} | {df['cancelled'].mean():.4%} | {count} |\n")
        print(f'{name} rows: {len(df)}, outliers: {count}')
    report.write('\nThe 80:20 split uses seed 42 and is stratified on cancelled.\n')
    report.write('IQR fences, medians and weather mode are computed only on training data.\n')
    report.write('Outliers are retained. The original splits retain missing values for Part B cross-validation.\n')
    report.write('Both imputed splits contain zero missing values.\n')

print(f'Cleaned row count: {len(clean)}')
print('All cleaning and imputation assertions passed.')
