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

# Tasks 5 and 6: pandas joins and independent NumPy calculations.
import numpy as np
from scipy import stats

restaurants = pd.read_csv('data/restaurants.csv')
customers = pd.read_csv('data/customers.csv').drop(columns='city')
merged = train_imputed.merge(restaurants, on='restaurant_id', how='left',
                             indicator='_merge_restaurant', validate='many_to_one')
merged = merged.merge(customers, on='customer_id', how='left',
                      indicator='_merge_customer', validate='many_to_one')
assert (merged['_merge_restaurant'] == 'both').all()
assert (merged['_merge_customer'] == 'both').all()
assert len(merged) == len(train_imputed)

city_weather = merged.groupby(['city', 'weather']).agg(
    mean_eta=('delivery_time_min', 'mean'),
    order_count=('order_id', 'size'),
    cancellation_rate=('cancelled', 'mean')
).reset_index()
city_delay = (merged.assign(late=merged['delivery_time_min'] > 60)
              .groupby('city')['late'].mean() * 100)

eta = merged['delivery_time_min'].to_numpy()
city = merged['city'].to_numpy()
weather = merged['weather'].to_numpy()
cities = np.sort(np.unique(city))
weathers = np.sort(np.unique(weather))
city_mask = city[:, None] == cities[None, :]
weather_mask = weather[:, None] == weathers[None, :]
# Broadcasting builds one mask for every city/weather combination.
combined_mask = city_mask[:, :, None] & weather_mask[:, None, :]
np_delay = (city_mask & (eta[:, None] > 60)).sum(axis=0) / city_mask.sum(axis=0) * 100
np_mean = (combined_mask * eta[:, None, None]).sum(axis=0) / combined_mask.sum(axis=0)
pd_mean = city_weather.pivot(index='city', columns='weather', values='mean_eta')
pd_mean = pd_mean.reindex(index=cities, columns=weathers)
delay_diff = float(np.max(np.abs(np_delay - city_delay.reindex(cities).to_numpy())))
mean_diff = float(np.max(np.abs(np_mean - pd_mean.to_numpy())))
assert np_mean.shape == (5, 3)
assert delay_diff <= 1e-6 and mean_diff <= 1e-6

# Task 7: exploratory statistics, on training data only.
skew_rows = []
for col in ['delivery_time_min', 'order_value_inr']:
    values = train_imputed[col]
    skew_rows.append([col, values.skew(), np.log1p(values).skew()])
# Exclude identifiers and post-outcome fields rather than treating them as predictors.
feature_cols = ['items', 'order_value_inr', 'distance_km', 'prep_time_min',
                'rider_load', 'promo_used', 'is_value_outlier']
correlations = train_imputed[feature_cols + ['delivery_time_min']].corr()['delivery_time_min'].drop('delivery_time_min')
top_corr = correlations.loc[correlations.abs().sort_values(ascending=False).index[:3]]

# Audit defects on the raw versions of retained training orders. The 40 invalid
# orders were removed before splitting, so their count comes from the cleaning log.
raw_train = raw.drop_duplicates().loc[lambda d: d['order_id'].isin(train['order_id'])].copy()
missing_mask = raw_train[missing_columns].isna().any(axis=1) | raw_train['weather'].eq('NA')
city_fixed = raw_train['city'].str.strip().str.title().replace('Bangalore', 'Bengaluru')
consistency_mask = (raw_train['city'].ne(city_fixed) | raw_train['order_ts'].str.contains('/', regex=False)
                    | raw_train['order_value_inr'].astype(str).str.contains('INR', regex=False))
# Timeliness on parsed training timestamps; the cleaning assertion covers all retained rows.
invalid_time = ~train_imputed['order_ts'].between('2026-01-01 00:00', '2026-04-30 23:59')
invalid_time |= train_imputed['order_ts'] > pd.Timestamp('2026-12-15')
quality_rows = [
    ['Accuracy', 'Zero items or negative distance (removed before split)', log[3][1] - log[4][1], '4'],
    ['Completeness', 'Missing numeric values or weather NA (training orders)', int(missing_mask.sum()), '2 converts NA; task 4 imputes'],
    ['Consistency', 'Day-first dates, noncanonical cities or INR text (training orders)', int(consistency_mask.sum()), '2 and 3'],
    ['Timeliness', 'Outside allowed dates or future (training orders)', int(invalid_time.sum()), '3 parses; task 3 validates'],
]

# Task 8: hypothesis tests on the imputed training set.
alpha = 0.05
clear = merged.loc[merged['weather'] == 'clear', 'delivery_time_min']
rain = merged.loc[merged['weather'] == 'rain', 'delivery_time_min']
normal_clear = stats.shapiro(clear.sample(n=500, random_state=42))
normal_rain = stats.shapiro(rain.sample(n=500, random_state=42))
normal = normal_clear.pvalue >= alpha and normal_rain.pvalue >= alpha
if normal:
    weather_test = stats.ttest_ind(clear, rain, equal_var=False)
    weather_name = 'Welch independent two-sample t-test'
    weather_h0 = 'Mean delivery times are equal in clear and rain weather.'
    weather_h1 = 'Mean delivery times differ in clear and rain weather.'
else:
    weather_test = stats.mannwhitneyu(clear, rain, alternative='two-sided')
    weather_name = 'Mann-Whitney U'
    weather_h0 = 'Clear and rain delivery-time distributions are equal.'
    weather_h1 = 'Clear and rain delivery-time distributions differ.'
city_groups = [merged.loc[merged['city'] == c, 'delivery_time_min'] for c in cities]
if normal:
    city_test = stats.f_oneway(*city_groups)
    city_name = 'One-way ANOVA'
    city_h0 = 'All five city mean delivery times are equal.'
    city_h1 = 'At least one city mean differs.'
else:
    city_test = stats.kruskal(*city_groups)
    city_name = 'Kruskal-Wallis'
    city_h0 = 'All five city delivery-time distributions are equal.'
    city_h1 = 'At least one city distribution differs.'
observed = pd.crosstab(merged['payment_mode'], merged['cancelled'])
chi2, chi_p, dof, expected = stats.chi2_contingency(observed)
expected = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
n = len(eta)
mean = eta.mean()
sd = eta.std(ddof=1)
se = sd / np.sqrt(n)
ci_low, ci_high = mean - 1.96 * se, mean + 1.96 * se

# Write Markdown without an extra formatting library.
def markdown_table(headers, rows):
    def fmt(x):
        return f'{x:.6g}' if isinstance(x, (float, np.floating)) else str(x)
    lines = ['| ' + ' | '.join(map(str, headers)) + ' |',
             '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for row in rows:
        lines.append('| ' + ' | '.join(fmt(x) for x in row) + ' |')
    return '\n'.join(lines) + '\n'


def test_row(name, h0, h1, statistic, p, reject, retain):
    return [name, h0, h1, statistic, p, alpha,
            ('Reject H0: ' + reject) if p < alpha else ('Fail to reject H0: ' + retain)]


sections = ['\n## Tasks 5 and 6 - Pandas and NumPy analysis\n',
            f'Both left joins passed: {len(merged)} training rows, 0 unmatched restaurants and 0 unmatched customers.\n',
            '### City and weather summary\n',
            markdown_table(city_weather.columns, city_weather.itertuples(index=False, name=None)),
            'Cancellation rate is a proportion between 0 and 1.\n',
            '### Percentage of orders above 60 minutes\n',
            markdown_table(['City', 'Pandas (%)', 'NumPy (%)'],
                           zip(cities, city_delay.reindex(cities), np_delay)),
            '### NumPy mean delivery time matrix (minutes)\n',
            markdown_table(['City', *weathers], [[c, *row] for c, row in zip(cities, np_mean)]),
            f'Maximum absolute difference (late percentage): {delay_diff:.12g}.\n',
            f'Maximum absolute difference (mean ETA): {mean_diff:.12g}. Both agree within 1e-6.\n',
            '## Task 7 - Exploratory analysis\n',
            markdown_table(['Variable', 'Skewness before', 'Skewness after log1p'], skew_rows),
            'log1p is log(1+x); the original data is unchanged.\n',
            '### Top three correlations with ETA (ranked by absolute Pearson r)\n',
            markdown_table(['Feature', 'Pearson r'], top_corr.items()),
            'Candidate features are numeric order predictors, excluding IDs and post-outcome fields cancelled and refund_issued.\n',
            '### Data quality\n',
            markdown_table(['Dimension', 'Defect', 'Affected rows', 'Cleaning step'], quality_rows),
            'Completeness and consistency count each affected training order once. Accuracy uses the pre-split cleaning log, because discarded rows are not in either split. No test data is used to learn statistics.\n',
            '## Task 8 - Hypothesis testing\n']
headers = ['Test', 'H0', 'H1', 'Statistic', 'p-value', 'Alpha', 'Business decision']
normal_rows = []
for name, result in [('clear', normal_clear), ('rain', normal_rain)]:
    normal_rows.append(test_row('Shapiro-Wilk: ' + name, 'Delivery time is normally distributed.',
                                'Delivery time is not normally distributed.', result.statistic, result.pvalue,
                                f'{name} delivery times show evidence of non-normality.',
                                f'No evidence of non-normality for {name} delivery times.'))
sections += ['### Test 1 - Weather and delivery time\n',
             'Shapiro-Wilk uses 500 sampled training orders per weather group (seed 42).\n',
             markdown_table(headers, normal_rows),
             f'Choice: {weather_name}, because {"neither normality test rejects H0" if normal else "at least one normality test rejects H0"}. The comparison uses all clear and rain training orders.\n',
             markdown_table(headers, [test_row(weather_name, weather_h0, weather_h1,
                 weather_test.statistic, weather_test.pvalue,
                 'Delivery time differs by weather; consider weather when planning ETAs.',
                 'There is insufficient evidence of a delivery-time difference by weather.')]),
             f'Clear mean: {clear.mean():.6g} minutes; rain mean: {rain.mean():.6g} minutes.\n',
             'Type I error: concluding that weather groups differ when they do not. Type II error: failing to detect a real difference between weather groups.\n',
             '### Test 2 - City and delivery time\n',
             markdown_table(headers, [test_row(city_name, city_h0, city_h1, city_test.statistic, city_test.pvalue,
                 'At least one city differs; city-specific delivery planning may help.',
                 'There is insufficient evidence to distinguish delivery times across cities.')]),
             '### Test 3 - Payment mode and cancellation\n',
             markdown_table(headers, [test_row('Chi-square independence', 'Payment mode and cancellation are independent.',
                 'Payment mode and cancellation are associated.', chi2, chi_p,
                 'Cancellation rates are associated with payment mode.',
                 'There is insufficient evidence of an association with payment mode.')]),
             f'Degrees of freedom: {dof}.\n',
             'Observed frequencies:\n',
             markdown_table(['Payment mode', *observed.columns], [[i, *r] for i, r in observed.iterrows()]),
             'Expected frequencies under independence:\n',
             markdown_table(['Payment mode', *expected.columns], [[i, *r] for i, r in expected.iterrows()]),
             'Association does not establish causation: other order or customer factors may explain the difference.\n',
             '### Task 8.4 - 95% confidence interval\n',
             markdown_table(['n', 'Mean (min)', 'Sample SD', 'Standard error', 'Lower', 'Upper', 'Alpha'],
                            [[n, mean, sd, se, ci_low, ci_high, alpha]]),
             'Formula: mean +/- 1.96 * sample SD / sqrt(n). This is an interval estimate, not a hypothesis test against a specified null, so H0, H1 and p-value are not applicable.\n',
             'If this sampling and interval procedure were repeated many times, approximately 95% of the resulting intervals would contain the true population mean delivery time.\n',
             'All exploratory statistics and hypothesis tests above use the imputed training set only.\n']

analysis_text = '\n'.join(sections)
with open('reports/partA_data_audit.md', 'a') as report:
    report.write(analysis_text)
print(analysis_text)
print('Part A analysis complete: joins and NumPy agreement assertions passed.')
