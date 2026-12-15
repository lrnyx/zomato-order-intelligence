import pandas as pd

MISSING_COLUMNS = [
    'distance_km', 'prep_time_min',
    'rider_load', 'weather'
]


def clean_orders(df):
    df = df.copy()
    log = []

    def record(stage):
        missing = df[MISSING_COLUMNS].isna().sum().sum()
        log.append((stage, len(df), int(missing)))

    record('Raw data')

    # Step 1: Remove exact duplicates
    df = df.drop_duplicates(keep='first').copy()
    record('Remove duplicates')

    # Step 2: Standardise strings
    for col in df.select_dtypes(include=['object', 'string']).columns:
        df[col] = df[col].str.strip()

    df['city'] = df['city'].str.title().replace(
        'Bangalore', 'Bengaluru'
    )
    df['weather'] = df['weather'].replace('NA', float('nan'))
    record('Standardise strings')

    # Step 3: Correct data types
    df['order_value_inr'] = (
        df['order_value_inr'].astype(str)
        .str.replace('INR', '', regex=False)
        .str.replace(',', '', regex=False)
        .str.strip().astype(float)
    )

    year_first = df['order_ts'].str.contains('-', regex=False)

    timestamps = pd.Series(
        pd.NaT, index=df.index, dtype='datetime64[ns]'
    )

    timestamps.loc[year_first] = pd.to_datetime(
        df.loc[year_first, 'order_ts'],
        format='%Y-%m-%d %H:%M'
    )

    timestamps.loc[~year_first] = pd.to_datetime(
        df.loc[~year_first, 'order_ts'],
        format='%d/%m/%Y %H:%M'
    )

    df['order_ts'] = timestamps
    record('Correct data types')

    # Step 4: Remove impossible values
    df = df.loc[
        (df['items'] != 0) &
        (df['distance_km'].isna() | (df['distance_km'] >= 0))
    ].copy()

    record('Remove impossible values')

    return df.reset_index(drop=True), log


def check_orders(df):
    assert not df.duplicated().any(), 'Duplicate rows remain'

    assert set(df['city']) == {
        'Bengaluru', 'Mumbai', 'Delhi',
        'Hyderabad', 'Pune'
    }

    assert (df['items'] >= 1).all(), 'Invalid item counts'

    assert (df['distance_km'].dropna() > 0).all(), 'Invalid distance'

    assert df['order_ts'].notna().all(), 'Missing timestamps'

    assert df['order_ts'].between(
        '2026-01-01 00:00', '2026-04-30 23:59'
    ).all()

    assert pd.api.types.is_numeric_dtype(df['order_value_inr'])


def flag_outliers(train, test):
    train = train.copy()
    test = test.copy()

    q1 = train['order_value_inr'].quantile(0.25)
    q3 = train['order_value_inr'].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    for df in [train, test]:
        df['is_value_outlier'] = (
            (df['order_value_inr'] < lower) |
            (df['order_value_inr'] > upper)
        ).astype(int)

    return train, test


def impute_train_test(train, test):
    train = train.copy()
    test = test.copy()

    numeric_cols = [
        'distance_km',
        'prep_time_min',
        'rider_load'
    ]

    for col in numeric_cols:
        median = train[col].median()
        train[col] = train[col].fillna(median)
        test[col] = test[col].fillna(median)

    weather_mode = train['weather'].mode()[0]

    train['weather'] = train['weather'].fillna(weather_mode)
    test['weather'] = test['weather'].fillna(weather_mode)

    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0

    return train, test
