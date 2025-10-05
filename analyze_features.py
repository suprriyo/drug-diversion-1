import pandas as pd
import numpy as np

# Load the features
df = pd.read_csv('provider_diversion_features.csv')

print('Feature Distribution Analysis:')
print('=' * 50)

for col in df.columns:
    if col != 'provider_id':
        values = df[col]
        print(f'{col}:')
        print(f'  Min: {values.min():.3f}')
        print(f'  25th percentile: {values.quantile(0.25):.3f}')
        print(f'  Median: {values.median():.3f}')
        print(f'  75th percentile: {values.quantile(0.75):.3f}')
        print(f'  Max: {values.max():.3f}')
        print(f'  Non-zero count: {(values > 0).sum()}/{len(values)}')
        print()

# Check my suspicious thresholds
print('Threshold Analysis:')
print('=' * 30)
print(f'Late night ratio > 0.3: {(df["late_night_ratio"] > 0.3).sum()} providers')
print(f'Waste ratio > 0.1: {(df["waste_ratio"] > 0.1).sum()} providers')
print(f'Missing cosign > 0.2: {(df["missing_cosign_pct"] > 0.2).sum()} providers')
print(f'ADC only pulls > 0.2: {(df["adc_only_pull_pct"] > 0.2).sum()} providers')
print(f'Qty excess > 0.1: {(df["qty_excess_ratio"] > 0.1).sum()} providers')
print(f'Post discharge > 0.05: {(df["post_discharge_pull_pct"] > 0.05).sum()} providers')

print('\nMore realistic thresholds (using 90th percentile):')
print('=' * 50)
for col in ['late_night_ratio', 'waste_ratio', 'missing_cosign_pct', 'adc_only_pull_pct', 'qty_excess_ratio', 'post_discharge_pull_pct']:
    threshold = df[col].quantile(0.9)
    count = (df[col] > threshold).sum()
    print(f'{col} > {threshold:.3f}: {count} providers ({count/len(df)*100:.1f}%)')