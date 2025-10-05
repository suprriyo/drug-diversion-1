import pandas as pd
import numpy as np
from data_loader import HealthcareDataLoader

# Load data
loader = HealthcareDataLoader()
datasets = loader.load_healthcare_data()

admin_df = datasets['med_admin_injected_full'].copy()
catalog_df = datasets['med_catalog'].copy()

print(f"Admin records: {len(admin_df)}")
print(f"Catalog records: {len(catalog_df)}")

# Merge with catalog to identify controlled substances
admin_with_catalog = admin_df.merge(catalog_df, on='catalog_cd', how='left')
print(f"After merge: {len(admin_with_catalog)}")

# Filter for controlled substances (CSA schedule 2-5)
controlled_substances = admin_with_catalog[
    admin_with_catalog['csa_schedule'].isin([2.0, 3.0, 4.0, 5.0])
]
print(f"Controlled substances: {len(controlled_substances)}")

# Count by provider
cs_counts = controlled_substances.groupby('admin_prsnl_id').size().reset_index()
cs_counts.columns = ['provider_id', 'cs_total_admins']
cs_counts['provider_id'] = cs_counts['provider_id'].astype(int)

print(f"Providers with CS: {len(cs_counts)}")
print(f"CS counts sample:")
print(cs_counts.head())
print(f"Max CS count: {cs_counts['cs_total_admins'].max()}")

# Check if the merge is working
all_providers = sorted(list(set(admin_df['admin_prsnl_id'].dropna().astype(int))))
print(f"Total providers: {len(all_providers)}")

provider_features = pd.DataFrame({'provider_id': all_providers, 'cs_total_admins': 0})
print(f"Provider features before merge: {len(provider_features)}")

# Update provider_features
provider_features = provider_features.merge(
    cs_counts, on='provider_id', how='left', suffixes=('', '_new')
)
print(f"After merge: {len(provider_features)}")
print(f"Columns: {provider_features.columns.tolist()}")

provider_features['cs_total_admins'] = provider_features['cs_total_admins_new'].fillna(0)
provider_features = provider_features.drop('cs_total_admins_new', axis=1)

print(f"Final CS stats:")
print(f"- Mean: {provider_features['cs_total_admins'].mean()}")
print(f"- Max: {provider_features['cs_total_admins'].max()}")
print(f"- Non-zero: {(provider_features['cs_total_admins'] > 0).sum()}")

print(f"\nSample results:")
print(provider_features[provider_features['cs_total_admins'] > 0].head())