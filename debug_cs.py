import pandas as pd

# Debug controlled substances
admin_df = pd.read_csv('med_admin_injected_full.csv')
catalog_df = pd.read_csv('med_catalog.csv')

print('Checking controlled substance merge...')
admin_with_catalog = admin_df.merge(catalog_df, on='catalog_cd', how='left')
print(f'Admin records after merge: {len(admin_with_catalog)}')
print(f'Records with CSA schedule data: {admin_with_catalog["csa_schedule"].notna().sum()}')

# Check CSA schedule values
print('\nCSA schedule value counts in merged data:')
print(admin_with_catalog['csa_schedule'].value_counts(dropna=False))

# Filter for controlled substances
controlled_substances = admin_with_catalog[
    admin_with_catalog['csa_schedule'].isin([2.0, 3.0, 4.0, 5.0])
]
print(f'\nControlled substance administrations: {len(controlled_substances)}')

if len(controlled_substances) > 0:
    print('Sample controlled substance records:')
    print(controlled_substances[['admin_prsnl_id', 'catalog_cd', 'primary_name', 'csa_schedule']].head())
    
    # Count by provider
    cs_counts = controlled_substances.groupby('admin_prsnl_id').size()
    print(f'\nProviders with CS administrations: {len(cs_counts)}')
    print(f'Max CS administrations by one provider: {cs_counts.max()}')
else:
    print('No controlled substance administrations found!')
    print('\nChecking catalog_cd overlap:')
    admin_codes = set(admin_df['catalog_cd'].dropna())
    catalog_codes = set(catalog_df['catalog_cd'])
    print(f'Admin codes: {len(admin_codes)}')
    print(f'Catalog codes: {len(catalog_codes)}')
    print(f'Overlap: {len(admin_codes.intersection(catalog_codes))}')
    
    print('\nSample admin catalog codes:')
    print(sorted(list(admin_codes))[:10])
    print('\nSample catalog codes:')
    print(sorted(list(catalog_codes))[:10])