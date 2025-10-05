import pandas as pd

# Check catalog codes in med_admin vs med_catalog
admin_df = pd.read_csv('med_admin_injected_full.csv')
catalog_df = pd.read_csv('med_catalog.csv')

print('Med Admin catalog codes (first 10):')
print(admin_df['catalog_cd'].unique()[:10])
print(f'Total unique catalog codes in med_admin: {admin_df["catalog_cd"].nunique()}')

print('\nMed Catalog codes (first 10):')
print(catalog_df['catalog_cd'].unique()[:10])
print(f'Total catalog codes in med_catalog: {len(catalog_df)}')

# Check overlap
admin_codes = set(admin_df['catalog_cd'].dropna())
catalog_codes = set(catalog_df['catalog_cd'])
overlap = admin_codes.intersection(catalog_codes)

print(f'\nOverlap: {len(overlap)} codes match between datasets')
print(f'Admin codes not in catalog: {len(admin_codes - catalog_codes)}')
print(f'Catalog codes not in admin: {len(catalog_codes - admin_codes)}')

# Check controlled substances specifically
cs_catalog = catalog_df[catalog_df['csa_schedule'].isin(['2', '3', '4', '5'])]
cs_in_admin = admin_df[admin_df['catalog_cd'].isin(cs_catalog['catalog_cd'])]
print(f'\nControlled substance administrations: {len(cs_in_admin)}')

# Show some examples
print('\nSample controlled substance catalog entries:')
print(cs_catalog.head())

print('\nSample admin records with CS codes:')
if len(cs_in_admin) > 0:
    print(cs_in_admin[['admin_prsnl_id', 'catalog_cd', 'admin_amount']].head())
else:
    print('No controlled substance administrations found!')