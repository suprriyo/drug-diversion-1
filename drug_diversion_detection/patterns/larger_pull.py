"""
Larger Pull pattern detector.

Detects providers who frequently pull larger quantities than administered.

"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Set
import sys, os

try:
    from .base import PatternDetector
except ImportError:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)
    from drug_diversion_detection.patterns.base import PatternDetector

logger = logging.getLogger(__name__)


class LargerPullDetector(PatternDetector):
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("LargerPullDetector", config)
        self.percentile_threshold = self.config.get('larger_pull_percentile', 95)
        self.min_pulls = self.config.get('min_pulls', 10)

    def detect_pattern(self, data: Dict[str, pd.DataFrame], provider_roles: Dict[int, str] = None) -> pd.DataFrame:
        logger.info(f"Running {self.name} pattern detection")

        if 'adc_transactions' not in data or 'med_admin' not in data:
            raise ValueError("ADC transactions and med_admin data are required")

        adc_df = data['adc_transactions'].copy()
        med_admin_df = data['med_admin'].copy()

        
        if adc_df['qty'].dtype == object:
            adc_df['qty_numeric'] = adc_df['qty'].str.extract(r'(\d+\.?\d*)')[0].astype(float)
        else:
            adc_df['qty_numeric'] = adc_df['qty'].astype(float)

        if med_admin_df['admin_amount'].dtype == object:
            med_admin_df['admin_amount_numeric'] = med_admin_df['admin_amount'].str.extract(r'(\d+\.?\d*)')[0].astype(float)
        else:
            med_admin_df['admin_amount_numeric'] = med_admin_df['admin_amount'].astype(float)

        
        pull_vs_admin = adc_df[['order_id', 'qty_numeric', 'user_id']].merge(
            med_admin_df[['order_id', 'admin_amount_numeric']],
            on='order_id',
            how='inner'
        )

        
        pull_vs_admin = pull_vs_admin[
            (pull_vs_admin['qty_numeric'] > 0) & 
            (pull_vs_admin['admin_amount_numeric'] > 0)
        ]

    
        pull_vs_admin['is_larger_pull'] = (
            ((pull_vs_admin['qty_numeric'] - pull_vs_admin['admin_amount_numeric']) > 1) |
            ((pull_vs_admin['qty_numeric'] / pull_vs_admin['admin_amount_numeric']) > 1.2)
        ).astype(int)

    
        provider_total = pull_vs_admin.groupby('user_id').size()
        provider_larger = pull_vs_admin[pull_vs_admin['is_larger_pull'] == 1].groupby('user_id').size()
        provider_pct = (provider_larger / provider_total * 100).fillna(0)

        # 95th percentile threshold
        valid_pct = provider_pct[provider_pct > 0]
        p95 = np.percentile(valid_pct, self.percentile_threshold) if len(valid_pct) > 0 else 0

        
        results_rows = []
        all_providers = set(provider_total.index)
        for pid in all_providers:
            total = provider_total.get(pid, 0)
            larger = provider_larger.get(pid, 0)
            pct = provider_pct.get(pid, 0)
            role = provider_roles.get(pid, 'Unknown') if provider_roles else 'Unknown'
            flagged = int((total >= self.min_pulls) and (pct > p95))

            results_rows.append({
                'provider_id': pid,
                'total_pulls': total,
                'larger_pulls': larger,
                'larger_pull_pct': pct,
                'larger_pull_flag': flagged,
                'role': role
            })

        result_df = pd.DataFrame(results_rows)

        self.results = {
            'total_providers': len(result_df),
            'flagged_providers': result_df['larger_pull_flag'].sum(),
            'p95_threshold': p95,
            'total_comparisons': len(pull_vs_admin),
            'total_larger_pulls': pull_vs_admin['is_larger_pull'].sum()
        }

        return result_df

if __name__ == "__main__":
    from drug_diversion_detection.data import DataLoader

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("="*80)
    print("PATTERN 9: LARGER ADC PULLS THAN ADMINISTERED - STANDALONE")
    print("="*80)

    data_loader = DataLoader("output")
    data = data_loader.load_data()
    personnel_df = data_loader.get_data('personnel')
    provider_roles = dict(zip(personnel_df['personnel_id'], personnel_df['position']))

    detector = LargerPullDetector()
    results = detector.detect_pattern(data, provider_roles)

    provider_total = results.set_index('provider_id')['total_pulls']
    provider_larger = results.set_index('provider_id')['larger_pulls']
    provider_pct = results.set_index('provider_id')['larger_pull_pct']
    roles = results.set_index('provider_id')['role']

    print("\nProviders with larger pull events:")
    for pid in results['provider_id']:
        total = provider_total[pid]
        larger = provider_larger[pid]
        pct = provider_pct[pid]
        role = roles[pid]
        if larger > 0:
            print(f"  Provider {pid} ({role}): {larger} larger pulls out of {total} comparisons ({pct:.2f}%)")

    
    flagged_count = results['larger_pull_flag'].sum()
    print(f"\n  Providers flagged (>95th percentile): {flagged_count}")

    print(f"\nTotal comparisons: {detector.results['total_comparisons']}")
    print(f"Larger pulls detected: {detector.results['total_larger_pulls']}")
    print(f"95th percentile threshold: {detector.results['p95_threshold']:.2f}%")
    print(f"Providers flagged: {detector.results['flagged_providers']} / {detector.results['total_providers']}")

    flagged_providers = results[results['larger_pull_flag'] == 1].copy()
    flagged_providers.sort_values('larger_pull_pct', ascending=False, inplace=True)
    print("\nFlagged Providers:")
    for _, row in flagged_providers.iterrows():
        print(f"  Provider {row['provider_id']} ({row['role']}): {row['larger_pulls']}/{row['total_pulls']} larger pulls ({row['larger_pull_pct']:.2f}%)")

    os.makedirs("results", exist_ok=True)
    results.to_csv("results/larger_pull_detection_results.csv", index=False)
    print("\nResults saved to results/larger_pull_detection_results.csv")
