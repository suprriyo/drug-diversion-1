"""
PATTERN 7: ADC Pulls Without Orders/Administrations

Detects providers who frequently remove medications from ADC (Automated Dispensing Cabinets)
for which there is no corresponding administration record (MAR entry) tied to the same order_id.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Set
import os
import sys

try:
    from .base import PatternDetector
except ImportError:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)
    from drug_diversion_detection.patterns.base import PatternDetector

logger = logging.getLogger(__name__)


class ADCNoAdminDetector(PatternDetector):
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("ADCNoAdminDetector", config)
        self.percentile_threshold = self.config.get("percentile_threshold", 95) # we use percentile becuase Not every provider with 1-2 missing pulls is suspicious; we only flag extreme outliers.

    def detect_pattern(
        self,
        data: Dict[str, pd.DataFrame],
        controlled_substances: Set[str] = None 
    ) -> pd.DataFrame:
        
        logger.info(f"Running {self.name} pattern detection...")

        if 'adc_transactions' not in data or 'med_admin' not in data:
            raise ValueError("Both adc_transactions and med_admin data required for ADCNoAdminDetector")

        adc_transactions = data['adc_transactions'].copy()
        med_admin = data['med_admin'].copy()

        if adc_transactions.empty or med_admin.empty:
            logger.warning("ADC transactions or med_admin data is empty.")
            return pd.DataFrame()

        all_providers = set(adc_transactions['user_id'].dropna().unique())   # get all unique provider id from adc transaction
        features = {pid: {} for pid in all_providers}

        
        orders_with_admin = set(med_admin['order_id'].dropna().unique())   # all order_id from adc that has entry in med_admin

        
        adc_with_order = adc_transactions[adc_transactions['order_id'].notna()]  # only ADC pulls that have a recorded order_id.We ignore pulls with missing order_id because you cannot match them anyway.

        
        adc_no_admin = adc_with_order[~adc_with_order['order_id'].isin(orders_with_admin)] # pulls with order_id but no corresponding MAR entry.

        logger.info(f"ADC pulls with order_id: {len(adc_with_order)}")
        logger.info(f"ADC pulls without corresponding administration: {len(adc_no_admin)}")

        
        provider_total_adc = adc_with_order.groupby('user_id').size()  # total number of ADC pulls per provider (only those with an order_id).
        provider_no_admin = adc_no_admin.groupby('user_id').size()  # number of ADC pulls without matching MAR per provider
        provider_no_admin_pct = (provider_no_admin / provider_total_adc * 100).fillna(0)  #percentage of pulls without admin per provider.

        valid_pcts = provider_no_admin_pct[provider_no_admin_pct > 0]
        p95_no_admin = np.percentile(valid_pcts, self.percentile_threshold) if len(valid_pcts) > 0 else 0 # only top 5% of providers are flagged
        logger.info(f"  No-admin pulls {self.percentile_threshold}th percentile: {p95_no_admin:.2f}%")

        
        for pid in all_providers:
            no_admin_pct = float(provider_no_admin_pct.get(pid, 0))
            no_admin_count = int(provider_no_admin.get(pid, 0))
            features[pid]['adc_no_admin_pct'] = no_admin_pct
            features[pid]['adc_no_admin_count'] = no_admin_count
            features[pid]['flag'] = int(no_admin_pct > p95_no_admin)

        flagged = [p for p in features.values() if p['flag'] == 1]
        logger.info(f"Providers flagged: {len(flagged)}")

        # Step 6: Build DataFrame for results
        rows = []
        for pid, feats in features.items():
            rows.append({
                'provider_id': pid,
                'adc_no_admin_pct': feats['adc_no_admin_pct'],
                'adc_no_admin_count': feats['adc_no_admin_count'],
                'flag': feats['flag']
            })

        result_df = pd.DataFrame(rows)
        self.results = {
            'total_providers': len(result_df),
            'flagged_providers': len(flagged),
            'p95_threshold': round(p95_no_admin, 2)
        }

        return result_df


# -----------------------------
# Standalone execution for testing
# -----------------------------
if __name__ == "__main__":
    from drug_diversion_detection.data import DataLoader

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    data_loader = DataLoader("output")
    data = data_loader.load_data()

    detector = ADCNoAdminDetector()
    results = detector.detect_pattern(data)

    os.makedirs("results", exist_ok=True)
    output_file = "results/adc_no_admin.csv"
    results.to_csv(output_file, index=False)

    print(f"\nTotal providers analyzed: {detector.results['total_providers']}")
    print(f"Providers flagged: {detector.results['flagged_providers']}")
    print(f"{detector.percentile_threshold}th percentile threshold: {detector.results['p95_threshold']}%")
    print(f"\nCSV saved to {output_file}")
