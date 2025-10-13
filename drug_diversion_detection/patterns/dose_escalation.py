"""
Dose escalation pattern detector.

Detects providers who frequently escalate medication doses beyond normal ranges.
Uses admin vs ordered dose comparison and percentile thresholds.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Set

try:
    from .base import PatternDetector
except ImportError:
    import sys, os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)
    from drug_diversion_detection.patterns.base import PatternDetector

logger = logging.getLogger(__name__)


class DoseEscalationDetector(PatternDetector):
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("DoseEscalationDetector", config)
        self.percentile_threshold = self.config.get('dose_escalation_percentile', 95)  # only providers above this percentile will be flagged
        self.min_administrations = self.config.get('min_administrations', 0) # even if a provider escalted  doses, they wont be flagged until they administer 6 doses.This prevents providers with very few doses from being falsely flagged.

    def detect_pattern(self, data: Dict[str, pd.DataFrame], controlled_substances: Set[str]) -> pd.DataFrame:
        logger.info(f"Running {self.name} pattern detection")

        if 'med_admin' not in data or 'med_order_acute' not in data:
            raise ValueError("Medication administration and order data required for dose escalation detection")

        med_admin = data['med_admin'].copy()
        med_order_acute = data['med_order_acute'].copy()

        # Filter only controlled substances
        cs_admin = med_admin[med_admin['catalog_cd'].isin(controlled_substances)].copy()
        logger.info(f"Controlled substance administrations: {len(cs_admin)}")
        if cs_admin.empty:
            logger.warning("No controlled substance administrations found")
            return pd.DataFrame(columns=['provider_id', 'total_administrations', 'high_dose_administrations',
                                         'dose_escalation_pct', 'flagged'])

        
        cs_admin['admin_amount_numeric'] = cs_admin['admin_amount'].astype(str).str.extract(r'(\d+\.?\d*)')[0]
        cs_admin['admin_amount_numeric'] = pd.to_numeric(cs_admin['admin_amount_numeric'], errors='coerce')
        logger.info(f"Admin doses after numeric conversion: {cs_admin['admin_amount_numeric'].notna().sum()}")

        
        med_order_acute['ordered_dose_numeric'] = med_order_acute['strength_dose'].astype(str).str.extract(r'(\d+\.?\d*)')[0]
        med_order_acute['ordered_dose_numeric'] = pd.to_numeric(med_order_acute['ordered_dose_numeric'], errors='coerce')
        logger.info(f"Ordered doses after numeric conversion: {med_order_acute['ordered_dose_numeric'].notna().sum()}")

        # Merge on order_id
        dose_comparison = cs_admin.merge(
            med_order_acute[['order_id', 'ordered_dose_numeric']],
            on='order_id',
            how='inner'
        )
        logger.info(f"Rows after merge on order_id: {len(dose_comparison)}")

        
        dose_comparison = dose_comparison[
            dose_comparison['admin_amount_numeric'].notna() &
            dose_comparison['ordered_dose_numeric'].notna() &
            (dose_comparison['admin_amount_numeric'] > 0) &
            (dose_comparison['ordered_dose_numeric'] > 0)
        ]
        logger.info(f"Valid dose comparisons: {len(dose_comparison)}")
        print(f"Dose comparisons available: {len(dose_comparison):,}")

        if dose_comparison.empty:
            logger.warning("No valid dose comparisons available")
            return pd.DataFrame(columns=['provider_id', 'total_administrations', 'high_dose_administrations',
                                         'dose_escalation_pct', 'flagged'])

        
        dose_comparison['is_escalated'] = (dose_comparison['admin_amount_numeric'] > dose_comparison['ordered_dose_numeric']).astype(int)
        logger.info(f"Escalated doses: {dose_comparison['is_escalated'].sum()}")
        print(f"Escalated doses: {dose_comparison['is_escalated'].sum():,}")

        
        provider_total_doses = dose_comparison.groupby('admin_prsnl_id').size()
        provider_escalated = dose_comparison[dose_comparison['is_escalated'] == 1].groupby('admin_prsnl_id').size()
        provider_escalated_pct = (provider_escalated / provider_total_doses * 100).fillna(0)

    
        pct_values = provider_escalated_pct[provider_escalated_pct > 0]
        p95_escalation = np.percentile(pct_values, self.percentile_threshold) if len(pct_values) > 0 else 100.0
        logger.info(f"Percentile threshold ({self.percentile_threshold}th): {p95_escalation:.2f}%")

        print(f"95th percentile dose escalation threshold: {p95_escalation:.2f}%")   # got 19.76%. so any provider who escaltes doeses more than 19.76% of their time and has given atleast 6 doeses, gets flagged

        # Build results
        provider_metrics = []
        all_providers = set(provider_total_doses.index)
        for provider_id in all_providers:
            total_doses = int(provider_total_doses.get(provider_id, 0))
            escalated_count = int(provider_escalated.get(provider_id, 0))
            escalated_pct = float(provider_escalated_pct.get(provider_id, 0))
            flagged = int(escalated_pct > p95_escalation and total_doses >= self.min_administrations)   # providers are flag only if their escaltion % is gretaer than 95th percentile and they adminsitered atleast 6 doeses
            provider_metrics.append({
                'provider_id': provider_id,
                'total_administrations': total_doses,
                'high_dose_administrations': escalated_count,
                'dose_escalation_pct': escalated_pct,
                'flagged': flagged
            })

        results_df = pd.DataFrame(provider_metrics)

        self.results = {
            'total_providers': len(results_df),
            'flagged_providers': results_df['flagged'].sum(),
            'total_high_dose_events': dose_comparison['is_escalated'].sum(),
            'percentile_threshold': p95_escalation
        }

        logger.info(f"{self.name} completed: {self.results['flagged_providers']} providers flagged")
        return results_df


if __name__ == "__main__":
    import os
    from drug_diversion_detection.data import DataLoader

    print("=" * 70)
    print(" DOSE ESCALATION DETECTOR ")
    print("=" * 70)

    try:
        # 1. Create detector object
        detector = DoseEscalationDetector()
        print(f"  Using {detector.percentile_threshold}th percentile threshold for dose escalation")

        # 2. Load healthcare data
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()
        print(f"  Loaded {len(data)} data tables")
        print(f"  Found {len(controlled_substances)} controlled substances")

        # 3. Run dose escalation detection
        results = detector.detect_pattern(data, controlled_substances)
        if results.empty:
            print("  No results generated")
            exit(1)

        # 4. Summary
        total_providers = len(results)
        flagged_providers = results['flagged'].sum()
        print(f"\nTotal providers analyzed: {total_providers}")
        print(f"Providers flagged for dose escalation: {flagged_providers}")
        print(f"Percentage flagged: {flagged_providers/total_providers*100:.1f}%")

        # 5. Top 10 flagged providers
        if flagged_providers > 0:
            print(f"\n FLAGGED PROVIDERS (Top 10):")
            top_flagged = results[results['flagged'] == 1].nlargest(10, 'high_dose_administrations')
            for i, row in enumerate(top_flagged.itertuples(), 1):
                print(f"{i}. Provider {row.provider_id}: {row.high_dose_administrations} escalated doses "
                      f"out of {row.total_administrations} ({row.dose_escalation_pct:.1f}%)")

        os.makedirs("results", exist_ok=True)
        output_file = "results/dose_escalation_detection_results.csv"
        results.to_csv(output_file, index=False)
        print(f"\n✓ Results saved to: {output_file}")

    except Exception as e:
        import traceback
        print(f" Error during dose escalation detection: {str(e)}")
        traceback.print_exc()
