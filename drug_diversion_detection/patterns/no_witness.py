"""
Missing Co-Signature (No Witness) on Controlled Substance Waste Detector.

Detects providers who frequently document controlled substance waste events 
without a required witness (cosignature). Uses 95th percentile threshold 
and minimum event count criteria for flagging.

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


class NoWitnessDetector(PatternDetector):
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("MissingWitnessWasteDetector", config)
        self.percentile_threshold = self.config.get("percentile_threshold", 95)
        self.min_cs_waste_events = self.config.get("min_cs_waste_events", 10)  # minimum controlled substance waste for a provider to be considered

    def detect_pattern(self, data: Dict[str, pd.DataFrame],
                       controlled_substances: Set[str]) -> pd.DataFrame:
        
        logger.info(f"Running {self.name} pattern detection...")

        if 'adc_transactions' not in data:
            raise ValueError("ADC transactions data required for MissingWitnessWasteDetector")

        adc_df = data['adc_transactions'].copy()
        if adc_df.empty:
            logger.warning("No ADC transaction data found.")
            return pd.DataFrame()

        # Step 1: Filter for valid waste events
        waste_df = adc_df[(adc_df['waste_qty'].notna()) & (adc_df['waste_qty'] > 0)]
        logger.info(f"Total waste events: {len(waste_df)}")

        # Step 2: Filter for controlled substance waste
        cs_waste_df = waste_df[waste_df['catalog_cd'].isin(controlled_substances)]
        logger.info(f"Controlled substance waste events: {len(cs_waste_df)}")

        if cs_waste_df.empty:
            logger.warning("No controlled substance waste events found.")
            return pd.DataFrame()

        # Step 3: Identify missing witness events
        witness_field = None
        for col in ['witnes_id']:
            if col in cs_waste_df.columns:
                witness_field = col
                break

        if not witness_field:
            logger.warning("No witness field found in ADC transactions.")
            cs_waste_df = cs_waste_df.copy()
            cs_waste_df['no_witness'] = np.nan
        else:
            cs_waste_df = cs_waste_df.copy()
            cs_waste_df['no_witness'] = cs_waste_df[witness_field].isna()

        
        provider_stats = []
        for provider_id, group in cs_waste_df.groupby('user_id'):
            total_cs_waste = len(group)
            no_witness_count = group['no_witness'].sum()
            no_witness_pct = (no_witness_count / total_cs_waste) * 100 if total_cs_waste > 0 else 0

            provider_stats.append({
                'provider_id': provider_id,
                'total_cs_waste': total_cs_waste,
                'no_witness_count': no_witness_count,
                'no_witness_pct': no_witness_pct
            })

        provider_metrics = pd.DataFrame(provider_stats)

        if provider_metrics.empty:
            logger.warning("No provider-level data could be computed.")
            return pd.DataFrame()

        
        valid_providers = provider_metrics[provider_metrics['no_witness_pct'] > 0]
        if valid_providers.empty:
            provider_metrics['flag'] = 0
            provider_metrics['pct_threshold'] = 0.0
            return provider_metrics

        p95_no_witness = np.percentile(valid_providers['no_witness_pct'], self.percentile_threshold)
        logger.info(f"95th percentile missing witness percentage: {p95_no_witness:.2f}%")

        provider_metrics['exceeds_threshold'] = provider_metrics['no_witness_pct'] > p95_no_witness
        provider_metrics['meets_min_events'] = provider_metrics['total_cs_waste'] >= self.min_cs_waste_events

        provider_metrics['flag'] = (
            provider_metrics['exceeds_threshold'] & provider_metrics['meets_min_events']
        ).astype(int)

        
        flagged = provider_metrics[provider_metrics['flag'] == 1]
        logger.info(f"Flagged {len(flagged)} providers (>{self.percentile_threshold}th percentile & ≥{self.min_cs_waste_events} CS waste events)")

        self.results = {
            "total_providers": len(provider_metrics),
            "flagged_providers": len(flagged),
            "p95_threshold": round(p95_no_witness, 2),
            "min_events_required": self.min_cs_waste_events
        }

        return provider_metrics


if __name__ == "__main__":
    import sys, os
    from drug_diversion_detection.data import DataLoader

    print("\n" + "=" * 80)
    print("PATTERN 6: MISSING CO-SIGNATURE ON CONTROLLED SUBSTANCE WASTE - ")
    print("=" * 80)

    detector = NoWitnessDetector()
    data_loader = DataLoader("output")
    data = data_loader.load_data()
    controlled_substances = data_loader.get_controlled_substances()

    results = detector.detect_pattern(data, controlled_substances)

    if not results.empty:
        output_file = "results/no_witness.csv"
        results.to_csv(output_file, index=False)

        print("\nFlagged Providers:")
        flagged = results[results['flag'] == 1].sort_values('no_witness_pct', ascending=False)
        for _, row in flagged.iterrows():
            print(f"  Provider {row['provider_id']}: "
                  f"{row['no_witness_count']} unwitnessed / {row['total_cs_waste']} CS waste "
                  f"({row['no_witness_pct']:.1f}%)")
    else:
        print("\n No providers flagged for missing co-signature on waste events.")

