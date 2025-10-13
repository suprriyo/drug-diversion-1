"""
Excessive waste pattern detector.

Detects providers with unusually high medication waste rates.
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


class ExcessiveWasteDetector(PatternDetector):
    

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("ExcessiveWasteDetector", config)
        self.excessive_waste_threshold = self.config.get('excessive_waste_threshold', 0.5) # a single transaction is consider exccesive if >=50% of waste of dose was wasted
        self.percentile_flag = self.config.get('excessive_waste_percentile', 95)  # among all providers,the top 5% in terms of exceesive waste are flagged

    def detect_pattern(self, data: Dict[str, pd.DataFrame],
                       controlled_substances: Set[str]) -> pd.DataFrame:
        
        logger.info(f"Running {self.name} pattern detection")

        # Collect all ADC transactions
        adc_transactions = data.get('adc_transactions', pd.DataFrame())
        if adc_transactions.empty:
            logger.warning("No ADC transactions found")
            return pd.DataFrame()

        # Filter controlled substances
        waste_records = adc_transactions[
            adc_transactions['catalog_cd'].isin(controlled_substances) &   # only rows where there was actual waste of controlled substance
            adc_transactions['waste_qty'].notna() &
            (adc_transactions['waste_qty'] > 0)
        ].copy()

        if waste_records.empty:
            logger.warning("No waste events found for controlled substances")
            return pd.DataFrame()

        
        waste_records['qty_numeric'] = waste_records['qty'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)
        waste_records = waste_records[waste_records['qty_numeric'].notna() & (waste_records['qty_numeric'] > 0)].copy()

        # Compute waste percentage
        waste_records['waste_pct'] = (waste_records['waste_qty'] / waste_records['qty_numeric']) * 100

        # Identify excessive waste (≥50%)
        waste_records['is_excessive_waste'] = waste_records['waste_pct'] >= (self.excessive_waste_threshold * 100)

        # Provider-level aggregation
        provider_total_waste = waste_records.groupby('user_id').size()
        provider_excessive_waste = waste_records[waste_records['is_excessive_waste']].groupby('user_id').size()
        provider_excessive_pct = (provider_excessive_waste / provider_total_waste * 100).fillna(0)

        
        provider_metrics = pd.DataFrame({
            'provider_id': provider_total_waste.index,
            'total_waste_events': provider_total_waste.values,
            'excessive_waste_events': [provider_excessive_waste.get(pid, 0) for pid in provider_total_waste.index],
            'excessive_waste_pct': [provider_excessive_pct.get(pid, 0) for pid in provider_total_waste.index],
            'total_waste_amount': [waste_records[waste_records['user_id'] == pid]['waste_qty'].sum() for pid in provider_total_waste.index],
            'avg_waste_ratio': [waste_records[waste_records['user_id'] == pid]['waste_pct'].mean() for pid in provider_total_waste.index]
        })

        
        pct_values = provider_metrics['excessive_waste_pct'][provider_metrics['excessive_waste_pct'] > 0]
        threshold_pct = np.percentile(pct_values, self.percentile_flag) if not pct_values.empty else 0   # got 33.3 means a provider excessive_waste_pct must be greater than 33.33%
        provider_metrics['excessive_waste_flag'] = (provider_metrics['excessive_waste_pct'] > threshold_pct).astype(int)
        provider_metrics['pct_threshold'] = threshold_pct

        
        self.results = {
            'total_providers': len(provider_metrics),
            'flagged_providers': provider_metrics['excessive_waste_flag'].sum(),
            'total_waste_events': len(waste_records),
            'total_excessive_waste_events': waste_records['is_excessive_waste'].sum(),
            'threshold_pct': threshold_pct,
            'mean_excessive_waste_pct': provider_metrics['excessive_waste_pct'].mean()
        }

        logger.info(f"{self.name} completed: {self.results['flagged_providers']} providers flagged")
        return provider_metrics




if __name__ == "__main__":
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)

    from drug_diversion_detection.data import DataLoader

    print("=" * 70)
    print(" EXCESSIVE WASTE DETECTOR - SINGLE-FUNCTION VERSION")
    print("=" * 70)

    try:
        detector = ExcessiveWasteDetector()
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()

        results = detector.detect_pattern(data, controlled_substances)

        if results.empty:
            print(" No results generated")
            exit(1)

        flagged_providers = results[results['excessive_waste_flag'] == 1]
        print(f"\nTotal providers analyzed: {len(results)}")
        print(f"Providers flagged for excessive waste: {len(flagged_providers)}")
        print(f"Percentage flagged: {len(flagged_providers)/len(results)*100:.1f}%")

        
        if not flagged_providers.empty:
            print("\n FLAGGED PROVIDERS (Excessive Waste):")
            for _, row in flagged_providers.sort_values('excessive_waste_pct', ascending=False).iterrows():
                print(f"  Provider {row['provider_id']}: "
                      f"{row['excessive_waste_events']} events with ≥50% waste out of "
                      f"{row['total_waste_events']} total ({row['excessive_waste_pct']:.1f}%)")

        
        os.makedirs("results", exist_ok=True)
        output_file = "results/excessive_waste_detection_results.csv"
        results.to_csv(output_file, index=False)
        print(f"\n✓ Results saved to: {output_file}")

    except Exception as e:
        print(f" Error during excessive waste detection: {str(e)}")
        import traceback
        traceback.print_exc()
