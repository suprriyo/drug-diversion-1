"""
Cancelled order pattern detector.

Detects providers who administer medications on cancelled orders.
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

class CancelledOrderDetector(PatternDetector):
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("CancelledOrderDetector", config)
        self.percentile_threshold = self.config.get('cancelled_order_percentile', 95)  # flag providers whose % of canceeled activity is in top 5% (95th percentile)
        self.min_count_threshold = self.config.get('min_cancelled_count', 15) # ignore providers with very few events(<15)
    
    def detect_pattern(self, data: Dict[str, pd.DataFrame],controlled_substances: Set[str] = None) -> pd.DataFrame:
       
        logger.info(f"Running {self.name} pattern detection")
        
    
        if 'med_order_acute' not in data or 'med_admin' not in data or 'adc_transactions' not in data:
            raise ValueError("Data must include 'med_order_acute', 'med_admin', and 'adc_transactions'")

        med_order_acute = data['med_order_acute'].copy()
        med_admin = data['med_admin'].copy()
        adc_transactions = data['adc_transactions'].copy()
        
        # Step 1: Identify cancelled orders
        cancelled_orders = med_order_acute[
            med_order_acute['order_status'].str.contains('Cancelled|discontinue', case=False, na=False)
        ]
        cancelled_order_ids = set(cancelled_orders['order_id'].dropna().unique())
        logger.info(f"Cancelled orders found: {len(cancelled_order_ids)}")

        # Step 2: Find cancelled activity
        cancelled_admin = med_admin[med_admin['order_id'].isin(cancelled_order_ids)]
        cancelled_adc = adc_transactions[adc_transactions['order_id'].isin(cancelled_order_ids)]

        # Step 3: Count per provider
        provider_cancelled = {}

        for provider_id, count in cancelled_admin['admin_prsnl_id'].value_counts().items():
            provider_cancelled[provider_id] = provider_cancelled.get(provider_id, 0) + count
        for provider_id, count in cancelled_adc['user_id'].value_counts().items():
            provider_cancelled[provider_id] = provider_cancelled.get(provider_id, 0) + count

        # Step 4: Total activity per provider
        all_providers = set(med_admin['admin_prsnl_id'].unique()).union(adc_transactions['user_id'].unique())
        admin_total = med_admin.groupby('admin_prsnl_id').size()
        adc_total = adc_transactions.groupby('user_id').size()

        provider_metrics_list = []
        cancelled_pct_list = []

        for provider_id in all_providers:
            cancelled_count = provider_cancelled.get(provider_id, 0)
            total_activity = 0
            if provider_id in admin_total.index:
                total_activity += admin_total[provider_id]
            if provider_id in adc_total.index:
                total_activity += adc_total[provider_id]
            
            cancelled_pct = (cancelled_count / total_activity * 100) if total_activity > 0 else 0

            provider_metrics_list.append({
                'provider_id': provider_id,
                'cancelled_order_admin': cancelled_count,
                'total_activity': total_activity,
                'cancelled_order_pct': cancelled_pct
            })

            if cancelled_pct > 0:
                cancelled_pct_list.append(cancelled_pct)

        provider_metrics = pd.DataFrame(provider_metrics_list)

        
        if cancelled_pct_list:
            p95_cancelled_pct = np.percentile(cancelled_pct_list, self.percentile_threshold)
            count_threshold = self.min_count_threshold

            provider_metrics['cancelled_order_flag'] = (
                (provider_metrics['cancelled_order_pct'] > p95_cancelled_pct) &
                (provider_metrics['cancelled_order_admin'] > count_threshold)
            ).astype(int)

            provider_metrics['pct_threshold'] = p95_cancelled_pct
            provider_metrics['count_threshold'] = count_threshold
        else:
            provider_metrics['cancelled_order_flag'] = 0
            provider_metrics['pct_threshold'] = 0
            provider_metrics['count_threshold'] = 0

        logger.info(f"{self.name} completed: {provider_metrics['cancelled_order_flag'].sum()} providers flagged")
        return provider_metrics


if __name__ == "__main__":
    
    import sys
    import os
    import pandas as pd

    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)

    from drug_diversion_detection.patterns.cancelled_order import CancelledOrderDetector

    print("=" * 70)
    print(" CANCELLED ORDER DETECTOR ")
    print("=" * 70)

    try: 
        
        print("1. Creating CancelledOrderDetector...")
        detector = CancelledOrderDetector()
        print(f"    Using 95th percentile + minimum count threshold (>15 events)")
        print(f"    Both conditions must be met (AND logic)")

        
        print("\n2. Loading healthcare data...")
        data_path = "output"
        data_files = {
          'med_order_acute': 'med_order_acute.parquet',
          'med_admin': 'med_admin_event_injected.parquet',
          'adc_transactions': 'adc_transactions_cleaned.parquet'
      }

        data = {}
        for key, file_name in data_files.items():
          full_path = os.path.join(data_path, file_name)
          if not os.path.exists(full_path):
            raise FileNotFoundError(f"{full_path} not found")
          data[key] = pd.read_parquet(full_path)


        print(f"   ✓ Loaded {len(data)} data tables")

        
        print("\n3. Running cancelled order detection...")
        results = detector.detect_pattern(data)

        if results.empty:
            print("    No results generated")
            exit(1)

        
        total_providers = len(results)
        flagged_providers = results['cancelled_order_flag'].sum()

        print(f"\nSummary:")
        print(f"  Total providers analyzed: {total_providers}")
        print(f"  Providers flagged for cancelled orders: {flagged_providers}")
        print(f"  Percentage flagged: {flagged_providers/total_providers*100:.1f}%\n")

        
        flagged = results[results['cancelled_order_flag'] == 1].sort_values('cancelled_order_pct', ascending=False)
        if not flagged.empty:
            print("Top flagged providers (by % cancelled activity):")
            print(f"{'Provider ID':<12} {'Cancelled':<10} {'Total Activity':<15} {'% Cancelled':<12}")
            print("-"*55)
            for _, row in flagged.iterrows():
                print(f"{row['provider_id']:<12} {row['cancelled_order_admin']:<10} {row['total_activity']:<15} {row['cancelled_order_pct']:.2f}")
        else:
            print("No providers flagged for excessive cancelled orders")

        
        output_file = "results/cancelled_order_detection_results.csv"
        os.makedirs("results", exist_ok=True)
        results.to_csv(output_file, index=False)
        print(f"\nResults saved to {output_file}")

        print("\n CANCELLED ORDER DETECTION COMPLETED!")

    except Exception as e:
        print(f" Error during cancelled order detection: {str(e)}")
        import traceback
        traceback.print_exc()
