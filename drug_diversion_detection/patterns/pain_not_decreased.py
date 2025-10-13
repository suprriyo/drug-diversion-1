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

class PainNotDecreasedDetector(PatternDetector):

    SUSPICIOUS_ROLES = {'Pharmacist', 'Technician'}
    EXPECTED_ROLES = {'Staff Nurse', 'Charge Nurse', 'Attending Physician', 'Consultant'}

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("PainNotDecreasedDetector", config)
        self.percentile_threshold = self.config.get('pain_not_decreased_percentile', 95) # Only flag the top 5% of providers who fail to reduce pain most often.
        self.expected_role_min_assessments = self.config.get('expected_role_min_assessments', 15) # if a nurse only gave one or two doses, we don’t want to flag them based on tiny data.
        self.time_before_hours = self.config.get('time_before_hours', 2)
        self.time_after_hours = self.config.get('time_after_hours', 4)

    def detect_pattern(self, data: Dict[str, pd.DataFrame], controlled_substances: Set[str], provider_roles: Dict[int, str] = None) -> pd.DataFrame:
        if 'med_admin' not in data or 'pain_doc' not in data:
            logger.warning("Required tables missing, skipping pattern detection.")
            return pd.DataFrame()

        med_admin_df = data['med_admin'].copy()
        pain_df = data['pain_doc'].copy()
        
        med_admin_df['admin_datetime'] = pd.to_datetime(med_admin_df['administration_dt_tm'])
        pain_df['pain_datetime'] = pd.to_datetime(pain_df['performed_dt_tm'])

        
        pain_df['pain_score'] = pd.to_numeric(pain_df['result'], errors='coerce')
        pain_df = pain_df[pain_df['pain_score'].notna()]

        
        pain_df_high = pain_df[pain_df['pain_score'] > 4] # Only consider pain > 4 (moderate or severe pain) → makes sense because we care about significant pain, not small fluctuations.
        total_pain_events = len(pain_df_high)

        
        pain_responses = []
        for _, admin in med_admin_df.iterrows():
            patient_id = admin['person_id']
            admin_time = admin['admin_datetime']
            provider_id = admin['admin_prsnl_id']

            patient_pain = pain_df_high[pain_df_high['person_id'] == patient_id]
            if patient_pain.empty:
                continue

            
            pain_before = patient_pain[
                (patient_pain['pain_datetime'] < admin_time) &
                (patient_pain['pain_datetime'] >= admin_time - pd.Timedelta(hours=self.time_before_hours))
            ]
            pain_after = patient_pain[
                (patient_pain['pain_datetime'] > admin_time) &
                (patient_pain['pain_datetime'] <= admin_time + pd.Timedelta(hours=self.time_after_hours))
            ]
            if pain_before.empty or pain_after.empty:
                continue

            last_before = pain_before.iloc[-1]['pain_score']
            first_after = pain_after.iloc[0]['pain_score']

            if last_before > 4:
                pain_responses.append({
                    'provider_id': provider_id,
                    'pain_not_decreased': int(first_after >= last_before)
                })

        total_not_decreased_events = sum([r['pain_not_decreased'] for r in pain_responses])

        if not pain_responses:
            return pd.DataFrame()

        pain_df_resp = pd.DataFrame(pain_responses)

        # Provider-level counts and percentages
        provider_total = pain_df_resp.groupby('provider_id').size()
        provider_not_decreased = pain_df_resp[pain_df_resp['pain_not_decreased'] == 1].groupby('provider_id').size()
        provider_pct = (provider_not_decreased / provider_total * 100).fillna(0)

        # Compute 95th percentile threshold
        valid_pct_values = provider_pct[provider_pct > 0]
        p95 = np.percentile(valid_pct_values, self.percentile_threshold) if len(valid_pct_values) > 0 else 0 # We only want to flag providers who are much worse than peers.

        # Assemble final features per provider
        features = {}
        for provider_id in provider_total.index:
            total = provider_total[provider_id]
            no_dec = provider_not_decreased.get(provider_id, 0)
            pct = provider_pct[provider_id]
            role = provider_roles.get(provider_id, 'Unknown') if provider_roles else 'Unknown'

            if role in self.SUSPICIOUS_ROLES:
                flagged = pct > p95
            elif role in self.EXPECTED_ROLES:
                flagged = (pct > p95) and (total >= self.expected_role_min_assessments)
            else:
                flagged = False

            features[provider_id] = {
                'pattern8_pain_not_decreased_pct': pct,
                'pattern8_pain_not_decreased_count': no_dec,
                'pattern8_pain_total_assessments': total,
                'pattern8_above_p95': int(flagged),
                'role': role
            }

        result_rows = []
        for pid, feat in features.items():
            row = {'provider_id': pid}
            row.update(feat)
            result_rows.append(row)

        result_df = pd.DataFrame(result_rows)
        self.results = {
            'total_providers': len(result_df),
            'flagged_providers': result_df['pattern8_above_p95'].sum(),
            'p95_threshold': p95,
            'total_pain_events': total_pain_events,
            'total_not_decreased_events': total_not_decreased_events
        }

        return result_df


if __name__ == "__main__":
    import os
    from drug_diversion_detection.data import DataLoader

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("="*80)
    print("PATTERN 8: PAIN SCORE NOT DECREASING - ROLE-BASED SUSPICION")
    print("="*80)

    data_loader = DataLoader("output")
    data = data_loader.load_data()
    controlled_substances = data_loader.get_controlled_substances()
    personnel_df = data_loader.get_data('personnel')
    provider_roles = dict(zip(personnel_df['personnel_id'], personnel_df['position']))

    detector = PainNotDecreasedDetector()
    results = detector.detect_pattern(data, controlled_substances, provider_roles)

    total_pain_events = detector.results.get('total_pain_events', 0)
    total_not_decreased_events = detector.results.get('total_not_decreased_events', 0)

    print(f"\nPain response events (pain >4): {total_pain_events}")
    print(f"Pain not decreased events: {total_not_decreased_events}")

    if results.empty:
        print("No pain response events found")
    else:
        p95_threshold = detector.results['p95_threshold']
        flagged_count = results['pattern8_above_p95'].sum()

        print("\nPain Not Decreased Statistics:")
        print(f"  95th percentile: {p95_threshold:.2f}%")
        print(f"Providers flagged (role-based criteria): {flagged_count}")

        
        flagged_providers = results[results['pattern8_above_p95'] == 1].copy()
        role_priority = {role: i for i, role in enumerate(detector.SUSPICIOUS_ROLES.union(detector.EXPECTED_ROLES))}
        flagged_providers['role_order'] = flagged_providers['role'].map(lambda r: role_priority.get(r, 99))
        flagged_providers.sort_values(by=['role_order', 'pattern8_pain_not_decreased_pct'],
                                      ascending=[True, False], inplace=True)
        flagged_providers.drop(columns=['role_order'], inplace=True)

        print("\nFlagged providers (SUSPICIOUS ROLES FIRST):")
        for _, row in flagged_providers.iterrows():
            role = row['role']
            reason = "SUSPICIOUS ROLE" if role in detector.SUSPICIOUS_ROLES else "High percentage"
            print(f"  Provider {row['provider_id']} ({role}) [{reason}]: "
                  f"{row['pattern8_pain_not_decreased_count']}/"
                  f"{row['pattern8_pain_total_assessments']} pain not decreased "
                  f"({row['pattern8_pain_not_decreased_pct']:.1f}%)")

        
        suspicious_flagged = sum((results['pattern8_above_p95']==1) & 
                                 (results['role'].isin(detector.SUSPICIOUS_ROLES)))
        expected_flagged = sum((results['pattern8_above_p95']==1) & 
                               (results['role'].isin(detector.EXPECTED_ROLES)))
        print("\nBreakdown by role type:")
        print(f"  Suspicious roles (Pharmacist/Technician): {suspicious_flagged} flagged")
        print(f"  Expected roles (Nurses/Physicians): {expected_flagged} flagged")
        print(f"  Total: {flagged_count} flagged")

    os.makedirs("results", exist_ok=True)
    output_file = "results/pain_not_decreased_detection_results.csv"
    results.to_csv(output_file, index=False)
    print(f"\nCSV saved to {output_file}")
