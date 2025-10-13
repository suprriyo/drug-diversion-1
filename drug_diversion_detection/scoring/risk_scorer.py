

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Optional, Tuple
import os
from datetime import datetime

logger = logging.getLogger(__name__)


class RiskScorer:
   
    
    def __init__(self, config: Dict[str, Any] = None):
       
        self.config = config or {}
        
        # Risk scoring parameters - Increased pattern weight to reduce false negatives
        scoring_params = self.config.get('risk_scoring', {})
        self.model_weight = scoring_params.get('model_weight', 0.4)  # Reduced ML weight
        self.pattern_weight = scoring_params.get('pattern_weight', 0.6)  # Increased pattern weight
        
        # Risk level thresholds - More sensitive to reduce false negatives
        self.high_risk_percentile = scoring_params.get('high_risk_percentile', 90)  # Top 10% instead of 5%
        self.medium_risk_percentile = scoring_params.get('medium_risk_percentile', 70)  # Top 30% instead of 25%
        
        # Output configuration
        self.output_dir = self.config.get('output_dir', 'output')
        
        # Results storage
        self.provider_scores: Optional[pd.DataFrame] = None
        self.feature_importance: Dict[str, float] = {}
        self.scoring_summary: Dict[str, Any] = {}
        
    def calculate_risk_scores(self, 
                            model_predictions: pd.DataFrame,
                            feature_matrix: pd.DataFrame,
                            feature_importance: Dict[str, float] = None) -> pd.DataFrame:
        
        logger.info("Calculating comprehensive risk scores")
        
        # Store feature importance for explanations
        if feature_importance:
            self.feature_importance = feature_importance
        
        # Merge model predictions with feature matrix
        risk_data = model_predictions.merge(
            feature_matrix, 
            on='provider_id', 
            how='inner'
        )
        
        if risk_data.empty:
            logger.warning("No data available for risk scoring")
            return pd.DataFrame()
        
        # Calculate pattern-based risk score
        risk_data = self._calculate_pattern_risk_score(risk_data)
        
        # Combine model and pattern scores (requirement 4.1)
        risk_data['combined_risk_score'] = (
            self.model_weight * risk_data['risk_score'] + 
            self.pattern_weight * risk_data['pattern_risk_score']
        )
        
        # Generate risk levels and rankings (requirement 4.1, 4.2)
        risk_data = self._assign_risk_levels(risk_data)
        
        # Generate explanations (requirement 4.2)
        risk_data = self._generate_explanations(risk_data)
        
        # Store results
        self.provider_scores = risk_data
        
        # Generate scoring summary
        self._generate_scoring_summary()
        
        logger.info(f"Risk scores calculated for {len(risk_data)} providers")
        
        return risk_data
    
    def _calculate_pattern_risk_score(self, risk_data: pd.DataFrame) -> pd.DataFrame:
       
        risk_data = risk_data.copy()
        
        # Identify pattern flag columns
        flag_columns = [col for col in risk_data.columns if col.endswith('_flag')]
        
        if not flag_columns:
            logger.warning("No pattern flag columns found")
            risk_data['pattern_risk_score'] = 0
            risk_data['pattern_count'] = 0
            return risk_data
        
        # Count flagged patterns per provider
        risk_data['pattern_count'] = risk_data[flag_columns].sum(axis=1)
        
        # Calculate weighted pattern score based on pattern severity
        pattern_weights = self._get_pattern_weights()
        
        weighted_score = 0
        total_weight = 0
        
        for flag_col in flag_columns:
            pattern_name = flag_col.replace('_flag', '')
            weight = pattern_weights.get(pattern_name, 1.0)
            
            weighted_score += risk_data[flag_col] * weight
            total_weight += weight
        
        # Normalize to 0-100 scale
        if total_weight > 0:
            risk_data['pattern_risk_score'] = (weighted_score / total_weight) * 100
        else:
            risk_data['pattern_risk_score'] = 0
        
        # Apply pattern count multiplier for providers with many flags
        pattern_multiplier = np.minimum(1 + (risk_data['pattern_count'] - 1) * 0.1, 2.0)
        risk_data['pattern_risk_score'] *= pattern_multiplier
        
        # Cap at 100
        risk_data['pattern_risk_score'] = np.minimum(risk_data['pattern_risk_score'], 100)
        
        return risk_data
    
    def _get_pattern_weights(self) -> Dict[str, float]:
       
        
        # Pattern weights - Increased for high-risk behaviors to reduce false negatives
        default_weights = {
            'high_volume': 2.0,           # Highest risk - excessive usage (increased)
            'excessive_waste': 1.8,       # Very suspicious - potential diversion (increased)
            'cancelled_order': 1.6,       # Concerning behavior (increased)
            'adc_no_admin': 1.5,         # ADC pulls without admin (increased)
            'no_witness': 1.4,           # Lack of witnessing is concerning (increased)
            'dose_escalation': 1.3,       # May indicate tolerance/diversion
            'larger_pull': 1.2,          # Pulling larger amounts (increased)
            'late_night': 1.1,           # Late night activity is moderately suspicious
            'no_admin_60min': 1.0,       # Delayed administration (increased)
            'pain_not_decreased': 0.9,   # Pain management issues (increased)
            'post_discharge': 0.8        # Post-discharge activity (increased)
        }
        
        # Allow configuration override
        config_weights = self.config.get('pattern_weights', {})
        default_weights.update(config_weights)
        
        return default_weights
    
    def _assign_risk_levels(self, risk_data: pd.DataFrame) -> pd.DataFrame:
        
        risk_data = risk_data.copy()
        
        # Sort by combined risk score (descending)
        risk_data = risk_data.sort_values('combined_risk_score', ascending=False)
        risk_data['risk_rank'] = range(1, len(risk_data) + 1)
        
        # Calculate percentile thresholds
        high_threshold = np.percentile(risk_data['combined_risk_score'], self.high_risk_percentile)
        medium_threshold = np.percentile(risk_data['combined_risk_score'], self.medium_risk_percentile)
        
        # Assign risk levels (requirement 4.1, 4.4)
        def assign_level(score):
            if score >= high_threshold:
                return 'High'
            elif score >= medium_threshold:
                return 'Medium'
            else:
                return 'Low'
        
        risk_data['risk_level'] = risk_data['combined_risk_score'].apply(assign_level)
        
        # Log risk level distribution
        level_counts = risk_data['risk_level'].value_counts()
        logger.info(f"Risk level distribution: {level_counts.to_dict()}")
        
        return risk_data
    
    def _generate_explanations(self, risk_data: pd.DataFrame) -> pd.DataFrame:
       
        risk_data = risk_data.copy()
        
        # Identify flagged patterns for each provider
        flag_columns = [col for col in risk_data.columns if col.endswith('_flag')]
        
        flagged_patterns = []
        pattern_details = []
        
        for idx, row in risk_data.iterrows():
            provider_flags = []
            provider_details = []
            
            for flag_col in flag_columns:
                if row[flag_col] == 1:
                    pattern_name = flag_col.replace('_flag', '')
                    provider_flags.append(pattern_name)
                    
                    # Get specific metrics for this pattern
                    detail = self._get_pattern_detail(row, pattern_name)
                    if detail:
                        provider_details.append(detail)
            
            flagged_patterns.append(provider_flags)
            pattern_details.append('; '.join(provider_details))
        
        risk_data['flagged_patterns'] = flagged_patterns
        risk_data['pattern_details'] = pattern_details
        
        # Generate risk explanation summary
        risk_explanations = []
        for idx, row in risk_data.iterrows():
            explanation = self._generate_risk_explanation(row)
            risk_explanations.append(explanation)
        
        risk_data['risk_explanation'] = risk_explanations
        
        return risk_data
    
    def _get_pattern_detail(self, provider_row: pd.Series, pattern_name: str) -> str:
        
        details = {
            'high_volume': lambda row: f"High volume: {row.get(f'{pattern_name}_cs_admin_count', 'N/A')} CS administrations",
            'late_night': lambda row: f"Late night: {row.get(f'{pattern_name}_late_night_ratio', 0)*100:.1f}% activity 10PM-7AM",
            'cancelled_order': lambda row: f"Cancelled orders: {row.get(f'{pattern_name}_cancelled_order_pct', 0)*100:.1f}% of administrations",
            'excessive_waste': lambda row: f"Excessive waste: {row.get(f'{pattern_name}_excessive_waste_pct', 0)*100:.1f}% waste rate",
            'dose_escalation': lambda row: f"Dose escalation: {row.get(f'{pattern_name}_dose_escalation_count', 'N/A')} escalations",
            'no_witness': lambda row: f"No witness: {row.get(f'{pattern_name}_no_witness_pct', 0)*100:.1f}% unwitnessed",
            'adc_no_admin': lambda row: f"ADC no admin: {row.get(f'{pattern_name}_no_admin_pct', 0)*100:.1f}% pulls without admin",
            'larger_pull': lambda row: f"Larger pulls: {row.get(f'{pattern_name}_larger_pull_pct', 0)*100:.1f}% oversized",
            'no_admin_60min': lambda row: f"Delayed admin: {row.get(f'{pattern_name}_delayed_admin_pct', 0)*100:.1f}% delayed >60min",
            'pain_not_decreased': lambda row: f"Pain not decreased: {row.get(f'{pattern_name}_no_improvement_pct', 0)*100:.1f}% no improvement",
            'post_discharge': lambda row: f"Post-discharge: {row.get(f'{pattern_name}_post_discharge_admin', 'N/A')} administrations"
        }
        
        detail_func = details.get(pattern_name)
        if detail_func:
            try:
                return detail_func(provider_row)
            except Exception as e:
                logger.debug(f"Error generating detail for {pattern_name}: {e}")
                return f"{pattern_name.replace('_', ' ').title()}: flagged"
        
        return f"{pattern_name.replace('_', ' ').title()}: flagged"
    
    def _generate_risk_explanation(self, provider_row: pd.Series) -> str:
       
        risk_level = provider_row.get('risk_level', 'Unknown')
        pattern_count = provider_row.get('pattern_count', 0)
        model_score = provider_row.get('risk_score', 0)
        combined_score = provider_row.get('combined_risk_score', 0)
        
        if risk_level == 'High':
            explanation = f"HIGH RISK (Score: {combined_score:.1f}): "
        elif risk_level == 'Medium':
            explanation = f"MEDIUM RISK (Score: {combined_score:.1f}): "
        else:
            explanation = f"LOW RISK (Score: {combined_score:.1f}): "
        
        if pattern_count > 0:
            explanation += f"Flagged for {pattern_count} suspicious pattern(s). "
        
        if model_score > 75:
            explanation += "ML model indicates highly anomalous behavior. "
        elif model_score > 50:
            explanation += "ML model indicates moderately anomalous behavior. "
        
        if pattern_count == 0 and model_score <= 50:
            explanation += "No significant suspicious patterns detected."
        
        return explanation
    
    def _generate_scoring_summary(self) -> None:
        
        if self.provider_scores is None or self.provider_scores.empty:
            return
        
        df = self.provider_scores
        
        self.scoring_summary = {
            'total_providers': len(df),
            'risk_level_distribution': df['risk_level'].value_counts().to_dict(),
            'score_statistics': {
                'mean_combined_score': float(df['combined_risk_score'].mean()),
                'median_combined_score': float(df['combined_risk_score'].median()),
                'std_combined_score': float(df['combined_risk_score'].std()),
                'min_combined_score': float(df['combined_risk_score'].min()),
                'max_combined_score': float(df['combined_risk_score'].max())
            },
            'pattern_statistics': {
                'mean_pattern_count': float(df['pattern_count'].mean()),
                'max_pattern_count': int(df['pattern_count'].max()),
                'providers_with_patterns': int((df['pattern_count'] > 0).sum())
            },
            'high_risk_providers': int((df['risk_level'] == 'High').sum()),
            'anomaly_detection': {
                'total_anomalies': int(df['is_anomaly'].sum()),
                'anomaly_rate': float(df['is_anomaly'].mean())
            }
        }
    
    def export_results(self, output_prefix: str = None) -> Dict[str, str]:
        """
        Export risk scoring results to CSV files with detailed breakdowns.
        
        Args:
            output_prefix: Optional prefix for output filenames
            
        Returns:
            Dictionary mapping output types to file paths
        """
        if self.provider_scores is None or self.provider_scores.empty:
            logger.error("No risk scores available for export")
            return {}
        
        logger.info("Exporting risk scoring results")
        
        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Generate timestamp for unique filenames
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = f"{output_prefix}_{timestamp}" if output_prefix else timestamp
        
        exported_files = {}
        
        # 1. Main provider risk scores (requirement 4.3)
        main_file = self._export_provider_risk_scores(prefix)
        exported_files['provider_risk_scores'] = main_file
        
        # 2. Top providers detailed breakdown (requirement 4.3)
        top_file = self._export_top_providers(prefix)
        exported_files['top_providers'] = top_file
        
        # 3. Performance report (requirement 4.3)
        report_file = self._export_performance_report(prefix)
        exported_files['performance_report'] = report_file
        
        logger.info(f"Results exported to {len(exported_files)} files in {self.output_dir}")
        
        return exported_files
    
    def _export_provider_risk_scores(self, prefix: str) -> str:
        """
        Export main provider risk scores CSV.
        
        Args:
            prefix: Filename prefix
            
        Returns:
            Path to exported file
        """
        filename = f"{prefix}_provider_risk_scores.csv"
        filepath = os.path.join(self.output_dir, filename)
        
        # Select columns for main export
        export_columns = [
            'provider_id', 'risk_rank', 'combined_risk_score', 'risk_level',
            'pattern_count', 'flagged_patterns', 'risk_explanation',
            'risk_score', 'pattern_risk_score', 'is_anomaly'
        ]
        
        # Include available columns only
        available_columns = [col for col in export_columns if col in self.provider_scores.columns]
        
        export_df = self.provider_scores[available_columns].copy()
        
        # Format flagged_patterns as string
        if 'flagged_patterns' in export_df.columns:
            export_df['flagged_patterns'] = export_df['flagged_patterns'].apply(
                lambda x: ', '.join(x) if isinstance(x, list) else str(x)
            )
        
        # Round numeric columns
        numeric_columns = ['combined_risk_score', 'risk_score', 'pattern_risk_score']
        for col in numeric_columns:
            if col in export_df.columns:
                export_df[col] = export_df[col].round(2)
        
        export_df.to_csv(filepath, index=False)
        logger.info(f"Exported provider risk scores to {filepath}")
        
        return filepath
    
    def _export_top_providers(self, prefix: str, top_n: int = 20) -> str:
       
        filename = f"{prefix}_top_providers.csv"
        filepath = os.path.join(self.output_dir, filename)
        
        # Get top N providers by risk score
        top_providers = self.provider_scores.nlargest(top_n, 'combined_risk_score').copy()
        
        # Select detailed columns for top providers
        detail_columns = [
            'provider_id', 'risk_rank', 'combined_risk_score', 'risk_level',
            'pattern_count', 'flagged_patterns', 'pattern_details',
            'risk_explanation', 'risk_score', 'pattern_risk_score'
        ]
        
        # Add pattern-specific metrics
        pattern_columns = [col for col in self.provider_scores.columns 
                          if any(pattern in col for pattern in ['_count', '_pct', '_ratio', '_admin']) 
                          and not col.endswith('_flag')]
        
        all_columns = detail_columns + pattern_columns
        available_columns = [col for col in all_columns if col in top_providers.columns]
        
        export_df = top_providers[available_columns].copy()
        
        # Format list columns as strings
        list_columns = ['flagged_patterns']
        for col in list_columns:
            if col in export_df.columns:
                export_df[col] = export_df[col].apply(
                    lambda x: ', '.join(x) if isinstance(x, list) else str(x)
                )
        
        # Round numeric columns
        for col in export_df.columns:
            if col not in ['provider_id', 'risk_rank', 'pattern_count']:
                try:
                    if export_df[col].dtype in ['float64', 'float32']:
                        export_df[col] = export_df[col].round(3)
                except (AttributeError, TypeError):
                    # Skip columns that don't have numeric dtypes
                    continue
        
        export_df.to_csv(filepath, index=False)
        logger.info(f"Exported top {len(export_df)} providers to {filepath}")
        
        return filepath
    
    def _export_performance_report(self, prefix: str) -> str:
        
        filename = f"{prefix}_performance_report.txt"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            f.write("DRUG DIVERSION DETECTION - PERFORMANCE REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            # Generate timestamp
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Overall statistics
            f.write("OVERALL STATISTICS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total providers analyzed: {self.scoring_summary['total_providers']}\n")
            f.write(f"Providers with suspicious patterns: {self.scoring_summary['pattern_statistics']['providers_with_patterns']}\n")
            f.write(f"High-risk providers identified: {self.scoring_summary['high_risk_providers']}\n")
            f.write(f"ML anomalies detected: {self.scoring_summary['anomaly_detection']['total_anomalies']}\n")
            f.write(f"Anomaly detection rate: {self.scoring_summary['anomaly_detection']['anomaly_rate']:.2%}\n\n")
            
            # Risk level distribution
            f.write("RISK LEVEL DISTRIBUTION\n")
            f.write("-" * 25 + "\n")
            for level, count in self.scoring_summary['risk_level_distribution'].items():
                percentage = count / self.scoring_summary['total_providers'] * 100
                f.write(f"{level} Risk: {count} providers ({percentage:.1f}%)\n")
            f.write("\n")
            
            # Score statistics
            f.write("RISK SCORE STATISTICS\n")
            f.write("-" * 22 + "\n")
            stats = self.scoring_summary['score_statistics']
            f.write(f"Mean combined score: {stats['mean_combined_score']:.2f}\n")
            f.write(f"Median combined score: {stats['median_combined_score']:.2f}\n")
            f.write(f"Score standard deviation: {stats['std_combined_score']:.2f}\n")
            f.write(f"Score range: {stats['min_combined_score']:.2f} - {stats['max_combined_score']:.2f}\n\n")
            
            # Pattern statistics
            f.write("PATTERN DETECTION STATISTICS\n")
            f.write("-" * 30 + "\n")
            pattern_stats = self.scoring_summary['pattern_statistics']
            f.write(f"Average patterns per provider: {pattern_stats['mean_pattern_count']:.2f}\n")
            f.write(f"Maximum patterns flagged: {pattern_stats['max_pattern_count']}\n")
            f.write(f"Providers with patterns: {pattern_stats['providers_with_patterns']}\n\n")
            
            # Pattern frequency analysis
            if self.provider_scores is not None:
                f.write("PATTERN FREQUENCY ANALYSIS\n")
                f.write("-" * 28 + "\n")
                
                flag_columns = [col for col in self.provider_scores.columns if col.endswith('_flag')]
                pattern_frequencies = {}
                
                for flag_col in flag_columns:
                    pattern_name = flag_col.replace('_flag', '').replace('_', ' ').title()
                    frequency = self.provider_scores[flag_col].sum()
                    percentage = frequency / len(self.provider_scores) * 100
                    pattern_frequencies[pattern_name] = (frequency, percentage)
                
                # Sort by frequency
                sorted_patterns = sorted(pattern_frequencies.items(), 
                                       key=lambda x: x[1][0], reverse=True)
                
                for pattern_name, (freq, pct) in sorted_patterns:
                    f.write(f"{pattern_name}: {freq} providers ({pct:.1f}%)\n")
                f.write("\n")
            
            # Feature importance (if available)
            if self.feature_importance:
                f.write("FEATURE IMPORTANCE RANKINGS\n")
                f.write("-" * 30 + "\n")
                
                sorted_features = sorted(self.feature_importance.items(), 
                                       key=lambda x: x[1], reverse=True)
                
                for i, (feature, importance) in enumerate(sorted_features[:15], 1):
                    feature_display = feature.replace('_', ' ').title()
                    f.write(f"{i:2d}. {feature_display}: {importance:.4f}\n")
                f.write("\n")
            
            # Model configuration
            f.write("MODEL CONFIGURATION\n")
            f.write("-" * 20 + "\n")
            f.write(f"Model weight in scoring: {self.model_weight:.1%}\n")
            f.write(f"Pattern weight in scoring: {self.pattern_weight:.1%}\n")
            f.write(f"High risk threshold: {self.high_risk_percentile}th percentile\n")
            f.write(f"Medium risk threshold: {self.medium_risk_percentile}th percentile\n")
        
        logger.info(f"Exported performance report to {filepath}")
        
        return filepath
    
    def get_provider_rankings(self, top_n: int = None) -> pd.DataFrame:
       
        if self.provider_scores is None or self.provider_scores.empty:
            return pd.DataFrame()
        
        rankings = self.provider_scores.sort_values('combined_risk_score', ascending=False)
        
        if top_n:
            rankings = rankings.head(top_n)
        
        return rankings
    
    def get_risk_summary(self) -> Dict[str, Any]:
        """
        Get summary of risk scoring results.
        
        Returns:
            Dictionary containing risk scoring summary
        """
        return self.scoring_summary.copy()