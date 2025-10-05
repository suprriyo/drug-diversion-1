import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from anomaly_detector import ProviderRiskAssessment

@dataclass
class EvaluationResults:
    """Data class for evaluation results."""
    precision: float
    recall: float
    f1_score: float
    accuracy: float
    roc_auc: float
    average_precision: float
    confusion_matrix: np.ndarray
    classification_report: str
    true_positives: List[int]
    false_positives: List[int]
    false_negatives: List[int]
    true_negatives: List[int]

class DiversionEvaluationSystem:
    """
    Evaluation and validation system for diversion pattern detection.
    Implements Requirements 4.1, 4.2, 4.3, 4.4 from the specification.
    """
    
    def __init__(self):
        """Initialize the evaluation system."""
        self.logger = logging.getLogger(__name__)
        self.ground_truth_df = None
        self.predictions_df = None
        
    def load_ground_truth(self, filepath: str = "provider_features_basic.csv") -> pd.DataFrame:
        """
        Load ground truth data with injection flags.
        Implements Requirement 4.1: Calculate performance metrics against injected diversion patterns.
        
        Args:
            filepath: Path to the provider features file with injection flags
            
        Returns:
            DataFrame with provider_id and ground truth labels
        """
        self.logger.info(f"Loading ground truth data from {filepath}")
        
        try:
            # Load the provider features file
            df = pd.read_csv(filepath)
            
            # Check for required columns
            required_cols = ['provider_id', 'injected_high_waste', 'injected_larger_pull', 
                           'injected_post_discharge', 'injected_delayed_admin']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Create ground truth labels - a provider is suspicious if they have ANY injection flag
            injection_cols = ['injected_high_waste', 'injected_larger_pull', 
                            'injected_post_discharge', 'injected_delayed_admin']
            
            df['has_injection'] = df[injection_cols].sum(axis=1) > 0
            df['ground_truth_label'] = df['has_injection'].astype(int)
            
            # Create summary of injection types
            df['injection_types'] = df[injection_cols].apply(
                lambda row: [col.replace('injected_', '') for col, val in row.items() if val > 0], 
                axis=1
            )
            
            # Keep only relevant columns
            ground_truth_df = df[['provider_id', 'ground_truth_label', 'has_injection'] + 
                               injection_cols + ['injection_types']].copy()
            
            self.ground_truth_df = ground_truth_df
            
            # Log statistics
            total_providers = len(ground_truth_df)
            suspicious_providers = ground_truth_df['ground_truth_label'].sum()
            normal_providers = total_providers - suspicious_providers
            
            self.logger.info(f"Ground truth statistics:")
            self.logger.info(f"  - Total providers: {total_providers}")
            self.logger.info(f"  - Suspicious providers (with injections): {suspicious_providers}")
            self.logger.info(f"  - Normal providers: {normal_providers}")
            self.logger.info(f"  - Injection rate: {suspicious_providers/total_providers:.1%}")
            
            # Log injection type breakdown
            for col in injection_cols:
                count = df[col].sum()
                self.logger.info(f"  - {col}: {count} providers")
            
            return ground_truth_df
            
        except Exception as e:
            self.logger.error(f"Error loading ground truth data: {str(e)}")
            raise
    
    def load_predictions(self, assessments: List[ProviderRiskAssessment]) -> pd.DataFrame:
        """
        Load model predictions from risk assessments.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            
        Returns:
            DataFrame with provider_id, risk_score, model_score, and anomaly_flag
        """
        self.logger.info(f"Loading predictions for {len(assessments)} providers")
        
        # Convert assessments to DataFrame
        predictions_data = []
        for assessment in assessments:
            predictions_data.append({
                'provider_id': assessment.provider_id,
                'risk_score': assessment.risk_score,
                'model_score': assessment.model_score,
                'anomaly_flag': assessment.anomaly_flag,
                'predicted_label': int(assessment.anomaly_flag)
            })
        
        predictions_df = pd.DataFrame(predictions_data)
        self.predictions_df = predictions_df
        
        # Log prediction statistics
        total_predictions = len(predictions_df)
        predicted_anomalies = predictions_df['predicted_label'].sum()
        
        self.logger.info(f"Prediction statistics:")
        self.logger.info(f"  - Total predictions: {total_predictions}")
        self.logger.info(f"  - Predicted anomalies: {predicted_anomalies}")
        self.logger.info(f"  - Predicted anomaly rate: {predicted_anomalies/total_predictions:.1%}")
        
        return predictions_df
    
    def evaluate_performance(self, assessments: List[ProviderRiskAssessment], 
                           ground_truth_file: str = "provider_features_basic.csv") -> EvaluationResults:
        """
        Evaluate model performance against ground truth.
        Implements Requirements 4.1, 4.2, 4.3, 4.4.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            ground_truth_file: Path to ground truth file
            
        Returns:
            EvaluationResults object with comprehensive metrics
        """
        self.logger.info("=== EVALUATING MODEL PERFORMANCE ===")
        
        # Load ground truth and predictions
        ground_truth_df = self.load_ground_truth(ground_truth_file)
        predictions_df = self.load_predictions(assessments)
        
        # Merge ground truth with predictions
        merged_df = pd.merge(ground_truth_df, predictions_df, on='provider_id', how='inner')
        
        if len(merged_df) == 0:
            raise ValueError("No matching providers found between ground truth and predictions")
        
        self.logger.info(f"Evaluating {len(merged_df)} providers with both ground truth and predictions")
        
        # Extract labels and predictions
        y_true = merged_df['ground_truth_label'].values
        y_pred = merged_df['predicted_label'].values
        y_scores = merged_df['risk_score'].values / 100.0  # Normalize to 0-1 for ROC/PR curves
        
        # Calculate basic metrics
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        accuracy = (y_true == y_pred).mean()
        
        # Calculate ROC AUC and Average Precision
        try:
            roc_auc = roc_auc_score(y_true, y_scores)
            avg_precision = average_precision_score(y_true, y_scores)
        except ValueError as e:
            self.logger.warning(f"Could not calculate ROC AUC or Average Precision: {e}")
            roc_auc = 0.0
            avg_precision = 0.0
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Generate classification report
        class_report = classification_report(y_true, y_pred, 
                                           target_names=['Normal', 'Suspicious'],
                                           zero_division=0)
        
        # Identify specific providers in each category
        true_positives = merged_df[(merged_df['ground_truth_label'] == 1) & 
                                  (merged_df['predicted_label'] == 1)]['provider_id'].tolist()
        false_positives = merged_df[(merged_df['ground_truth_label'] == 0) & 
                                   (merged_df['predicted_label'] == 1)]['provider_id'].tolist()
        false_negatives = merged_df[(merged_df['ground_truth_label'] == 1) & 
                                   (merged_df['predicted_label'] == 0)]['provider_id'].tolist()
        true_negatives = merged_df[(merged_df['ground_truth_label'] == 0) & 
                                  (merged_df['predicted_label'] == 0)]['provider_id'].tolist()
        
        # Create results object
        results = EvaluationResults(
            precision=precision,
            recall=recall,
            f1_score=f1,
            accuracy=accuracy,
            roc_auc=roc_auc,
            average_precision=avg_precision,
            confusion_matrix=cm,
            classification_report=class_report,
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
            true_negatives=true_negatives
        )
        
        # Log results
        self._log_evaluation_results(results, merged_df)
        
        return results
    
    def _log_evaluation_results(self, results: EvaluationResults, merged_df: pd.DataFrame) -> None:
        """Log detailed evaluation results."""
        self.logger.info("=== EVALUATION RESULTS ===")
        self.logger.info(f"Precision: {results.precision:.3f}")
        self.logger.info(f"Recall: {results.recall:.3f}")
        self.logger.info(f"F1-Score: {results.f1_score:.3f}")
        self.logger.info(f"Accuracy: {results.accuracy:.3f}")
        self.logger.info(f"ROC AUC: {results.roc_auc:.3f}")
        self.logger.info(f"Average Precision: {results.average_precision:.3f}")
        
        self.logger.info("\nConfusion Matrix:")
        self.logger.info(f"                 Predicted")
        self.logger.info(f"Actual    Normal  Suspicious")
        self.logger.info(f"Normal      {results.confusion_matrix[0,0]:4d}      {results.confusion_matrix[0,1]:4d}")
        self.logger.info(f"Suspicious  {results.confusion_matrix[1,0]:4d}      {results.confusion_matrix[1,1]:4d}")
        
        self.logger.info(f"\nClassification Report:")
        self.logger.info(results.classification_report)
        
        # Log specific provider analysis
        self.logger.info(f"\nProvider Analysis:")
        self.logger.info(f"True Positives ({len(results.true_positives)}): {results.true_positives[:10]}{'...' if len(results.true_positives) > 10 else ''}")
        self.logger.info(f"False Positives ({len(results.false_positives)}): {results.false_positives[:10]}{'...' if len(results.false_positives) > 10 else ''}")
        self.logger.info(f"False Negatives ({len(results.false_negatives)}): {results.false_negatives[:10]}{'...' if len(results.false_negatives) > 10 else ''}")
        
        # Analyze false positives and false negatives
        if len(results.false_positives) > 0:
            self._analyze_false_positives(merged_df, results.false_positives)
        
        if len(results.false_negatives) > 0:
            self._analyze_false_negatives(merged_df, results.false_negatives)
    
    def _analyze_false_positives(self, merged_df: pd.DataFrame, false_positive_ids: List[int]) -> None:
        """Analyze false positive cases."""
        self.logger.info("\n=== FALSE POSITIVE ANALYSIS ===")
        fp_df = merged_df[merged_df['provider_id'].isin(false_positive_ids)]
        
        self.logger.info(f"Analyzing {len(fp_df)} false positive providers:")
        
        # Show top false positives by risk score
        top_fp = fp_df.nlargest(5, 'risk_score')
        for _, row in top_fp.iterrows():
            self.logger.info(f"  Provider {row['provider_id']}: Risk={row['risk_score']:.1f}, "
                           f"Model Score={row['model_score']:.3f}")
        
        # Statistics
        self.logger.info(f"False Positive Risk Score Stats:")
        self.logger.info(f"  - Mean: {fp_df['risk_score'].mean():.1f}")
        self.logger.info(f"  - Median: {fp_df['risk_score'].median():.1f}")
        self.logger.info(f"  - Min: {fp_df['risk_score'].min():.1f}")
        self.logger.info(f"  - Max: {fp_df['risk_score'].max():.1f}")
    
    def _analyze_false_negatives(self, merged_df: pd.DataFrame, false_negative_ids: List[int]) -> None:
        """Analyze false negative cases."""
        self.logger.info("\n=== FALSE NEGATIVE ANALYSIS ===")
        fn_df = merged_df[merged_df['provider_id'].isin(false_negative_ids)]
        
        self.logger.info(f"Analyzing {len(fn_df)} false negative providers:")
        
        # Show false negatives with their injection types
        for _, row in fn_df.iterrows():
            injection_types = [col.replace('injected_', '') for col in 
                             ['injected_high_waste', 'injected_larger_pull', 
                              'injected_post_discharge', 'injected_delayed_admin'] 
                             if row[col] > 0]
            self.logger.info(f"  Provider {row['provider_id']}: Risk={row['risk_score']:.1f}, "
                           f"Injections={injection_types}")
        
        # Statistics
        self.logger.info(f"False Negative Risk Score Stats:")
        self.logger.info(f"  - Mean: {fn_df['risk_score'].mean():.1f}")
        self.logger.info(f"  - Median: {fn_df['risk_score'].median():.1f}")
        self.logger.info(f"  - Min: {fn_df['risk_score'].min():.1f}")
        self.logger.info(f"  - Max: {fn_df['risk_score'].max():.1f}")
    
    def validate_suspicious_providers(self, assessments: List[ProviderRiskAssessment],
                                    ground_truth_file: str = "provider_features_basic.csv",
                                    top_n: int = 20) -> Dict:
        """
        Validate that model correctly identifies known suspicious providers.
        Implements Requirement 4.2: Show which providers were correctly identified as anomalous.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            ground_truth_file: Path to ground truth file
            top_n: Number of top-risk providers to analyze
            
        Returns:
            Dictionary with validation results
        """
        self.logger.info("=== VALIDATING SUSPICIOUS PROVIDER IDENTIFICATION ===")
        
        # Load data
        ground_truth_df = self.load_ground_truth(ground_truth_file)
        predictions_df = self.load_predictions(assessments)
        
        # Merge data
        merged_df = pd.merge(ground_truth_df, predictions_df, on='provider_id', how='inner')
        
        # Get known suspicious providers (ground truth = 1)
        known_suspicious = merged_df[merged_df['ground_truth_label'] == 1].copy()
        known_suspicious = known_suspicious.sort_values('risk_score', ascending=False)
        
        # Get top-N highest risk providers from model
        top_risk_providers = merged_df.nlargest(top_n, 'risk_score')
        
        # Calculate overlap
        known_suspicious_ids = set(known_suspicious['provider_id'])
        top_risk_ids = set(top_risk_providers['provider_id'])
        correctly_identified = known_suspicious_ids.intersection(top_risk_ids)
        
        # Calculate validation metrics
        total_known_suspicious = len(known_suspicious_ids)
        correctly_identified_count = len(correctly_identified)
        identification_rate = correctly_identified_count / total_known_suspicious if total_known_suspicious > 0 else 0
        
        # Analyze ranking of known suspicious providers
        known_suspicious_rankings = []
        for provider_id in known_suspicious_ids:
            provider_row = merged_df[merged_df['provider_id'] == provider_id]
            if not provider_row.empty:
                risk_score = provider_row['risk_score'].iloc[0]
                # Calculate rank (1-based)
                rank = (merged_df['risk_score'] > risk_score).sum() + 1
                known_suspicious_rankings.append({
                    'provider_id': provider_id,
                    'risk_score': risk_score,
                    'rank': rank,
                    'injection_types': provider_row['injection_types'].iloc[0]
                })
        
        # Sort by rank
        known_suspicious_rankings.sort(key=lambda x: x['rank'])
        
        # Create validation results
        validation_results = {
            'total_known_suspicious': total_known_suspicious,
            'correctly_identified_in_top_n': correctly_identified_count,
            'identification_rate': identification_rate,
            'top_n': top_n,
            'correctly_identified_providers': list(correctly_identified),
            'known_suspicious_rankings': known_suspicious_rankings,
            'median_rank_of_suspicious': np.median([r['rank'] for r in known_suspicious_rankings]) if known_suspicious_rankings else 0
        }
        
        # Log validation results
        self.logger.info(f"Validation Results:")
        self.logger.info(f"  - Total known suspicious providers: {total_known_suspicious}")
        self.logger.info(f"  - Correctly identified in top {top_n}: {correctly_identified_count}")
        self.logger.info(f"  - Identification rate: {identification_rate:.1%}")
        self.logger.info(f"  - Median rank of suspicious providers: {validation_results['median_rank_of_suspicious']:.1f}")
        
        self.logger.info(f"\nTop 10 Known Suspicious Providers by Model Ranking:")
        for i, ranking in enumerate(known_suspicious_rankings[:10]):
            self.logger.info(f"  {i+1:2d}. Provider {ranking['provider_id']}: "
                           f"Rank={ranking['rank']:3d}, Risk={ranking['risk_score']:.1f}, "
                           f"Injections={ranking['injection_types']}")
        
        return validation_results
    
    def create_evaluation_visualizations(self, results: EvaluationResults, 
                                       output_dir: str = ".") -> List[str]:
        """
        Create visualizations for evaluation results.
        Implements Requirement 5.1: Create visualizations showing anomaly detection results.
        
        Args:
            results: EvaluationResults object
            output_dir: Directory to save plots
            
        Returns:
            List of created file paths
        """
        self.logger.info("Creating evaluation visualizations...")
        
        created_files = []
        
        try:
            # Set up plotting style
            plt.style.use('default')
            sns.set_palette("husl")
            
            # 1. Confusion Matrix Heatmap
            plt.figure(figsize=(8, 6))
            sns.heatmap(results.confusion_matrix, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['Normal', 'Suspicious'], 
                       yticklabels=['Normal', 'Suspicious'])
            plt.title('Confusion Matrix - Diversion Detection')
            plt.ylabel('Actual')
            plt.xlabel('Predicted')
            plt.tight_layout()
            
            confusion_file = f"{output_dir}/confusion_matrix.png"
            plt.savefig(confusion_file, dpi=300, bbox_inches='tight')
            plt.close()
            created_files.append(confusion_file)
            
            # 2. Performance Metrics Bar Chart
            metrics = {
                'Precision': results.precision,
                'Recall': results.recall,
                'F1-Score': results.f1_score,
                'Accuracy': results.accuracy,
                'ROC AUC': results.roc_auc,
                'Avg Precision': results.average_precision
            }
            
            plt.figure(figsize=(10, 6))
            bars = plt.bar(metrics.keys(), metrics.values(), color='skyblue', edgecolor='navy')
            plt.title('Model Performance Metrics')
            plt.ylabel('Score')
            plt.ylim(0, 1)
            
            # Add value labels on bars
            for bar, value in zip(bars, metrics.values()):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
            
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            metrics_file = f"{output_dir}/performance_metrics.png"
            plt.savefig(metrics_file, dpi=300, bbox_inches='tight')
            plt.close()
            created_files.append(metrics_file)
            
            self.logger.info(f"Created {len(created_files)} visualization files")
            
        except Exception as e:
            self.logger.error(f"Error creating visualizations: {str(e)}")
        
        return created_files
    
    def export_comprehensive_results(self, assessments: List[ProviderRiskAssessment],
                                   features_file: str = "provider_diversion_features.csv",
                                   output_file: str = "comprehensive_provider_results.csv") -> str:
        """
        Export comprehensive results combining risk assessments with engineered features.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            features_file: Path to the engineered features CSV file
            output_file: Output CSV file path
            
        Returns:
            Path to created comprehensive results file
        """
        self.logger.info(f"Exporting comprehensive results to {output_file}")
        
        try:
            # Load engineered features
            features_df = pd.read_csv(features_file)
            self.logger.info(f"Loaded features for {len(features_df)} providers")
            
            # Convert assessments to DataFrame
            predictions_df = self.load_predictions(assessments)
            
            # Merge risk assessments with engineered features
            comprehensive_df = pd.merge(predictions_df, features_df, on='provider_id', how='inner')
            
            # Reorder columns for better readability
            # Start with identification and risk columns
            id_risk_cols = ['provider_id', 'risk_score', 'model_score', 'anomaly_flag', 'predicted_label']
            
            # Get feature columns (all columns except the ID and risk columns)
            feature_cols = [col for col in comprehensive_df.columns if col not in id_risk_cols]
            
            # Final column order
            final_cols = id_risk_cols + feature_cols
            comprehensive_df = comprehensive_df[final_cols]
            
            # Sort by risk score (highest first)
            comprehensive_df = comprehensive_df.sort_values('risk_score', ascending=False)
            
            # Add risk rank
            comprehensive_df['risk_rank'] = comprehensive_df['risk_score'].rank(method='dense', ascending=False)
            
            # Reorder to put rank after risk_score
            cols = comprehensive_df.columns.tolist()
            rank_idx = cols.index('risk_rank')
            risk_score_idx = cols.index('risk_score')
            cols.pop(rank_idx)
            cols.insert(risk_score_idx + 1, 'risk_rank')
            comprehensive_df = comprehensive_df[cols]
            
            # Export to CSV
            comprehensive_df.to_csv(output_file, index=False)
            
            self.logger.info(f"Exported comprehensive results for {len(comprehensive_df)} providers")
            self.logger.info(f"Columns included: {list(comprehensive_df.columns)}")
            
            # Log summary statistics
            high_risk_count = len(comprehensive_df[comprehensive_df['risk_score'] >= 80])
            medium_risk_count = len(comprehensive_df[(comprehensive_df['risk_score'] >= 50) & 
                                                   (comprehensive_df['risk_score'] < 80)])
            low_risk_count = len(comprehensive_df[comprehensive_df['risk_score'] < 50])
            
            self.logger.info(f"Risk distribution in comprehensive results:")
            self.logger.info(f"  - High risk (>=80): {high_risk_count}")
            self.logger.info(f"  - Medium risk (50-79): {medium_risk_count}")
            self.logger.info(f"  - Low risk (<50): {low_risk_count}")
            
            return output_file
            
        except Exception as e:
            self.logger.error(f"Error exporting comprehensive results: {str(e)}")
            raise

    def export_evaluation_report(self, results: EvaluationResults, 
                               validation_results: Dict,
                               output_file: str = "evaluation_report.txt") -> str:
        """
        Export comprehensive evaluation report.
        Implements Requirement 4.4: Provide confusion matrix and classification report.
        
        Args:
            results: EvaluationResults object
            validation_results: Results from validate_suspicious_providers
            output_file: Output file path
            
        Returns:
            Path to created report file
        """
        self.logger.info(f"Exporting evaluation report to {output_file}")
        
        try:
            with open(output_file, 'w') as f:
                f.write("DIVERSION PATTERN DETECTION - EVALUATION REPORT\n")
                f.write("=" * 60 + "\n\n")
                
                # Performance Metrics
                f.write("PERFORMANCE METRICS\n")
                f.write("-" * 20 + "\n")
                f.write(f"Precision:         {results.precision:.3f}\n")
                f.write(f"Recall:            {results.recall:.3f}\n")
                f.write(f"F1-Score:          {results.f1_score:.3f}\n")
                f.write(f"Accuracy:          {results.accuracy:.3f}\n")
                f.write(f"ROC AUC:           {results.roc_auc:.3f}\n")
                f.write(f"Average Precision: {results.average_precision:.3f}\n\n")
                
                # Confusion Matrix
                f.write("CONFUSION MATRIX\n")
                f.write("-" * 16 + "\n")
                f.write("                 Predicted\n")
                f.write("Actual    Normal  Suspicious\n")
                f.write(f"Normal      {results.confusion_matrix[0,0]:4d}      {results.confusion_matrix[0,1]:4d}\n")
                f.write(f"Suspicious  {results.confusion_matrix[1,0]:4d}      {results.confusion_matrix[1,1]:4d}\n\n")
                
                # Classification Report
                f.write("CLASSIFICATION REPORT\n")
                f.write("-" * 21 + "\n")
                f.write(results.classification_report + "\n")
                
                # Provider Analysis
                f.write("PROVIDER ANALYSIS\n")
                f.write("-" * 17 + "\n")
                f.write(f"True Positives ({len(results.true_positives)}): {results.true_positives}\n")
                f.write(f"False Positives ({len(results.false_positives)}): {results.false_positives}\n")
                f.write(f"False Negatives ({len(results.false_negatives)}): {results.false_negatives}\n\n")
                
                # Validation Results
                f.write("SUSPICIOUS PROVIDER VALIDATION\n")
                f.write("-" * 30 + "\n")
                f.write(f"Total known suspicious providers: {validation_results['total_known_suspicious']}\n")
                f.write(f"Correctly identified in top {validation_results['top_n']}: {validation_results['correctly_identified_in_top_n']}\n")
                f.write(f"Identification rate: {validation_results['identification_rate']:.1%}\n")
                f.write(f"Median rank of suspicious providers: {validation_results['median_rank_of_suspicious']:.1f}\n\n")
                
                # Top Suspicious Provider Rankings
                f.write("TOP SUSPICIOUS PROVIDER RANKINGS\n")
                f.write("-" * 33 + "\n")
                for i, ranking in enumerate(validation_results['known_suspicious_rankings'][:15]):
                    f.write(f"{i+1:2d}. Provider {ranking['provider_id']}: "
                           f"Rank={ranking['rank']:3d}, Risk={ranking['risk_score']:.1f}, "
                           f"Injections={ranking['injection_types']}\n")
            
            self.logger.info(f"Evaluation report exported to {output_file}")
            return output_file
            
        except Exception as e:
            self.logger.error(f"Error exporting evaluation report: {str(e)}")
            raise


if __name__ == "__main__":
    # Test the evaluation system
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Initialize evaluation system
    evaluator = DiversionEvaluationSystem()
    
    # Load ground truth to test
    try:
        ground_truth = evaluator.load_ground_truth("provider_features_basic.csv")
        print(f"Successfully loaded ground truth for {len(ground_truth)} providers")
        print(f"Suspicious providers: {ground_truth['ground_truth_label'].sum()}")
        
        # Show some examples
        suspicious_examples = ground_truth[ground_truth['ground_truth_label'] == 1].head()
        print("\nExample suspicious providers:")
        for _, row in suspicious_examples.iterrows():
            injection_types = [col.replace('injected_', '') for col in 
                             ['injected_high_waste', 'injected_larger_pull', 
                              'injected_post_discharge', 'injected_delayed_admin'] 
                             if row[col] > 0]
            print(f"  Provider {row['provider_id']}: {injection_types}")
            
    except Exception as e:
        print(f"Error testing evaluation system: {e}")