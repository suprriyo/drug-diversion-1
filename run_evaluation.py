#!/usr/bin/env python3
"""
Comprehensive evaluation script for diversion pattern detection.
Implements task 5: Create evaluation and validation system.

This script:
1. Loads existing risk assessment results
2. Evaluates performance against ground truth injection patterns
3. Validates suspicious provider identification
4. Creates visualizations and reports
5. Exports comprehensive evaluation results

Requirements implemented: 4.1, 4.2, 4.3, 4.4
"""

import logging
import sys
import pandas as pd
from pathlib import Path
from typing import List

# Import our modules
from anomaly_detector import DiversionDetector, ProviderRiskAssessment
from evaluation_system import DiversionEvaluationSystem, EvaluationResults

def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('evaluation.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def load_existing_risk_assessments(filepath: str = "provider_diversion_risk_scores.csv") -> List[ProviderRiskAssessment]:
    """
    Load existing risk assessment results from CSV file.
    
    Args:
        filepath: Path to the risk scores CSV file
        
    Returns:
        List of ProviderRiskAssessment objects
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Loading existing risk assessments from {filepath}")
    
    try:
        df = pd.read_csv(filepath)
        
        # Validate required columns
        required_cols = ['provider_id', 'risk_score', 'model_score']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Create ProviderRiskAssessment objects
        assessments = []
        for _, row in df.iterrows():
            # Determine anomaly flag based on risk score threshold or existing column
            if 'anomaly_flag' in df.columns:
                anomaly_flag = bool(row['anomaly_flag'])
            else:
                # Use risk score threshold (e.g., top 10% or risk > 50)
                anomaly_flag = row['risk_score'] > 50.0
            
            assessment = ProviderRiskAssessment(
                provider_id=int(row['provider_id']),
                risk_score=float(row['risk_score']),
                model_score=float(row['model_score']),
                anomaly_flag=anomaly_flag
            )
            assessments.append(assessment)
        
        logger.info(f"Successfully loaded {len(assessments)} risk assessments")
        
        # Log basic statistics
        risk_scores = [a.risk_score for a in assessments]
        anomaly_count = sum(1 for a in assessments if a.anomaly_flag)
        
        logger.info(f"Risk score statistics:")
        logger.info(f"  - Mean: {sum(risk_scores)/len(risk_scores):.1f}")
        logger.info(f"  - Min: {min(risk_scores):.1f}")
        logger.info(f"  - Max: {max(risk_scores):.1f}")
        logger.info(f"  - Anomalies detected: {anomaly_count} ({anomaly_count/len(assessments):.1%})")
        
        return assessments
        
    except Exception as e:
        logger.error(f"Error loading risk assessments: {str(e)}")
        raise

def run_comprehensive_evaluation():
    """
    Run comprehensive evaluation of the diversion detection system.
    """
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("STARTING COMPREHENSIVE DIVERSION DETECTION EVALUATION")
    logger.info("=" * 60)
    
    try:
        # Step 1: Load existing risk assessments
        logger.info("STEP 1: Loading existing risk assessments...")
        assessments = load_existing_risk_assessments("provider_diversion_risk_scores.csv")
        
        # Step 2: Initialize evaluation system
        logger.info("STEP 2: Initializing evaluation system...")
        evaluator = DiversionEvaluationSystem()
        
        # Step 3: Evaluate performance against ground truth
        logger.info("STEP 3: Evaluating performance against ground truth...")
        evaluation_results = evaluator.evaluate_performance(
            assessments=assessments,
            ground_truth_file="provider_features_basic.csv"
        )
        
        # Step 4: Validate suspicious provider identification
        logger.info("STEP 4: Validating suspicious provider identification...")
        validation_results = evaluator.validate_suspicious_providers(
            assessments=assessments,
            ground_truth_file="provider_features_basic.csv",
            top_n=50  # Check top 50 highest risk providers
        )
        
        # Step 5: Create visualizations
        logger.info("STEP 5: Creating evaluation visualizations...")
        visualization_files = evaluator.create_evaluation_visualizations(
            results=evaluation_results,
            output_dir="."
        )
        
        # Step 6: Export comprehensive report
        logger.info("STEP 6: Exporting evaluation report...")
        report_file = evaluator.export_evaluation_report(
            results=evaluation_results,
            validation_results=validation_results,
            output_file="diversion_detection_evaluation_report.txt"
        )
        
        # Step 7: Summary and recommendations
        logger.info("STEP 7: Generating summary and recommendations...")
        generate_summary_and_recommendations(evaluation_results, validation_results, logger)
        
        # Step 8: Export comprehensive results with features
        logger.info("STEP 8: Exporting comprehensive results with features...")
        comprehensive_file = evaluator.export_comprehensive_results(
            assessments=assessments,
            features_file="provider_diversion_features.csv",
            output_file="comprehensive_provider_results.csv"
        )
        
        # Step 9: Export detailed evaluation results
        logger.info("STEP 9: Exporting detailed evaluation results...")
        export_detailed_results(evaluator, assessments, "detailed_evaluation_results.csv")
        
        logger.info("=" * 60)
        logger.info("EVALUATION COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        logger.info("Generated files:")
        logger.info(f"  - Evaluation report: {report_file}")
        logger.info(f"  - Comprehensive results: {comprehensive_file}")
        logger.info(f"  - Detailed results: detailed_evaluation_results.csv")
        logger.info(f"  - Visualizations: {', '.join(visualization_files)}")
        logger.info(f"  - Log file: evaluation.log")
        
        return evaluation_results, validation_results
        
    except Exception as e:
        logger.error(f"Error during evaluation: {str(e)}")
        raise

def generate_summary_and_recommendations(evaluation_results: EvaluationResults, 
                                       validation_results: dict, 
                                       logger: logging.Logger):
    """Generate summary and recommendations based on evaluation results."""
    
    logger.info("=" * 40)
    logger.info("EVALUATION SUMMARY AND RECOMMENDATIONS")
    logger.info("=" * 40)
    
    # Performance assessment
    f1_score = evaluation_results.f1_score
    precision = evaluation_results.precision
    recall = evaluation_results.recall
    identification_rate = validation_results['identification_rate']
    
    logger.info("PERFORMANCE ASSESSMENT:")
    
    if f1_score >= 0.7:
        logger.info("✓ GOOD: F1-score indicates strong overall performance")
    elif f1_score >= 0.5:
        logger.info("⚠ MODERATE: F1-score indicates acceptable performance with room for improvement")
    else:
        logger.info("✗ POOR: F1-score indicates significant performance issues")
    
    if precision >= 0.7:
        logger.info("✓ GOOD: High precision - low false positive rate")
    elif precision >= 0.5:
        logger.info("⚠ MODERATE: Moderate precision - some false positives")
    else:
        logger.info("✗ POOR: Low precision - high false positive rate")
    
    if recall >= 0.7:
        logger.info("✓ GOOD: High recall - catching most suspicious providers")
    elif recall >= 0.5:
        logger.info("⚠ MODERATE: Moderate recall - missing some suspicious providers")
    else:
        logger.info("✗ POOR: Low recall - missing many suspicious providers")
    
    if identification_rate >= 0.7:
        logger.info("✓ GOOD: Successfully identifying most known suspicious providers in top rankings")
    elif identification_rate >= 0.5:
        logger.info("⚠ MODERATE: Identifying some known suspicious providers in top rankings")
    else:
        logger.info("✗ POOR: Failing to identify known suspicious providers in top rankings")
    
    # Recommendations
    logger.info("\nRECOMMENDATIONS:")
    
    if precision < 0.6:
        logger.info("• Consider increasing contamination parameter to reduce false positives")
        logger.info("• Review feature engineering to improve signal-to-noise ratio")
    
    if recall < 0.6:
        logger.info("• Consider decreasing contamination parameter to catch more anomalies")
        logger.info("• Investigate if additional features could help identify missed cases")
    
    if identification_rate < 0.6:
        logger.info("• Review feature weights and importance")
        logger.info("• Consider ensemble methods or different anomaly detection algorithms")
    
    # False positive analysis
    if len(evaluation_results.false_positives) > 0:
        logger.info(f"• Investigate {len(evaluation_results.false_positives)} false positive cases for pattern analysis")
    
    # False negative analysis
    if len(evaluation_results.false_negatives) > 0:
        logger.info(f"• Analyze {len(evaluation_results.false_negatives)} false negative cases to improve detection")
    
    logger.info("\nNEXT STEPS:")
    logger.info("1. Review detailed evaluation report for specific provider analysis")
    logger.info("2. Examine visualization plots for pattern insights")
    logger.info("3. Consider model tuning based on performance metrics")
    logger.info("4. Validate results with domain experts")
    logger.info("5. Plan deployment strategy based on performance assessment")

def export_detailed_results(evaluator: DiversionEvaluationSystem, 
                          assessments: List[ProviderRiskAssessment],
                          output_file: str):
    """Export detailed evaluation results with provider-level analysis."""
    logger = logging.getLogger(__name__)
    
    try:
        # Get the merged data from evaluator
        ground_truth_df = evaluator.load_ground_truth("provider_features_basic.csv")
        predictions_df = evaluator.load_predictions(assessments)
        
        # Merge all data
        detailed_df = pd.merge(ground_truth_df, predictions_df, on='provider_id', how='inner')
        
        # Add evaluation categories
        detailed_df['evaluation_category'] = 'Unknown'
        detailed_df.loc[(detailed_df['ground_truth_label'] == 1) & 
                       (detailed_df['predicted_label'] == 1), 'evaluation_category'] = 'True Positive'
        detailed_df.loc[(detailed_df['ground_truth_label'] == 0) & 
                       (detailed_df['predicted_label'] == 1), 'evaluation_category'] = 'False Positive'
        detailed_df.loc[(detailed_df['ground_truth_label'] == 1) & 
                       (detailed_df['predicted_label'] == 0), 'evaluation_category'] = 'False Negative'
        detailed_df.loc[(detailed_df['ground_truth_label'] == 0) & 
                       (detailed_df['predicted_label'] == 0), 'evaluation_category'] = 'True Negative'
        
        # Calculate rank
        detailed_df['risk_rank'] = detailed_df['risk_score'].rank(method='dense', ascending=False)
        
        # Sort by risk score
        detailed_df = detailed_df.sort_values('risk_score', ascending=False)
        
        # Select columns for export
        export_columns = [
            'provider_id', 'risk_score', 'model_score', 'risk_rank',
            'ground_truth_label', 'predicted_label', 'evaluation_category',
            'injected_high_waste', 'injected_larger_pull', 
            'injected_post_discharge', 'injected_delayed_admin'
        ]
        
        export_df = detailed_df[export_columns].copy()
        
        # Export to CSV
        export_df.to_csv(output_file, index=False)
        
        logger.info(f"Exported detailed results for {len(export_df)} providers to {output_file}")
        
        # Log category counts
        category_counts = export_df['evaluation_category'].value_counts()
        logger.info("Evaluation category breakdown:")
        for category, count in category_counts.items():
            logger.info(f"  - {category}: {count}")
        
    except Exception as e:
        logger.error(f"Error exporting detailed results: {str(e)}")
        raise

if __name__ == "__main__":
    """Main execution when run as script."""
    
    # Check if required files exist
    required_files = ["provider_diversion_risk_scores.csv", "provider_features_basic.csv"]
    missing_files = [f for f in required_files if not Path(f).exists()]
    
    if missing_files:
        print(f"Error: Missing required files: {missing_files}")
        print("Please ensure you have:")
        print("  - provider_diversion_risk_scores.csv (from anomaly detection)")
        print("  - provider_features_basic.csv (ground truth with injection flags)")
        sys.exit(1)
    
    try:
        # Run comprehensive evaluation
        evaluation_results, validation_results = run_comprehensive_evaluation()
        
        print("\n" + "="*60)
        print("EVALUATION COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Overall Performance Summary:")
        print(f"  - Precision: {evaluation_results.precision:.3f}")
        print(f"  - Recall: {evaluation_results.recall:.3f}")
        print(f"  - F1-Score: {evaluation_results.f1_score:.3f}")
        print(f"  - Suspicious Provider Identification Rate: {validation_results['identification_rate']:.1%}")
        print("\nCheck the generated files for detailed analysis!")
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        sys.exit(1)