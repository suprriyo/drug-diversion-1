#!/usr/bin/env python3
"""
Run unsupervised evaluation of diversion pattern detection.
This script evaluates the anomaly detection system using only unsupervised metrics
that don't require ground truth labels.

Usage: python run_unsupervised_evaluation.py
"""

import logging
import sys
import pandas as pd
from pathlib import Path
from typing import List

# Import our modules
from anomaly_detector import DiversionDetector, ProviderRiskAssessment
from unsupervised_evaluation import UnsupervisedEvaluationSystem, UnsupervisedEvaluationResults

def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('unsupervised_evaluation.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def load_risk_assessments(filepath: str = "provider_diversion_risk_scores.csv") -> List[ProviderRiskAssessment]:
    """Load existing risk assessment results from CSV file."""
    logger = logging.getLogger(__name__)
    logger.info(f"Loading risk assessments from {filepath}")
    
    df = pd.read_csv(filepath)
    
    assessments = []
    for _, row in df.iterrows():
        # Determine anomaly flag
        if 'anomaly_flag' in df.columns:
            anomaly_flag = bool(row['anomaly_flag'])
        else:
            # Use risk score threshold
            anomaly_flag = row['risk_score'] > 50.0
        
        assessment = ProviderRiskAssessment(
            provider_id=int(row['provider_id']),
            risk_score=float(row['risk_score']),
            model_score=float(row['model_score']),
            anomaly_flag=anomaly_flag
        )
        assessments.append(assessment)
    
    logger.info(f"Loaded {len(assessments)} risk assessments")
    return assessments

def load_trained_detector() -> DiversionDetector:
    """Load the trained detector if available."""
    logger = logging.getLogger(__name__)
    
    try:
        detector = DiversionDetector()
        detector.load_model('diversion_isolation_forest_model.pkl')
        logger.info("Loaded trained detector model")
        return detector
    except Exception as e:
        logger.warning(f"Could not load trained detector: {e}")
        return None

def run_unsupervised_evaluation():
    """Run comprehensive unsupervised evaluation."""
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("STARTING UNSUPERVISED ANOMALY DETECTION EVALUATION")
    logger.info("=" * 60)
    
    # Check required files
    required_files = ["provider_diversion_risk_scores.csv", "provider_diversion_features.csv"]
    missing_files = [f for f in required_files if not Path(f).exists()]
    
    if missing_files:
        logger.error(f"Missing required files: {missing_files}")
        logger.error("Please ensure you have:")
        logger.error("  - provider_diversion_risk_scores.csv (from anomaly detection)")
        logger.error("  - provider_diversion_features.csv (from feature engineering)")
        return False
    
    try:
        # Step 1: Load risk assessments
        logger.info("STEP 1: Loading risk assessments...")
        assessments = load_risk_assessments("provider_diversion_risk_scores.csv")
        
        # Step 2: Load trained detector (optional)
        logger.info("STEP 2: Loading trained detector...")
        detector = load_trained_detector()
        
        # Step 3: Initialize unsupervised evaluation system
        logger.info("STEP 3: Initializing unsupervised evaluation system...")
        evaluator = UnsupervisedEvaluationSystem()
        
        # Step 4: Run comprehensive unsupervised evaluation
        logger.info("STEP 4: Running unsupervised evaluation...")
        results = evaluator.evaluate_anomaly_detection(
            assessments=assessments,
            features_file="provider_diversion_features.csv",
            detector=detector
        )
        
        # Step 5: Create visualizations
        logger.info("STEP 5: Creating unsupervised visualizations...")
        visualization_files = evaluator.create_unsupervised_visualizations(
            results=results,
            assessments=assessments,
            features_file="provider_diversion_features.csv",
            output_dir="."
        )
        
        # Step 6: Export comprehensive report
        logger.info("STEP 6: Exporting unsupervised evaluation report...")
        report_file = evaluator.export_unsupervised_report(
            results=results,
            output_file="unsupervised_evaluation_report.txt"
        )
        
        # Step 7: Generate summary and recommendations
        logger.info("STEP 7: Generating summary and recommendations...")
        generate_unsupervised_summary(results, logger)
        
        logger.info("=" * 60)
        logger.info("UNSUPERVISED EVALUATION COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        logger.info("Generated files:")
        logger.info(f"  - Evaluation report: {report_file}")
        logger.info(f"  - Visualizations: {', '.join(visualization_files)}")
        logger.info(f"  - Log file: unsupervised_evaluation.log")
        
        return results
        
    except Exception as e:
        logger.error(f"Error during unsupervised evaluation: {str(e)}")
        raise

def generate_unsupervised_summary(results: UnsupervisedEvaluationResults, logger: logging.Logger):
    """Generate summary and recommendations based on unsupervised evaluation."""
    
    logger.info("=" * 40)
    logger.info("UNSUPERVISED EVALUATION SUMMARY")
    logger.info("=" * 40)
    
    # Performance assessment based on unsupervised metrics
    silhouette = results.silhouette_score
    separation = results.anomaly_separation_score
    stability = results.stability_score
    score_quality = results.score_distribution_stats.get('score_quality', 0.0)
    
    logger.info("PERFORMANCE ASSESSMENT:")
    
    # Silhouette Score Assessment
    if silhouette >= 0.7:
        logger.info("✓ EXCELLENT: Silhouette score indicates very good cluster separation")
    elif silhouette >= 0.5:
        logger.info("✓ GOOD: Silhouette score indicates good cluster separation")
    elif silhouette >= 0.25:
        logger.info("⚠ MODERATE: Silhouette score indicates acceptable separation")
    else:
        logger.info("✗ POOR: Silhouette score indicates poor cluster separation")
    
    # Separation Score Assessment
    if separation >= 2.0:
        logger.info("✓ EXCELLENT: Anomalies are well-separated from normal points")
    elif separation >= 1.5:
        logger.info("✓ GOOD: Anomalies show good separation from normal points")
    elif separation >= 1.0:
        logger.info("⚠ MODERATE: Anomalies show moderate separation")
    else:
        logger.info("✗ POOR: Anomalies are not well-separated from normal points")
    
    # Stability Assessment
    if stability >= 0.8:
        logger.info("✓ EXCELLENT: Model shows high stability across runs")
    elif stability >= 0.6:
        logger.info("✓ GOOD: Model shows good stability")
    elif stability >= 0.4:
        logger.info("⚠ MODERATE: Model shows moderate stability")
    else:
        logger.info("✗ POOR: Model shows poor stability")
    
    # Score Quality Assessment
    if score_quality >= 2.0:
        logger.info("✓ EXCELLENT: Risk scores show excellent separation quality")
    elif score_quality >= 1.0:
        logger.info("✓ GOOD: Risk scores show good separation quality")
    elif score_quality >= 0.5:
        logger.info("⚠ MODERATE: Risk scores show moderate separation quality")
    else:
        logger.info("✗ POOR: Risk scores show poor separation quality")
    
    # Overall Assessment
    logger.info("\nOVERALL ASSESSMENT:")
    
    # Calculate overall score
    metrics = [silhouette, min(separation/2.0, 1.0), stability, min(score_quality/2.0, 1.0)]
    valid_metrics = [m for m in metrics if m > 0]
    
    if valid_metrics:
        overall_score = sum(valid_metrics) / len(valid_metrics)
        
        if overall_score >= 0.7:
            logger.info("🎯 EXCELLENT: The anomaly detection system shows excellent performance")
        elif overall_score >= 0.5:
            logger.info("✅ GOOD: The anomaly detection system shows good performance")
        elif overall_score >= 0.3:
            logger.info("⚠️ MODERATE: The anomaly detection system shows acceptable performance")
        else:
            logger.info("❌ POOR: The anomaly detection system needs improvement")
        
        logger.info(f"Overall Performance Score: {overall_score:.3f}")
    
    # Recommendations
    logger.info("\nRECOMMENDations:")
    
    if silhouette < 0.5:
        logger.info("• Consider adjusting contamination parameter to improve cluster separation")
        logger.info("• Review feature engineering to enhance discriminative power")
    
    if separation < 1.5:
        logger.info("• Investigate feature scaling and normalization methods")
        logger.info("• Consider ensemble methods to improve anomaly separation")
    
    if stability < 0.6:
        logger.info("• Increase number of estimators for more stable results")
        logger.info("• Consider using multiple random seeds and averaging results")
    
    if score_quality < 1.0:
        logger.info("• Review risk score calculation methodology")
        logger.info("• Consider alternative anomaly scoring approaches")
    
    # Feature Analysis
    if results.feature_importance:
        logger.info("\nTOP CONTRIBUTING FEATURES:")
        top_features = list(results.feature_importance.items())[:5]
        for i, (feature, importance) in enumerate(top_features):
            logger.info(f"  {i+1}. {feature}: {importance:.3f}")
    
    logger.info("\nNEXT STEPS:")
    logger.info("1. Review unsupervised evaluation report for detailed analysis")
    logger.info("2. Examine visualization plots for pattern insights")
    logger.info("3. Consider model parameter tuning based on metrics")
    logger.info("4. Validate high-risk providers through domain expert review")
    logger.info("5. Monitor model performance in production environment")

if __name__ == "__main__":
    """Main execution when run as script."""
    
    # Check if required files exist
    required_files = ["provider_diversion_risk_scores.csv", "provider_diversion_features.csv"]
    missing_files = [f for f in required_files if not Path(f).exists()]
    
    if missing_files:
        print(f"Error: Missing required files: {missing_files}")
        print("Please ensure you have:")
        print("  - provider_diversion_risk_scores.csv (from anomaly detection)")
        print("  - provider_diversion_features.csv (from feature engineering)")
        sys.exit(1)
    
    try:
        # Run unsupervised evaluation
        results = run_unsupervised_evaluation()
        
        print("\n" + "="*60)
        print("UNSUPERVISED EVALUATION COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Performance Summary:")
        print(f"  - Silhouette Score: {results.silhouette_score:.3f}")
        print(f"  - Anomaly Separation: {results.anomaly_separation_score:.3f}")
        print(f"  - Stability Score: {results.stability_score:.3f}")
        print(f"  - Score Quality: {results.score_distribution_stats.get('score_quality', 0.0):.3f}")
        print("\nCheck the generated files for detailed analysis!")
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        sys.exit(1)