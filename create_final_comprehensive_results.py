#!/usr/bin/env python3
"""
Create final comprehensive results file with unsupervised evaluation metrics.

This script creates the ultimate comprehensive CSV file containing:
- Provider ID, Risk Score, Model Score, Anomaly Flag
- All 12 engineered diversion pattern features  
- Unsupervised evaluation summary metrics

Usage: python create_final_comprehensive_results.py
"""

import pandas as pd
import logging
import sys
from pathlib import Path
from typing import List
from anomaly_detector import ProviderRiskAssessment
from unsupervised_evaluation import UnsupervisedEvaluationSystem

def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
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

def create_final_comprehensive_results():
    """Create final comprehensive results with unsupervised evaluation."""
    logger = setup_logging()
    
    logger.info("=" * 60)
    logger.info("CREATING FINAL COMPREHENSIVE RESULTS")
    logger.info("=" * 60)
    
    # Check required files
    required_files = [
        "provider_diversion_risk_scores.csv", 
        "provider_diversion_features.csv"
    ]
    missing_files = [f for f in required_files if not Path(f).exists()]
    
    if missing_files:
        logger.error(f"Missing required files: {missing_files}")
        return False
    
    try:
        # Step 1: Load risk assessments
        logger.info("Loading risk assessments...")
        assessments = load_risk_assessments("provider_diversion_risk_scores.csv")
        
        # Step 2: Load features
        logger.info("Loading engineered features...")
        features_df = pd.read_csv("provider_diversion_features.csv")
        
        # Step 3: Run unsupervised evaluation
        logger.info("Running unsupervised evaluation...")
        evaluator = UnsupervisedEvaluationSystem()
        
        try:
            from anomaly_detector import DiversionDetector
            detector = DiversionDetector()
            detector.load_model('diversion_isolation_forest_model.pkl')
            logger.info("Loaded trained detector for evaluation")
        except:
            detector = None
            logger.warning("Could not load trained detector, proceeding without it")
        
        eval_results = evaluator.evaluate_anomaly_detection(
            assessments=assessments,
            features_file="provider_diversion_features.csv",
            detector=detector
        )
        
        # Step 4: Create comprehensive DataFrame
        logger.info("Creating comprehensive results...")
        
        # Convert assessments to DataFrame
        assessments_df = pd.DataFrame([{
            'provider_id': a.provider_id,
            'risk_score': a.risk_score,
            'model_score': a.model_score,
            'anomaly_flag': a.anomaly_flag
        } for a in assessments])
        
        # Merge with features
        comprehensive_df = pd.merge(assessments_df, features_df, on='provider_id', how='inner')
        
        # Add risk rank
        comprehensive_df['risk_rank'] = comprehensive_df['risk_score'].rank(method='dense', ascending=False)
        
        # Add unsupervised evaluation summary for each provider
        # These are global metrics, so same for all providers
        comprehensive_df['silhouette_score'] = eval_results.silhouette_score
        comprehensive_df['anomaly_separation_score'] = eval_results.anomaly_separation_score
        comprehensive_df['stability_score'] = eval_results.stability_score
        comprehensive_df['outlier_factor_agreement'] = eval_results.outlier_factor
        comprehensive_df['score_quality'] = eval_results.score_distribution_stats.get('score_quality', 0.0)
        comprehensive_df['clustering_score'] = eval_results.cluster_quality.get('best_clustering', 0.0)
        
        # Calculate overall unsupervised performance score
        metrics = [
            eval_results.silhouette_score,
            min(eval_results.anomaly_separation_score / 2.0, 1.0),
            eval_results.stability_score,
            min(eval_results.score_distribution_stats.get('score_quality', 0.0) / 2.0, 1.0)
        ]
        valid_metrics = [m for m in metrics if m > 0]
        overall_unsupervised_score = sum(valid_metrics) / len(valid_metrics) if valid_metrics else 0.0
        comprehensive_df['overall_unsupervised_score'] = overall_unsupervised_score
        
        # Reorder columns for better readability
        id_cols = ['provider_id', 'risk_score', 'risk_rank', 'model_score', 'anomaly_flag']
        feature_cols = [col for col in features_df.columns if col != 'provider_id']
        eval_cols = [
            'silhouette_score', 'anomaly_separation_score', 'stability_score',
            'outlier_factor_agreement', 'score_quality', 'clustering_score',
            'overall_unsupervised_score'
        ]
        
        final_cols = id_cols + feature_cols + eval_cols
        comprehensive_df = comprehensive_df[final_cols]
        
        # Sort by risk score (highest first)
        comprehensive_df = comprehensive_df.sort_values('risk_score', ascending=False)
        
        # Export to CSV
        output_file = "final_comprehensive_provider_results.csv"
        comprehensive_df.to_csv(output_file, index=False)
        
        logger.info(f"Created final comprehensive results: {output_file}")
        logger.info(f"Total providers: {len(comprehensive_df)}")
        logger.info(f"Total columns: {len(comprehensive_df.columns)}")
        
        # Log column breakdown
        logger.info("Column breakdown:")
        logger.info(f"  - Identification & Risk: {len(id_cols)} columns")
        logger.info(f"  - Engineered Features: {len(feature_cols)} columns")
        logger.info(f"  - Unsupervised Evaluation: {len(eval_cols)} columns")
        
        # Log unsupervised performance summary
        logger.info("\nUnsupervised Performance Summary:")
        logger.info(f"  - Silhouette Score: {eval_results.silhouette_score:.3f}")
        logger.info(f"  - Anomaly Separation: {eval_results.anomaly_separation_score:.3f}")
        logger.info(f"  - Stability Score: {eval_results.stability_score:.3f}")
        logger.info(f"  - Overall Score: {overall_unsupervised_score:.3f}")
        
        # Performance assessment
        if overall_unsupervised_score >= 0.7:
            assessment = "EXCELLENT"
        elif overall_unsupervised_score >= 0.5:
            assessment = "GOOD"
        elif overall_unsupervised_score >= 0.3:
            assessment = "MODERATE"
        else:
            assessment = "NEEDS IMPROVEMENT"
        
        logger.info(f"  - Assessment: {assessment}")
        
        return output_file
        
    except Exception as e:
        logger.error(f"Error creating final comprehensive results: {e}")
        return False

if __name__ == "__main__":
    success = create_final_comprehensive_results()
    
    if success:
        print("\n" + "="*60)
        print("SUCCESS! Final comprehensive results created.")
        print("="*60)
        print(f"File: {success}")
        print("\nThis file contains:")
        print("  ✓ Provider ID, Risk Score, Risk Rank")
        print("  ✓ Model Score, Anomaly Flag")
        print("  ✓ All 12 engineered diversion pattern features")
        print("  ✓ Unsupervised evaluation metrics:")
        print("    - Silhouette Score")
        print("    - Anomaly Separation Score") 
        print("    - Stability Score")
        print("    - Outlier Factor Agreement")
        print("    - Score Quality")
        print("    - Clustering Score")
        print("    - Overall Unsupervised Performance Score")
        print("\nThis is your complete analysis file!")
    else:
        print("Error creating final comprehensive results.")
        sys.exit(1)