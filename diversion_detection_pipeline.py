#!/usr/bin/env python3
"""
End-to-end diversion pattern detection pipeline.
Integrates all components into a complete executable system.

This pipeline implements the complete workflow:
1. Data loading and validation
2. Feature engineering (12 diversion patterns)
3. Data preprocessing and scaling
4. Isolation Forest anomaly detection
5. Evaluation and validation
6. Visualization and reporting
7. Final output generation

Implements all requirements from the specification.
"""

import pandas as pd
import numpy as np
import logging
import sys
import os
from typing import Dict, List, Optional
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import all pipeline components
from data_loader import HealthcareDataLoader, ProviderAggregator
from feature_engineering import DiversionFeatureEngineer
from data_preprocessor import DataPreprocessor
from anomaly_detector import DiversionDetector, ProviderRiskAssessment
from evaluation_system import DiversionEvaluationSystem
from visualization_system import VisualizationSystem
from unsupervised_evaluation import UnsupervisedEvaluationSystem

class DiversionDetectionPipeline:
    """
    Complete end-to-end pipeline for diversion pattern detection.
    Integrates all components and provides a single interface for execution.
    """
    
    def __init__(self, output_dir: str = ".", log_level: str = "INFO"):
        """
        Initialize the complete pipeline.
        
        Args:
            output_dir: Directory for output files
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.output_dir = output_dir
        self.setup_logging(log_level)
        self.logger = logging.getLogger(__name__)
        
        # Initialize all components
        self.data_loader = HealthcareDataLoader()
        self.aggregator = ProviderAggregator()
        self.feature_engineer = DiversionFeatureEngineer()
        self.preprocessor = DataPreprocessor()
        self.detector = DiversionDetector(contamination=0.1, random_state=42)
        self.evaluator = DiversionEvaluationSystem()
        self.visualizer = VisualizationSystem(output_dir)
        self.unsupervised_evaluator = UnsupervisedEvaluationSystem()
        
        # Pipeline state
        self.datasets = {}
        self.provider_features = None
        self.preprocessed_data = None
        self.assessments = []
        self.evaluation_results = None
        
        self.logger.info("Diversion Detection Pipeline initialized")
    
    def setup_logging(self, log_level: str) -> None:
        """Setup logging configuration."""
        # Create logs directory if it doesn't exist
        os.makedirs(f"{self.output_dir}/logs", exist_ok=True)
        
        # Configure logging
        log_filename = f"{self.output_dir}/logs/pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_filename),
                logging.StreamHandler(sys.stdout)
            ]
        )
    
    def run_complete_pipeline(self, evaluate_with_ground_truth: bool = True) -> Dict:
        """
        Execute the complete diversion detection pipeline.
        
        Args:
            evaluate_with_ground_truth: Whether to run supervised evaluation
            
        Returns:
            Dictionary with pipeline results and file paths
        """
        self.logger.info("=" * 80)
        self.logger.info("STARTING COMPLETE DIVERSION DETECTION PIPELINE")
        self.logger.info("=" * 80)
        
        pipeline_start_time = datetime.now()
        results = {
            'success': False,
            'start_time': pipeline_start_time,
            'files_created': [],
            'error_message': None
        }
        
        try:
            # Step 1: Load and validate data
            self.logger.info("STEP 1: Loading healthcare datasets...")
            self.datasets = self.load_data()
            results['datasets_loaded'] = len(self.datasets)
            
            # Step 2: Engineer diversion pattern features
            self.logger.info("STEP 2: Engineering diversion pattern features...")
            self.provider_features = self.engineer_features()
            results['providers_analyzed'] = len(self.provider_features)
            
            # Step 3: Preprocess and scale features
            self.logger.info("STEP 3: Preprocessing and scaling features...")
            self.preprocessed_data = self.preprocess_features()
            results['features_engineered'] = self.preprocessed_data['n_features']
            
            # Step 4: Train anomaly detection model
            self.logger.info("STEP 4: Training Isolation Forest model...")
            self.assessments = self.detect_anomalies()
            results['anomalies_detected'] = sum(1 for a in self.assessments if a.anomaly_flag)
            
            # Step 5: Evaluate model performance
            if evaluate_with_ground_truth:
                self.logger.info("STEP 5: Evaluating model performance...")
                self.evaluation_results = self.evaluate_performance()
                results['evaluation_completed'] = True
            else:
                self.logger.info("STEP 5: Running unsupervised evaluation...")
                self.evaluation_results = self.run_unsupervised_evaluation()
                results['unsupervised_evaluation_completed'] = True
            
            # Step 6: Generate visualizations
            self.logger.info("STEP 6: Generating visualizations...")
            viz_files = self.generate_visualizations()
            results['files_created'].extend(viz_files)
            
            # Step 7: Export final results
            self.logger.info("STEP 7: Exporting final results...")
            output_files = self.export_results()
            results['files_created'].extend(output_files)
            
            # Pipeline completion
            pipeline_end_time = datetime.now()
            pipeline_duration = pipeline_end_time - pipeline_start_time
            
            results.update({
                'success': True,
                'end_time': pipeline_end_time,
                'duration': pipeline_duration,
                'duration_seconds': pipeline_duration.total_seconds()
            })
            
            self.logger.info("=" * 80)
            self.logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            self.logger.info(f"Duration: {pipeline_duration}")
            self.logger.info(f"Files created: {len(results['files_created'])}")
            self.logger.info("=" * 80)
            
        except Exception as e:
            self.logger.error(f"Pipeline failed with error: {str(e)}")
            results['error_message'] = str(e)
            results['success'] = False
            raise
        
        return results
    
    def load_data(self) -> Dict[str, pd.DataFrame]:
        """Load and validate healthcare datasets."""
        self.logger.info("Loading healthcare datasets...")
        
        # Load all required datasets
        datasets = self.data_loader.load_healthcare_data()
        
        if not datasets:
            raise ValueError("No datasets loaded successfully")
        
        # Log dataset information
        total_records = 0
        for name, df in datasets.items():
            self.logger.info(f"  - {name}: {len(df):,} records, {len(df.columns)} columns")
            total_records += len(df)
        
        self.logger.info(f"Total records loaded: {total_records:,}")
        
        # Validate required datasets
        required_datasets = [
            'adc_transactions_injected_full',
            'med_admin_injected_full',
            'med_order_acute_injected_full',
            'personnel',
            'med_catalog'
        ]
        
        missing_datasets = [ds for ds in required_datasets if ds not in datasets]
        if missing_datasets:
            self.logger.warning(f"Missing optional datasets: {missing_datasets}")
        
        return datasets
    
    def engineer_features(self) -> pd.DataFrame:
        """Engineer 12 diversion pattern features."""
        self.logger.info("Engineering diversion pattern features...")
        
        # Compute all 12 diversion pattern features
        provider_features = self.feature_engineer.compute_provider_features(self.datasets)
        
        if provider_features.empty:
            raise ValueError("No provider features generated")
        
        # Save intermediate results
        features_file = f"{self.output_dir}/provider_diversion_features.csv"
        provider_features.to_csv(features_file, index=False)
        self.logger.info(f"Provider features saved to {features_file}")
        
        # Log feature statistics
        self.logger.info(f"Generated features for {len(provider_features)} providers:")
        feature_cols = [col for col in provider_features.columns if col != 'provider_id']
        for col in feature_cols:
            mean_val = provider_features[col].mean()
            std_val = provider_features[col].std()
            self.logger.info(f"  - {col}: mean={mean_val:.3f}, std={std_val:.3f}")
        
        return provider_features
    
    def preprocess_features(self) -> Dict:
        """Preprocess and scale features for anomaly detection."""
        self.logger.info("Preprocessing features...")
        
        if self.provider_features is None:
            raise ValueError("Provider features not available. Run engineer_features() first.")
        
        # Run complete preprocessing pipeline
        preprocessed_data = self.preprocessor.preprocess_for_isolation_forest(
            self.provider_features, fit_scaler=True
        )
        
        self.logger.info(f"Preprocessing completed:")
        self.logger.info(f"  - Providers: {preprocessed_data['n_providers']}")
        self.logger.info(f"  - Features: {preprocessed_data['n_features']}")
        self.logger.info(f"  - Feature names: {preprocessed_data['feature_columns']}")
        
        return preprocessed_data
    
    def detect_anomalies(self) -> List[ProviderRiskAssessment]:
        """Train Isolation Forest and detect anomalies."""
        self.logger.info("Training Isolation Forest model...")
        
        if self.preprocessed_data is None:
            raise ValueError("Preprocessed data not available. Run preprocess_features() first.")
        
        # Extract data for model training
        scaled_features = self.preprocessed_data['scaled_features']
        provider_ids = self.preprocessed_data['provider_ids']
        feature_names = self.preprocessed_data['feature_columns']
        
        # Run complete anomaly detection pipeline
        assessments = self.detector.detect_provider_anomalies(
            scaled_features, provider_ids, feature_names
        )
        
        # Save model
        model_file = f"{self.output_dir}/diversion_isolation_forest_model.pkl"
        self.detector.save_model(model_file)
        self.logger.info(f"Model saved to {model_file}")
        
        # Log detection results
        total_providers = len(assessments)
        flagged_providers = sum(1 for a in assessments if a.anomaly_flag)
        
        self.logger.info(f"Anomaly detection results:")
        self.logger.info(f"  - Total providers: {total_providers}")
        self.logger.info(f"  - Flagged providers: {flagged_providers}")
        self.logger.info(f"  - Flagged rate: {flagged_providers/total_providers:.1%}")
        
        # Show top 10 highest risk providers
        self.logger.info("Top 10 highest risk providers:")
        for i, assessment in enumerate(assessments[:10]):
            self.logger.info(f"  {i+1:2d}. Provider {assessment.provider_id}: "
                           f"Risk={assessment.risk_score:.1f}, "
                           f"Anomaly={assessment.anomaly_flag}")
        
        return assessments
    
    def evaluate_performance(self) -> Dict:
        """Evaluate model performance with ground truth."""
        self.logger.info("Evaluating model performance...")
        
        if not self.assessments:
            raise ValueError("No assessments available. Run detect_anomalies() first.")
        
        # Load ground truth and evaluate
        features_file = f"{self.output_dir}/provider_diversion_features.csv"
        
        # Run comprehensive evaluation
        eval_results = self.evaluator.evaluate_performance(self.assessments, features_file)
        
        # Validate suspicious provider identification
        validation_results = self.evaluator.validate_suspicious_providers(
            self.assessments, features_file, top_n=20
        )
        
        # Create evaluation visualizations
        viz_files = self.evaluator.create_evaluation_visualizations(eval_results, self.output_dir)
        
        # Export evaluation report
        report_file = self.evaluator.export_evaluation_report(
            eval_results, validation_results, f"{self.output_dir}/diversion_detection_evaluation_report.txt"
        )
        
        return {
            'evaluation_results': eval_results,
            'validation_results': validation_results,
            'visualization_files': viz_files,
            'report_file': report_file
        }
    
    def run_unsupervised_evaluation(self) -> Dict:
        """Run unsupervised evaluation without ground truth."""
        self.logger.info("Running unsupervised evaluation...")
        
        if not self.assessments:
            raise ValueError("No assessments available. Run detect_anomalies() first.")
        
        features_file = f"{self.output_dir}/provider_diversion_features.csv"
        
        # Run unsupervised evaluation
        unsup_results = self.unsupervised_evaluator.evaluate_anomaly_detection(
            self.assessments, features_file, self.detector
        )
        
        # Create visualizations
        viz_files = self.unsupervised_evaluator.create_unsupervised_visualizations(
            unsup_results, self.assessments, features_file, self.output_dir
        )
        
        # Export report
        report_file = self.unsupervised_evaluator.export_unsupervised_report(
            unsup_results, f"{self.output_dir}/unsupervised_evaluation_report.txt"
        )
        
        return {
            'unsupervised_results': unsup_results,
            'visualization_files': viz_files,
            'report_file': report_file
        }
    
    def generate_visualizations(self) -> List[str]:
        """Generate all visualization outputs."""
        self.logger.info("Generating visualizations...")
        
        if not self.assessments:
            raise ValueError("No assessments available. Run detect_anomalies() first.")
        
        features_file = f"{self.output_dir}/provider_diversion_features.csv"
        created_files = []
        
        try:
            # 1. Anomaly detection result plots
            anomaly_files = self.visualizer.create_anomaly_detection_plots(
                self.assessments, features_file
            )
            created_files.extend(anomaly_files)
            
            # 2. Feature contribution analysis
            contribution_files = self.visualizer.create_feature_contribution_analysis(
                self.assessments, features_file, top_n_providers=10
            )
            created_files.extend(contribution_files)
            
            # 3. Provider behavior patterns
            behavior_files = self.visualizer.create_provider_behavior_patterns(
                self.assessments, features_file
            )
            created_files.extend(behavior_files)
            
            self.logger.info(f"Generated {len(created_files)} visualization files")
            
        except Exception as e:
            self.logger.error(f"Error generating visualizations: {str(e)}")
        
        return created_files
    
    def export_results(self) -> List[str]:
        """Export all final results and reports."""
        self.logger.info("Exporting final results...")
        
        if not self.assessments:
            raise ValueError("No assessments available. Run detect_anomalies() first.")
        
        created_files = []
        
        try:
            # 1. Export final CSV with risk assessments
            final_csv = self.visualizer.export_final_csv(
                self.assessments, "final_provider_risk_assessment.csv"
            )
            created_files.append(final_csv)
            
            # 2. Export comprehensive results (with features)
            features_file = f"{self.output_dir}/provider_diversion_features.csv"
            comprehensive_csv = self.evaluator.export_comprehensive_results(
                self.assessments, features_file, f"{self.output_dir}/final_comprehensive_provider_results.csv"
            )
            created_files.append(comprehensive_csv)
            
            # 3. Generate comprehensive report
            comprehensive_report = self.visualizer.generate_comprehensive_report(
                self.assessments, features_file, f"{self.output_dir}/diversion_detection_report.txt"
            )
            created_files.append(comprehensive_report)
            
            self.logger.info(f"Exported {len(created_files)} result files")
            
        except Exception as e:
            self.logger.error(f"Error exporting results: {str(e)}")
        
        return created_files
    
    def get_pipeline_summary(self) -> Dict:
        """Get summary of pipeline execution."""
        if not self.assessments:
            return {"status": "Pipeline not executed"}
        
        total_providers = len(self.assessments)
        flagged_providers = sum(1 for a in self.assessments if a.anomaly_flag)
        
        summary = {
            "total_providers": total_providers,
            "flagged_providers": flagged_providers,
            "flagged_percentage": (flagged_providers / total_providers) * 100,
            "datasets_loaded": len(self.datasets),
            "features_engineered": len(self.preprocessed_data['feature_columns']) if self.preprocessed_data else 0,
            "model_contamination": self.detector.contamination,
            "model_n_estimators": self.detector.n_estimators
        }
        
        if self.assessments:
            risk_scores = [a.risk_score for a in self.assessments]
            summary.update({
                "avg_risk_score": np.mean(risk_scores),
                "max_risk_score": max(risk_scores),
                "min_risk_score": min(risk_scores),
                "high_risk_providers": len([s for s in risk_scores if s >= 80]),
                "medium_risk_providers": len([s for s in risk_scores if 50 <= s < 80]),
                "low_risk_providers": len([s for s in risk_scores if s < 50])
            })
        
        return summary


def main():
    """Main function to run the complete pipeline."""
    print("Diversion Pattern Detection Pipeline")
    print("=" * 50)
    
    # Initialize pipeline
    pipeline = DiversionDetectionPipeline(output_dir=".", log_level="INFO")
    
    try:
        # Run complete pipeline
        results = pipeline.run_complete_pipeline(evaluate_with_ground_truth=True)
        
        # Print summary
        summary = pipeline.get_pipeline_summary()
        
        print("\nPIPELINE EXECUTION SUMMARY")
        print("-" * 30)
        print(f"Status: {'SUCCESS' if results['success'] else 'FAILED'}")
        print(f"Duration: {results.get('duration', 'N/A')}")
        print(f"Total Providers: {summary.get('total_providers', 0)}")
        print(f"Flagged Providers: {summary.get('flagged_providers', 0)} ({summary.get('flagged_percentage', 0):.1f}%)")
        print(f"Files Created: {len(results.get('files_created', []))}")
        
        if results['success']:
            print(f"\nKey Output Files:")
            key_files = [
                "final_provider_risk_assessment.csv",
                "final_comprehensive_provider_results.csv", 
                "diversion_detection_report.txt",
                "diversion_detection_evaluation_report.txt"
            ]
            for filename in key_files:
                if any(filename in f for f in results['files_created']):
                    print(f"  ✓ {filename}")
        
        print(f"\nFor detailed results, check the generated files and logs.")
        
    except Exception as e:
        print(f"Pipeline failed: {str(e)}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())