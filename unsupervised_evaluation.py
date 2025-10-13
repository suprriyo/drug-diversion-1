#!/usr/bin/env python3
"""
Unsupervised evaluation system for diversion pattern detection.
This module provides evaluation metrics that don't require ground truth labels.

Implements proper unsupervised anomaly detection evaluation including:
- Silhouette analysis
- Anomaly score distribution analysis
- Feature importance and contribution analysis
- Stability and consistency testing
- Outlier detection quality metrics
"""

import pandas as pd
import numpy as np
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from anomaly_detector import ProviderRiskAssessment, DiversionDetector
import warnings
warnings.filterwarnings('ignore')

@dataclass
class UnsupervisedEvaluationResults:
    """Data class for unsupervised evaluation results."""
    silhouette_score: float
    anomaly_separation_score: float
    feature_importance: Dict[str, float]
    score_distribution_stats: Dict[str, float]
    stability_score: float
    outlier_factor: float
    cluster_quality: Dict[str, float]
    anomaly_characteristics: Dict[str, float]

class UnsupervisedEvaluationSystem:
    """
    Unsupervised evaluation system for anomaly detection.
    Provides metrics that don't require ground truth labels.
    """
    
    def __init__(self):
        """Initialize the unsupervised evaluation system."""
        self.logger = logging.getLogger(__name__)
        
    def evaluate_anomaly_detection(self, assessments: List[ProviderRiskAssessment],
                                 features_file: str = "provider_diversion_features.csv",
                                 detector: Optional[DiversionDetector] = None) -> UnsupervisedEvaluationResults:
        """
        Comprehensive unsupervised evaluation of anomaly detection results.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            features_file: Path to the features CSV file
            detector: Optional trained DiversionDetector for additional analysis
            
        Returns:
            UnsupervisedEvaluationResults object
        """
        self.logger.info("=== UNSUPERVISED ANOMALY DETECTION EVALUATION ===")
        
        # Load features and merge with assessments
        features_df = pd.read_csv(features_file)
        assessments_df = pd.DataFrame([{
            'provider_id': a.provider_id,
            'risk_score': a.risk_score,
            'model_score': a.model_score,
            'anomaly_flag': a.anomaly_flag
        } for a in assessments])
        
        merged_df = pd.merge(features_df, assessments_df, on='provider_id')
        
        # Extract feature matrix (exclude ID and assessment columns)
        feature_cols = [col for col in features_df.columns if col != 'provider_id']
        X = merged_df[feature_cols].values
        
        # Standardize features for analysis
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Get anomaly labels and scores
        anomaly_labels = merged_df['anomaly_flag'].values
        risk_scores = merged_df['risk_score'].values
        model_scores = merged_df['model_score'].values
        
        self.logger.info(f"Evaluating {len(merged_df)} providers with {len(feature_cols)} features")
        
        # 1. Silhouette Analysis
        silhouette_score_val = self._calculate_silhouette_score(X_scaled, anomaly_labels)
        
        # 2. Anomaly Separation Analysis
        separation_score = self._calculate_anomaly_separation(X_scaled, anomaly_labels, risk_scores)
        
        # 3. Feature Importance Analysis
        feature_importance = self._calculate_feature_importance(X_scaled, risk_scores, feature_cols, detector)
        
        # 4. Score Distribution Analysis
        score_stats = self._analyze_score_distribution(risk_scores, model_scores, anomaly_labels)
        
        # 5. Stability Analysis
        stability_score = self._calculate_stability_score(X_scaled, detector) if detector else 0.0
        
        # 6. Outlier Factor Analysis
        outlier_factor = self._calculate_outlier_factor(X_scaled, anomaly_labels)
        
        # 7. Cluster Quality Analysis
        cluster_quality = self._analyze_cluster_quality(X_scaled, anomaly_labels)
        
        # 8. Anomaly Characteristics Analysis
        anomaly_characteristics = self._analyze_anomaly_characteristics(merged_df, feature_cols)
        
        # Create results object
        results = UnsupervisedEvaluationResults(
            silhouette_score=silhouette_score_val,
            anomaly_separation_score=separation_score,
            feature_importance=feature_importance,
            score_distribution_stats=score_stats,
            stability_score=stability_score,
            outlier_factor=outlier_factor,
            cluster_quality=cluster_quality,
            anomaly_characteristics=anomaly_characteristics
        )
        
        # Log results
        self._log_evaluation_results(results)
        
        return results
    
    def _calculate_silhouette_score(self, X_scaled: np.ndarray, anomaly_labels: np.ndarray) -> float:
        """Calculate silhouette score for anomaly detection quality."""
        self.logger.info("Calculating silhouette score...")
        
        try:
            # Convert boolean anomaly flags to binary labels (0=normal, 1=anomaly)
            binary_labels = anomaly_labels.astype(int)
            
            # Check if we have both classes
            unique_labels = np.unique(binary_labels)
            if len(unique_labels) < 2:
                self.logger.warning("Only one class present, cannot calculate silhouette score")
                return 0.0
            
            # Calculate silhouette score
            sil_score = silhouette_score(X_scaled, binary_labels)
            self.logger.info(f"Silhouette score: {sil_score:.3f}")
            
            return sil_score
            
        except Exception as e:
            self.logger.warning(f"Could not calculate silhouette score: {e}")
            return 0.0
    
    def _calculate_anomaly_separation(self, X_scaled: np.ndarray, anomaly_labels: np.ndarray, 
                                    risk_scores: np.ndarray) -> float:
        """Calculate how well anomalies are separated from normal points."""
        self.logger.info("Calculating anomaly separation score...")
        
        try:
            # Get anomaly and normal indices
            anomaly_idx = anomaly_labels.astype(bool)
            normal_idx = ~anomaly_idx
            
            if not np.any(anomaly_idx) or not np.any(normal_idx):
                return 0.0
            
            # Calculate mean distances within and between groups
            anomaly_points = X_scaled[anomaly_idx]
            normal_points = X_scaled[normal_idx]
            
            # Average distance between anomalies and normal points
            inter_distances = []
            for anomaly_point in anomaly_points:
                distances = np.linalg.norm(normal_points - anomaly_point, axis=1)
                inter_distances.extend(distances)
            
            # Average distance within normal points
            intra_distances = []
            for i, point1 in enumerate(normal_points):
                for point2 in normal_points[i+1:]:
                    intra_distances.append(np.linalg.norm(point1 - point2))
            
            if len(intra_distances) == 0:
                return 0.0
            
            # Separation score: higher when anomalies are far from normal points
            avg_inter_distance = np.mean(inter_distances)
            avg_intra_distance = np.mean(intra_distances)
            
            separation_score = avg_inter_distance / (avg_intra_distance + 1e-8)
            
            self.logger.info(f"Anomaly separation score: {separation_score:.3f}")
            return separation_score
            
        except Exception as e:
            self.logger.warning(f"Could not calculate separation score: {e}")
            return 0.0
    
    def _calculate_feature_importance(self, X_scaled: np.ndarray, risk_scores: np.ndarray,
                                    feature_names: List[str], detector: Optional[DiversionDetector]) -> Dict[str, float]:
        """Calculate feature importance for anomaly detection."""
        self.logger.info("Calculating feature importance...")
        
        try:
            if detector and hasattr(detector, 'get_feature_importance'):
                # Use detector's feature importance if available
                importance = detector.get_feature_importance(X_scaled)
            else:
                # Calculate correlation-based importance
                importance = {}
                for i, feature_name in enumerate(feature_names):
                    # Correlation between feature values and risk scores
                    correlation = np.abs(np.corrcoef(X_scaled[:, i], risk_scores)[0, 1])
                    importance[feature_name] = correlation if not np.isnan(correlation) else 0.0
            
            # Normalize importance scores
            total_importance = sum(importance.values())
            if total_importance > 0:
                importance = {k: v/total_importance for k, v in importance.items()}
            
            # Sort by importance
            importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
            
            self.logger.info("Top 5 most important features:")
            for i, (feature, imp) in enumerate(list(importance.items())[:5]):
                self.logger.info(f"  {i+1}. {feature}: {imp:.3f}")
            
            return importance
            
        except Exception as e:
            self.logger.warning(f"Could not calculate feature importance: {e}")
            return {}
    
    def _analyze_score_distribution(self, risk_scores: np.ndarray, model_scores: np.ndarray,
                                  anomaly_labels: np.ndarray) -> Dict[str, float]:
        """Analyze the distribution of anomaly scores."""
        self.logger.info("Analyzing score distributions...")
        
        try:
            anomaly_idx = anomaly_labels.astype(bool)
            normal_idx = ~anomaly_idx
            
            stats = {}
            
            # Risk score statistics
            stats['risk_score_mean'] = np.mean(risk_scores)
            stats['risk_score_std'] = np.std(risk_scores)
            stats['risk_score_range'] = np.max(risk_scores) - np.min(risk_scores)
            
            # Model score statistics
            stats['model_score_mean'] = np.mean(model_scores)
            stats['model_score_std'] = np.std(model_scores)
            stats['model_score_range'] = np.max(model_scores) - np.min(model_scores)
            
            # Separation between anomaly and normal scores
            if np.any(anomaly_idx) and np.any(normal_idx):
                anomaly_risk_mean = np.mean(risk_scores[anomaly_idx])
                normal_risk_mean = np.mean(risk_scores[normal_idx])
                stats['risk_score_separation'] = anomaly_risk_mean - normal_risk_mean
                
                anomaly_model_mean = np.mean(model_scores[anomaly_idx])
                normal_model_mean = np.mean(model_scores[normal_idx])
                stats['model_score_separation'] = anomaly_model_mean - normal_model_mean
            else:
                stats['risk_score_separation'] = 0.0
                stats['model_score_separation'] = 0.0
            
            # Score distribution quality (higher separation is better)
            stats['score_quality'] = abs(stats['risk_score_separation']) / (stats['risk_score_std'] + 1e-8)
            
            self.logger.info(f"Score distribution quality: {stats['score_quality']:.3f}")
            
            return stats
            
        except Exception as e:
            self.logger.warning(f"Could not analyze score distribution: {e}")
            return {}
    
    def _calculate_stability_score(self, X_scaled: np.ndarray, detector: DiversionDetector) -> float:
        """Calculate stability of anomaly detection across multiple runs."""
        self.logger.info("Calculating stability score...")
        
        try:
            if not detector:
                return 0.0
            
            # Run detection multiple times with different random seeds
            n_runs = 5
            all_predictions = []
            
            for seed in range(n_runs):
                # Create new detector with different random seed
                temp_detector = DiversionDetector(
                    contamination=detector.contamination,
                    n_estimators=detector.n_estimators,
                    random_state=seed
                )
                
                # Fit and predict
                temp_detector.fit_isolation_forest(X_scaled)
                predictions, _ = temp_detector.predict_anomalies(X_scaled)
                all_predictions.append(predictions)
            
            # Calculate agreement between runs
            agreements = []
            for i in range(n_runs):
                for j in range(i+1, n_runs):
                    agreement = np.mean(all_predictions[i] == all_predictions[j])
                    agreements.append(agreement)
            
            stability_score = np.mean(agreements)
            self.logger.info(f"Stability score: {stability_score:.3f}")
            
            return stability_score
            
        except Exception as e:
            self.logger.warning(f"Could not calculate stability score: {e}")
            return 0.0
    
    def _calculate_outlier_factor(self, X_scaled: np.ndarray, anomaly_labels: np.ndarray) -> float:
        """Calculate local outlier factor for detected anomalies."""
        self.logger.info("Calculating outlier factor...")
        
        try:
            from sklearn.neighbors import LocalOutlierFactor
            
            # Calculate LOF scores
            lof = LocalOutlierFactor(n_neighbors=20, contamination='auto')
            lof_scores = lof.fit_predict(X_scaled)
            
            # Compare LOF results with our anomaly detection
            anomaly_idx = anomaly_labels.astype(bool)
            lof_anomaly_idx = lof_scores == -1
            
            # Calculate agreement
            agreement = np.mean(anomaly_idx == lof_anomaly_idx)
            
            self.logger.info(f"LOF agreement score: {agreement:.3f}")
            
            return agreement
            
        except Exception as e:
            self.logger.warning(f"Could not calculate outlier factor: {e}")
            return 0.0
    
    def _analyze_cluster_quality(self, X_scaled: np.ndarray, anomaly_labels: np.ndarray) -> Dict[str, float]:
        """Analyze clustering quality of normal vs anomalous points."""
        self.logger.info("Analyzing cluster quality...")
        
        try:
            # Use PCA for dimensionality reduction
            pca = PCA(n_components=min(5, X_scaled.shape[1]))
            X_pca = pca.fit_transform(X_scaled)
            
            # Try different numbers of clusters
            cluster_scores = {}
            for n_clusters in [2, 3, 4, 5]:
                if n_clusters <= len(X_scaled):
                    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                    cluster_labels = kmeans.fit_predict(X_pca)
                    
                    # Calculate silhouette score for clustering
                    if len(np.unique(cluster_labels)) > 1:
                        sil_score = silhouette_score(X_pca, cluster_labels)
                        cluster_scores[f'kmeans_{n_clusters}'] = sil_score
            
            # Overall cluster quality
            if cluster_scores:
                cluster_scores['best_clustering'] = max(cluster_scores.values())
            else:
                cluster_scores['best_clustering'] = 0.0
            
            self.logger.info(f"Best clustering score: {cluster_scores.get('best_clustering', 0.0):.3f}")
            
            return cluster_scores
            
        except Exception as e:
            self.logger.warning(f"Could not analyze cluster quality: {e}")
            return {}
    
    def _analyze_anomaly_characteristics(self, merged_df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
        """Analyze characteristics of detected anomalies."""
        self.logger.info("Analyzing anomaly characteristics...")
        
        try:
            anomaly_df = merged_df[merged_df['anomaly_flag'] == True]
            normal_df = merged_df[merged_df['anomaly_flag'] == False]
            
            if len(anomaly_df) == 0 or len(normal_df) == 0:
                return {}
            
            characteristics = {}
            
            # Feature value differences between anomalies and normal
            for feature in feature_cols:
                anomaly_mean = anomaly_df[feature].mean()
                normal_mean = normal_df[feature].mean()
                normal_std = normal_df[feature].std()
                
                if normal_std > 0:
                    # Z-score difference
                    z_diff = abs(anomaly_mean - normal_mean) / normal_std
                    characteristics[f'{feature}_zscore_diff'] = z_diff
            
            # Overall anomaly distinctiveness
            if characteristics:
                characteristics['avg_feature_distinctiveness'] = np.mean(list(characteristics.values()))
            
            # Anomaly concentration (how concentrated are the anomalies in feature space)
            anomaly_features = anomaly_df[feature_cols].values
            if len(anomaly_features) > 1:
                # Calculate average pairwise distance among anomalies
                distances = []
                for i in range(len(anomaly_features)):
                    for j in range(i+1, len(anomaly_features)):
                        dist = np.linalg.norm(anomaly_features[i] - anomaly_features[j])
                        distances.append(dist)
                
                characteristics['anomaly_concentration'] = 1.0 / (np.mean(distances) + 1e-8)
            
            self.logger.info(f"Average feature distinctiveness: {characteristics.get('avg_feature_distinctiveness', 0.0):.3f}")
            
            return characteristics
            
        except Exception as e:
            self.logger.warning(f"Could not analyze anomaly characteristics: {e}")
            return {}
    
    def _log_evaluation_results(self, results: UnsupervisedEvaluationResults) -> None:
        """Log comprehensive evaluation results."""
        self.logger.info("=== UNSUPERVISED EVALUATION RESULTS ===")
        self.logger.info(f"Silhouette Score: {results.silhouette_score:.3f}")
        self.logger.info(f"Anomaly Separation Score: {results.anomaly_separation_score:.3f}")
        self.logger.info(f"Stability Score: {results.stability_score:.3f}")
        self.logger.info(f"Outlier Factor Agreement: {results.outlier_factor:.3f}")
        
        if results.score_distribution_stats:
            self.logger.info(f"Score Quality: {results.score_distribution_stats.get('score_quality', 0.0):.3f}")
        
        if results.cluster_quality:
            self.logger.info(f"Best Clustering Score: {results.cluster_quality.get('best_clustering', 0.0):.3f}")
        
        if results.anomaly_characteristics:
            self.logger.info(f"Feature Distinctiveness: {results.anomaly_characteristics.get('avg_feature_distinctiveness', 0.0):.3f}")
    
    def create_unsupervised_visualizations(self, results: UnsupervisedEvaluationResults,
                                         assessments: List[ProviderRiskAssessment],
                                         features_file: str = "provider_diversion_features.csv",
                                         output_dir: str = ".") -> List[str]:
        """Create visualizations for unsupervised evaluation."""
        self.logger.info("Creating unsupervised evaluation visualizations...")
        
        created_files = []
        
        try:
            # Load data
            features_df = pd.read_csv(features_file)
            assessments_df = pd.DataFrame([{
                'provider_id': a.provider_id,
                'risk_score': a.risk_score,
                'model_score': a.model_score,
                'anomaly_flag': a.anomaly_flag
            } for a in assessments])
            
            merged_df = pd.merge(features_df, assessments_df, on='provider_id')
            
            # 1. Risk Score Distribution
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.hist(merged_df[merged_df['anomaly_flag'] == False]['risk_score'], 
                    bins=30, alpha=0.7, label='Normal', color='blue')
            plt.hist(merged_df[merged_df['anomaly_flag'] == True]['risk_score'], 
                    bins=30, alpha=0.7, label='Anomaly', color='red')
            plt.xlabel('Risk Score')
            plt.ylabel('Frequency')
            plt.title('Risk Score Distribution')
            plt.legend()
            
            plt.subplot(1, 2, 2)
            plt.hist(merged_df[merged_df['anomaly_flag'] == False]['model_score'], 
                    bins=30, alpha=0.7, label='Normal', color='blue')
            plt.hist(merged_df[merged_df['anomaly_flag'] == True]['model_score'], 
                    bins=30, alpha=0.7, label='Anomaly', color='red')
            plt.xlabel('Model Score')
            plt.ylabel('Frequency')
            plt.title('Model Score Distribution')
            plt.legend()
            
            plt.tight_layout()
            score_dist_file = f"{output_dir}/unsupervised_score_distributions.png"
            plt.savefig(score_dist_file, dpi=300, bbox_inches='tight')
            plt.close()
            created_files.append(score_dist_file)
            
            # 2. Feature Importance Plot
            if results.feature_importance:
                plt.figure(figsize=(12, 8))
                features = list(results.feature_importance.keys())[:10]  # Top 10
                importances = [results.feature_importance[f] for f in features]
                
                plt.barh(features, importances, color='skyblue')
                plt.xlabel('Importance Score')
                plt.title('Feature Importance for Anomaly Detection')
                plt.tight_layout()
                
                importance_file = f"{output_dir}/unsupervised_feature_importance.png"
                plt.savefig(importance_file, dpi=300, bbox_inches='tight')
                plt.close()
                created_files.append(importance_file)
            
            # 3. Evaluation Metrics Summary
            plt.figure(figsize=(10, 6))
            metrics = {
                'Silhouette Score': results.silhouette_score,
                'Separation Score': results.anomaly_separation_score,
                'Stability Score': results.stability_score,
                'Outlier Agreement': results.outlier_factor,
                'Score Quality': results.score_distribution_stats.get('score_quality', 0.0),
                'Clustering Score': results.cluster_quality.get('best_clustering', 0.0)
            }
            
            # Filter out zero values for better visualization
            metrics = {k: v for k, v in metrics.items() if v > 0}
            
            if metrics:
                bars = plt.bar(metrics.keys(), metrics.values(), color='lightgreen', edgecolor='darkgreen')
                plt.title('Unsupervised Evaluation Metrics')
                plt.ylabel('Score')
                plt.xticks(rotation=45)
                
                # Add value labels on bars
                for bar, value in zip(bars, metrics.values()):
                    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom')
                
                plt.tight_layout()
                
                metrics_file = f"{output_dir}/unsupervised_evaluation_metrics.png"
                plt.savefig(metrics_file, dpi=300, bbox_inches='tight')
                plt.close()
                created_files.append(metrics_file)
            
            self.logger.info(f"Created {len(created_files)} visualization files")
            
        except Exception as e:
            self.logger.error(f"Error creating visualizations: {str(e)}")
        
        return created_files
    
    def export_unsupervised_report(self, results: UnsupervisedEvaluationResults,
                                 output_file: str = "unsupervised_evaluation_report.txt") -> str:
        """Export comprehensive unsupervised evaluation report."""
        self.logger.info(f"Exporting unsupervised evaluation report to {output_file}")
        
        try:
            with open(output_file, 'w') as f:
                f.write("UNSUPERVISED ANOMALY DETECTION EVALUATION REPORT\n")
                f.write("=" * 60 + "\n\n")
                
                # Core Metrics
                f.write("CORE EVALUATION METRICS\n")
                f.write("-" * 25 + "\n")
                f.write(f"Silhouette Score:           {results.silhouette_score:.3f}\n")
                f.write(f"Anomaly Separation Score:   {results.anomaly_separation_score:.3f}\n")
                f.write(f"Stability Score:            {results.stability_score:.3f}\n")
                f.write(f"Outlier Factor Agreement:   {results.outlier_factor:.3f}\n\n")
                
                # Score Distribution Analysis
                if results.score_distribution_stats:
                    f.write("SCORE DISTRIBUTION ANALYSIS\n")
                    f.write("-" * 28 + "\n")
                    for key, value in results.score_distribution_stats.items():
                        f.write(f"{key.replace('_', ' ').title()}: {value:.3f}\n")
                    f.write("\n")
                
                # Feature Importance
                if results.feature_importance:
                    f.write("FEATURE IMPORTANCE ANALYSIS\n")
                    f.write("-" * 28 + "\n")
                    for i, (feature, importance) in enumerate(list(results.feature_importance.items())[:10]):
                        f.write(f"{i+1:2d}. {feature}: {importance:.3f}\n")
                    f.write("\n")
                
                # Cluster Quality
                if results.cluster_quality:
                    f.write("CLUSTERING ANALYSIS\n")
                    f.write("-" * 19 + "\n")
                    for key, value in results.cluster_quality.items():
                        f.write(f"{key.replace('_', ' ').title()}: {value:.3f}\n")
                    f.write("\n")
                
                # Anomaly Characteristics
                if results.anomaly_characteristics:
                    f.write("ANOMALY CHARACTERISTICS\n")
                    f.write("-" * 23 + "\n")
                    for key, value in results.anomaly_characteristics.items():
                        if not key.endswith('_zscore_diff'):  # Skip individual feature z-scores
                            f.write(f"{key.replace('_', ' ').title()}: {value:.3f}\n")
                    f.write("\n")
                
                # Interpretation Guide
                f.write("INTERPRETATION GUIDE\n")
                f.write("-" * 20 + "\n")
                f.write("Silhouette Score: Higher is better (>0.5 good, >0.7 excellent)\n")
                f.write("Separation Score: Higher indicates better anomaly separation\n")
                f.write("Stability Score: Higher indicates more consistent results\n")
                f.write("Outlier Agreement: Higher indicates agreement with LOF method\n")
                f.write("Score Quality: Higher indicates better score separation\n")
            
            self.logger.info(f"Unsupervised evaluation report exported to {output_file}")
            return output_file
            
        except Exception as e:
            self.logger.error(f"Error exporting report: {str(e)}")
            raise


if __name__ == "__main__":
    # Test the unsupervised evaluation system
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    print("Unsupervised Evaluation System - Test Mode")
    print("This system evaluates anomaly detection without ground truth labels")
    print("Metrics include: silhouette analysis, separation scores, stability testing")