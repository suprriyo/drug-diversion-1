#!/usr/bin/env python3
"""
Visualization and output generation system for diversion pattern detection.
Implements Requirements 5.1, 5.2, 5.3, 5.4 from the specification.

This module provides comprehensive visualization capabilities including:
- Anomaly detection result plots
- Feature contribution analysis for flagged providers
- Final CSV export with provider risk assessments
- Interactive visualizations showing provider behavior patterns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from anomaly_detector import ProviderRiskAssessment, DiversionDetector
import warnings
warnings.filterwarnings('ignore')

class VisualizationSystem:
    """
    Comprehensive visualization and output generation system for diversion detection.
    """
    
    def __init__(self, output_dir: str = "."):
        """Initialize the visualization system."""
        self.output_dir = output_dir
        self.logger = logging.getLogger(__name__)
        
        # Set up matplotlib style
        plt.style.use('default')
        sns.set_palette("husl")
        
    def create_anomaly_detection_plots(self, assessments: List[ProviderRiskAssessment],
                                     features_file: str = "provider_diversion_features.csv") -> List[str]:
        """
        Create comprehensive plots showing anomaly detection results.
        Implements Requirement 5.1: Create visualizations showing anomaly score distributions and provider rankings.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            features_file: Path to the features CSV file
            
        Returns:
            List of created visualization file paths
        """
        self.logger.info("Creating anomaly detection result plots...")
        
        created_files = []
        
        try:
            # Load features and merge with assessments
            features_df = pd.read_csv(features_file)
            assessments_df = pd.DataFrame([{
                'provider_id': a.provider_id,
                'risk_score': a.risk_score,
                'model_score': a.model_score,
                'anomaly_flag': a.anomaly_flag
            } for a in assessments])
            
            merged_df = pd.merge(features_df, assessments_df, on='provider_id')
            
            # 1. Risk Score Distribution and Rankings
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # Risk score distribution
            axes[0, 0].hist(merged_df[merged_df['anomaly_flag'] == False]['risk_score'], 
                           bins=30, alpha=0.7, label='Normal Providers', color='lightblue', edgecolor='blue')
            axes[0, 0].hist(merged_df[merged_df['anomaly_flag'] == True]['risk_score'], 
                           bins=30, alpha=0.8, label='Flagged Providers', color='lightcoral', edgecolor='red')
            axes[0, 0].set_xlabel('Risk Score')
            axes[0, 0].set_ylabel('Number of Providers')
            axes[0, 0].set_title('Risk Score Distribution')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Model score distribution
            axes[0, 1].hist(merged_df[merged_df['anomaly_flag'] == False]['model_score'], 
                           bins=30, alpha=0.7, label='Normal Providers', color='lightgreen', edgecolor='green')
            axes[0, 1].hist(merged_df[merged_df['anomaly_flag'] == True]['model_score'], 
                           bins=30, alpha=0.8, label='Flagged Providers', color='orange', edgecolor='darkorange')
            axes[0, 1].set_xlabel('Model Score (Isolation Forest)')
            axes[0, 1].set_ylabel('Number of Providers')
            axes[0, 1].set_title('Model Score Distribution')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
            
            # Top 20 highest risk providers
            top_risk = merged_df.nlargest(20, 'risk_score')
            colors = ['red' if flag else 'blue' for flag in top_risk['anomaly_flag']]
            axes[1, 0].barh(range(len(top_risk)), top_risk['risk_score'], color=colors, alpha=0.7)
            axes[1, 0].set_yticks(range(len(top_risk)))
            axes[1, 0].set_yticklabels([f"Provider {pid}" for pid in top_risk['provider_id']])
            axes[1, 0].set_xlabel('Risk Score')
            axes[1, 0].set_title('Top 20 Highest Risk Providers')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Risk vs Model Score Scatter
            normal_providers = merged_df[merged_df['anomaly_flag'] == False]
            flagged_providers = merged_df[merged_df['anomaly_flag'] == True]
            
            axes[1, 1].scatter(normal_providers['model_score'], normal_providers['risk_score'], 
                              alpha=0.6, c='blue', label='Normal Providers', s=30)
            axes[1, 1].scatter(flagged_providers['model_score'], flagged_providers['risk_score'], 
                              alpha=0.8, c='red', label='Flagged Providers', s=50, marker='^')
            axes[1, 1].set_xlabel('Model Score')
            axes[1, 1].set_ylabel('Risk Score')
            axes[1, 1].set_title('Risk Score vs Model Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            anomaly_plots_file = f"{self.output_dir}/anomaly_detection_results.png"
            plt.savefig(anomaly_plots_file, dpi=300, bbox_inches='tight')
            plt.close()
            created_files.append(anomaly_plots_file)
            
            # 2. Provider Risk Ranking Visualization
            plt.figure(figsize=(12, 8))
            
            # Sort providers by risk score
            sorted_providers = merged_df.sort_values('risk_score', ascending=False)
            
            # Create color map based on anomaly flag
            colors = ['red' if flag else 'lightblue' for flag in sorted_providers['anomaly_flag']]
            
            plt.scatter(range(len(sorted_providers)), sorted_providers['risk_score'], 
                       c=colors, alpha=0.7, s=40)
            
            # Add threshold line if there's a clear separation
            if len(flagged_providers) > 0:
                min_flagged_risk = flagged_providers['risk_score'].min()
                plt.axhline(y=min_flagged_risk, color='red', linestyle='--', alpha=0.7, 
                           label=f'Anomaly Threshold ({min_flagged_risk:.1f})')
            
            plt.xlabel('Provider Rank (by Risk Score)')
            plt.ylabel('Risk Score')
            plt.title('Provider Risk Score Rankings')
            plt.grid(True, alpha=0.3)
            
            # Add legend
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor='red', label='Flagged Providers'),
                             Patch(facecolor='lightblue', label='Normal Providers')]
            plt.legend(handles=legend_elements)
            
            plt.tight_layout()
            ranking_file = f"{self.output_dir}/provider_risk_rankings.png"
            plt.savefig(ranking_file, dpi=300, bbox_inches='tight')
            plt.close()
            created_files.append(ranking_file)
            
            self.logger.info(f"Created {len(created_files)} anomaly detection plots")
            
        except Exception as e:
            self.logger.error(f"Error creating anomaly detection plots: {str(e)}")
            
        return created_files    

    def create_feature_contribution_analysis(self, assessments: List[ProviderRiskAssessment],
                                            features_file: str = "provider_diversion_features.csv",
                                            top_n_providers: int = 10) -> List[str]:
        """
        Create visualizations showing which specific diversion pattern features contributed to anomaly scores.
        Implements Requirement 5.2: Show which specific diversion pattern features contributed to their anomaly scores.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            features_file: Path to the features CSV file
            top_n_providers: Number of top risk providers to analyze
            
        Returns:
            List of created visualization file paths
        """
        self.logger.info("Creating feature contribution analysis...")
        
        created_files = []
        
        try:
            # Load features and merge with assessments
            features_df = pd.read_csv(features_file)
            assessments_df = pd.DataFrame([{
                'provider_id': a.provider_id,
                'risk_score': a.risk_score,
                'model_score': a.model_score,
                'anomaly_flag': a.anomaly_flag
            } for a in assessments])
            
            merged_df = pd.merge(features_df, assessments_df, on='provider_id')
            
            # Get feature columns (exclude provider_id and assessment columns)
            feature_cols = [col for col in features_df.columns if col != 'provider_id']
            
            # 1. Feature Heatmap for Top Risk Providers
            top_providers = merged_df.nlargest(top_n_providers, 'risk_score')
            
            plt.figure(figsize=(14, 8))
            
            # Normalize features for better visualization
            feature_data = top_providers[feature_cols].copy()
            
            # Z-score normalization for heatmap
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            feature_data_scaled = pd.DataFrame(
                scaler.fit_transform(feature_data),
                columns=feature_cols,
                index=[f"Provider {pid}" for pid in top_providers['provider_id']]
            )
            
            # Create heatmap
            sns.heatmap(feature_data_scaled.T, annot=True, fmt='.2f', cmap='RdYlBu_r', 
                       center=0, cbar_kws={'label': 'Standardized Feature Value'})
            plt.title(f'Feature Patterns for Top {top_n_providers} Highest Risk Providers')
            plt.xlabel('Providers (Ranked by Risk Score)')
            plt.ylabel('Diversion Pattern Features')
            plt.xticks(rotation=45)
            plt.yticks(rotation=0)
            
            plt.tight_layout()
            heatmap_file = f"{self.output_dir}/feature_contribution_heatmap.png"
            plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
            plt.close()
            created_files.append(heatmap_file)
            
            # 2. Feature Importance Analysis
            # Calculate correlation between each feature and risk scores
            feature_importance = {}
            for feature in feature_cols:
                correlation = np.corrcoef(merged_df[feature], merged_df['risk_score'])[0, 1]
                feature_importance[feature] = abs(correlation) if not np.isnan(correlation) else 0.0
            
            # Sort by importance
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            
            plt.figure(figsize=(12, 8))
            features, importances = zip(*sorted_features)
            
            bars = plt.barh(features, importances, color='skyblue', edgecolor='navy', alpha=0.7)
            plt.xlabel('Correlation with Risk Score (Absolute Value)')
            plt.title('Feature Importance for Anomaly Detection')
            plt.grid(True, alpha=0.3, axis='x')
            
            # Add value labels on bars
            for bar, importance in zip(bars, importances):
                plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{importance:.3f}', ha='left', va='center')
            
            plt.tight_layout()
            importance_file = f"{self.output_dir}/feature_importance_analysis.png"
            plt.savefig(importance_file, dpi=300, bbox_inches='tight')
            plt.close()
            created_files.append(importance_file)
            
            # 3. Individual Provider Feature Profiles
            # Create detailed profiles for top 5 flagged providers
            flagged_providers = merged_df[merged_df['anomaly_flag'] == True].nlargest(5, 'risk_score')
            
            if len(flagged_providers) > 0:
                fig, axes = plt.subplots(1, len(flagged_providers), figsize=(4*len(flagged_providers), 6))
                if len(flagged_providers) == 1:
                    axes = [axes]
                
                # Calculate normal provider averages for comparison
                normal_providers = merged_df[merged_df['anomaly_flag'] == False]
                normal_averages = normal_providers[feature_cols].mean()
                
                for idx, (_, provider) in enumerate(flagged_providers.iterrows()):
                    provider_values = provider[feature_cols]
                    
                    # Create radar-like bar chart
                    y_pos = np.arange(len(feature_cols))
                    
                    # Plot provider values and normal averages
                    axes[idx].barh(y_pos, provider_values, alpha=0.7, color='red', 
                                  label=f'Provider {provider["provider_id"]}')
                    axes[idx].barh(y_pos, normal_averages, alpha=0.5, color='blue', 
                                  label='Normal Average')
                    
                    axes[idx].set_yticks(y_pos)
                    axes[idx].set_yticklabels([col.replace('_', ' ').title() for col in feature_cols])
                    axes[idx].set_xlabel('Feature Value')
                    axes[idx].set_title(f'Provider {provider["provider_id"]}\n(Risk: {provider["risk_score"]:.1f})')
                    axes[idx].legend()
                    axes[idx].grid(True, alpha=0.3, axis='x')
                
                plt.tight_layout()
                profiles_file = f"{self.output_dir}/flagged_provider_profiles.png"
                plt.savefig(profiles_file, dpi=300, bbox_inches='tight')
                plt.close()
                created_files.append(profiles_file)
            
            self.logger.info(f"Created {len(created_files)} feature contribution visualizations")
            
        except Exception as e:
            self.logger.error(f"Error creating feature contribution analysis: {str(e)}")
            
        return created_files
    
    def create_provider_behavior_patterns(self, assessments: List[ProviderRiskAssessment],
                                        features_file: str = "provider_diversion_features.csv") -> List[str]:
        """
        Create scatter plots and heatmaps showing provider feature patterns.
        Implements Requirement 5.4: Provide scatter plots and heatmaps showing provider feature patterns.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            features_file: Path to the features CSV file
            
        Returns:
            List of created visualization file paths
        """
        self.logger.info("Creating provider behavior pattern visualizations...")
        
        created_files = []
        
        try:
            # Load features and merge with assessments
            features_df = pd.read_csv(features_file)
            assessments_df = pd.DataFrame([{
                'provider_id': a.provider_id,
                'risk_score': a.risk_score,
                'model_score': a.model_score,
                'anomaly_flag': a.anomaly_flag
            } for a in assessments])
            
            merged_df = pd.merge(features_df, assessments_df, on='provider_id')
            feature_cols = [col for col in features_df.columns if col != 'provider_id']
            
            # 1. Feature Correlation Heatmap
            plt.figure(figsize=(12, 10))
            
            correlation_matrix = merged_df[feature_cols].corr()
            
            # Create mask for upper triangle
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
            
            sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', 
                       cmap='RdBu_r', center=0, square=True,
                       cbar_kws={'label': 'Correlation Coefficient'})
            plt.title('Diversion Pattern Feature Correlations')
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            
            plt.tight_layout()
            correlation_file = f"{self.output_dir}/feature_correlation_heatmap.png"
            plt.savefig(correlation_file, dpi=300, bbox_inches='tight')
            plt.close()
            created_files.append(correlation_file)
            
            # 2. Key Feature Scatter Plots
            # Select most important features for scatter plots
            important_features = ['cs_total_admins', 'late_night_ratio', 'waste_ratio', 
                                'missing_cosign_pct', 'qty_excess_ratio', 'waste_volume_total']
            
            # Filter to features that actually exist in the data
            available_features = [f for f in important_features if f in feature_cols]
            
            if len(available_features) >= 4:
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                axes = axes.flatten()
                
                # Create scatter plots for pairs of important features
                feature_pairs = [
                    (available_features[0], available_features[1]),
                    (available_features[2], available_features[3]) if len(available_features) > 3 else (available_features[0], available_features[2]),
                    (available_features[0], 'risk_score'),
                    (available_features[1], 'risk_score') if len(available_features) > 1 else (available_features[0], 'model_score')
                ]
                
                for idx, (x_feature, y_feature) in enumerate(feature_pairs[:4]):
                    if idx < len(axes):
                        normal_providers = merged_df[merged_df['anomaly_flag'] == False]
                        flagged_providers = merged_df[merged_df['anomaly_flag'] == True]
                        
                        axes[idx].scatter(normal_providers[x_feature], normal_providers[y_feature], 
                                        alpha=0.6, c='blue', label='Normal Providers', s=30)
                        axes[idx].scatter(flagged_providers[x_feature], flagged_providers[y_feature], 
                                        alpha=0.8, c='red', label='Flagged Providers', s=50, marker='^')
                        
                        axes[idx].set_xlabel(x_feature.replace('_', ' ').title())
                        axes[idx].set_ylabel(y_feature.replace('_', ' ').title())
                        axes[idx].set_title(f'{x_feature.replace("_", " ").title()} vs {y_feature.replace("_", " ").title()}')
                        axes[idx].legend()
                        axes[idx].grid(True, alpha=0.3)
                
                plt.tight_layout()
                scatter_file = f"{self.output_dir}/provider_behavior_scatter_plots.png"
                plt.savefig(scatter_file, dpi=300, bbox_inches='tight')
                plt.close()
                created_files.append(scatter_file)
            
            # 3. Feature Distribution Comparisons
            # Show distribution differences between normal and flagged providers
            n_features = min(6, len(feature_cols))  # Show top 6 features
            
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            for idx, feature in enumerate(feature_cols[:n_features]):
                normal_values = merged_df[merged_df['anomaly_flag'] == False][feature]
                flagged_values = merged_df[merged_df['anomaly_flag'] == True][feature]
                
                axes[idx].hist(normal_values, bins=20, alpha=0.7, label='Normal Providers', 
                              color='lightblue', edgecolor='blue', density=True)
                axes[idx].hist(flagged_values, bins=20, alpha=0.7, label='Flagged Providers', 
                              color='lightcoral', edgecolor='red', density=True)
                
                axes[idx].set_xlabel(feature.replace('_', ' ').title())
                axes[idx].set_ylabel('Density')
                axes[idx].set_title(f'{feature.replace("_", " ").title()} Distribution')
                axes[idx].legend()
                axes[idx].grid(True, alpha=0.3)
            
            plt.tight_layout()
            distribution_file = f"{self.output_dir}/feature_distribution_comparisons.png"
            plt.savefig(distribution_file, dpi=300, bbox_inches='tight')
            plt.close()
            created_files.append(distribution_file)
            
            self.logger.info(f"Created {len(created_files)} behavior pattern visualizations")
            
        except Exception as e:
            self.logger.error(f"Error creating behavior pattern visualizations: {str(e)}")
            
        return created_files    

    def export_final_csv(self, assessments: List[ProviderRiskAssessment],
                        output_file: str = "final_provider_risk_assessment.csv") -> str:
        """
        Export final CSV file containing provider_id, risk_score, and model_score for each provider.
        Implements Requirement 5.3: Export a final CSV file containing provider_id, risk_score, and model_score.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            output_file: Output CSV file path
            
        Returns:
            Path to the created CSV file
        """
        self.logger.info(f"Exporting final CSV with {len(assessments)} provider assessments...")
        
        try:
            # Create DataFrame from assessments
            export_data = []
            for assessment in assessments:
                export_data.append({
                    'provider_id': assessment.provider_id,
                    'risk_score': round(assessment.risk_score, 2),
                    'model_score': round(assessment.model_score, 4),
                    'anomaly_flag': assessment.anomaly_flag
                })
            
            df = pd.DataFrame(export_data)
            
            # Sort by risk score (highest first)
            df = df.sort_values('risk_score', ascending=False)
            
            # Add risk ranking
            df['risk_rank'] = range(1, len(df) + 1)
            
            # Reorder columns for final output
            df = df[['provider_id', 'risk_score', 'risk_rank', 'model_score', 'anomaly_flag']]
            
            # Export to CSV
            output_path = f"{self.output_dir}/{output_file}"
            df.to_csv(output_path, index=False)
            
            self.logger.info(f"Final CSV exported to {output_path}")
            self.logger.info(f"Total providers: {len(df)}")
            self.logger.info(f"Flagged providers: {df['anomaly_flag'].sum()}")
            self.logger.info(f"Highest risk score: {df['risk_score'].max():.2f}")
            self.logger.info(f"Lowest risk score: {df['risk_score'].min():.2f}")
            
            return output_path
            
        except Exception as e:
            self.logger.error(f"Error exporting final CSV: {str(e)}")
            raise
    
    def generate_comprehensive_report(self, assessments: List[ProviderRiskAssessment],
                                    features_file: str = "provider_diversion_features.csv",
                                    output_file: str = "diversion_detection_report.txt") -> str:
        """
        Generate a comprehensive text report summarizing the diversion detection results.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            features_file: Path to the features CSV file
            output_file: Output report file path
            
        Returns:
            Path to the created report file
        """
        self.logger.info("Generating comprehensive diversion detection report...")
        
        try:
            # Load features and merge with assessments
            features_df = pd.read_csv(features_file)
            assessments_df = pd.DataFrame([{
                'provider_id': a.provider_id,
                'risk_score': a.risk_score,
                'model_score': a.model_score,
                'anomaly_flag': a.anomaly_flag
            } for a in assessments])
            
            merged_df = pd.merge(features_df, assessments_df, on='provider_id')
            feature_cols = [col for col in features_df.columns if col != 'provider_id']
            
            # Calculate summary statistics
            total_providers = len(assessments)
            flagged_providers = sum(1 for a in assessments if a.anomaly_flag)
            flagged_percentage = (flagged_providers / total_providers) * 100
            
            risk_scores = [a.risk_score for a in assessments]
            avg_risk_score = np.mean(risk_scores)
            max_risk_score = max(risk_scores)
            min_risk_score = min(risk_scores)
            
            # Get top risk providers
            top_10_providers = merged_df.nlargest(10, 'risk_score')
            
            # Calculate feature statistics for flagged vs normal providers
            flagged_df = merged_df[merged_df['anomaly_flag'] == True]
            normal_df = merged_df[merged_df['anomaly_flag'] == False]
            
            output_path = f"{self.output_dir}/{output_file}"
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write("DIVERSION PATTERN DETECTION ANALYSIS REPORT\n")
                f.write("=" * 60 + "\n\n")
                
                # Executive Summary
                f.write("EXECUTIVE SUMMARY\n")
                f.write("-" * 17 + "\n")
                f.write(f"Total Providers Analyzed: {total_providers}\n")
                f.write(f"Providers Flagged for Review: {flagged_providers} ({flagged_percentage:.1f}%)\n")
                f.write(f"Average Risk Score: {avg_risk_score:.2f}\n")
                f.write(f"Risk Score Range: {min_risk_score:.2f} - {max_risk_score:.2f}\n\n")
                
                # Top Risk Providers
                f.write("TOP 10 HIGHEST RISK PROVIDERS\n")
                f.write("-" * 30 + "\n")
                f.write("Rank | Provider ID | Risk Score | Flagged | Key Concerns\n")
                f.write("-" * 65 + "\n")
                
                for idx, (_, provider) in enumerate(top_10_providers.iterrows()):
                    # Identify key concerning features
                    concerns = []
                    if provider.get('cs_total_admins', 0) > normal_df['cs_total_admins'].mean() + 2*normal_df['cs_total_admins'].std():
                        concerns.append("High CS usage")
                    if provider.get('late_night_ratio', 0) > 0.3:
                        concerns.append("Late-night activity")
                    if provider.get('waste_ratio', 0) > 0.5:
                        concerns.append("High waste ratio")
                    if provider.get('missing_cosign_pct', 0) > 0.2:
                        concerns.append("Missing co-signatures")
                    
                    concern_text = ", ".join(concerns[:3]) if concerns else "Multiple factors"
                    
                    f.write(f"{idx+1:4d} | {provider['provider_id']:11d} | {provider['risk_score']:10.2f} | "
                           f"{'Yes' if provider['anomaly_flag'] else 'No':7s} | {concern_text}\n")
                
                f.write("\n")
                
                # Feature Analysis
                f.write("DIVERSION PATTERN FEATURE ANALYSIS\n")
                f.write("-" * 35 + "\n")
                
                if len(flagged_df) > 0 and len(normal_df) > 0:
                    f.write("Average Feature Values (Flagged vs Normal Providers):\n\n")
                    f.write(f"{'Feature':<25} {'Flagged':<12} {'Normal':<12} {'Difference':<12}\n")
                    f.write("-" * 65 + "\n")
                    
                    for feature in feature_cols:
                        flagged_avg = flagged_df[feature].mean()
                        normal_avg = normal_df[feature].mean()
                        difference = flagged_avg - normal_avg
                        
                        f.write(f"{feature.replace('_', ' ').title():<25} {flagged_avg:<12.3f} "
                               f"{normal_avg:<12.3f} {difference:<12.3f}\n")
                
                f.write("\n")
                
                # Risk Categories
                f.write("RISK CATEGORY BREAKDOWN\n")
                f.write("-" * 23 + "\n")
                
                high_risk = len([a for a in assessments if a.risk_score >= 80])
                medium_risk = len([a for a in assessments if 50 <= a.risk_score < 80])
                low_risk = len([a for a in assessments if a.risk_score < 50])
                
                f.write(f"High Risk (>=80):     {high_risk:4d} providers ({high_risk/total_providers*100:.1f}%)\n")
                f.write(f"Medium Risk (50-79): {medium_risk:4d} providers ({medium_risk/total_providers*100:.1f}%)\n")
                f.write(f"Low Risk (<50):      {low_risk:4d} providers ({low_risk/total_providers*100:.1f}%)\n\n")
                
                # Recommendations
                f.write("RECOMMENDATIONS\n")
                f.write("-" * 15 + "\n")
                f.write("1. Immediate Review: Focus on providers with risk scores >=80\n")
                f.write("2. Secondary Review: Investigate providers with risk scores 60-79\n")
                f.write("3. Pattern Analysis: Review common features among flagged providers\n")
                f.write("4. Trend Monitoring: Establish ongoing monitoring for identified patterns\n")
                f.write("5. Process Improvement: Address systemic issues identified in the analysis\n\n")
                
                # Technical Details
                f.write("TECHNICAL DETAILS\n")
                f.write("-" * 17 + "\n")
                f.write("Model: Isolation Forest Anomaly Detection\n")
                f.write("Features: 12 diversion pattern indicators\n")
                f.write("Normalization: StandardScaler (z-score)\n")
                f.write("Risk Scoring: Normalized 0-100 scale\n")
                f.write(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            
            self.logger.info(f"Comprehensive report generated: {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Error generating comprehensive report: {str(e)}")
            raise
    
    def create_all_visualizations(self, assessments: List[ProviderRiskAssessment],
                                features_file: str = "provider_diversion_features.csv") -> Dict[str, List[str]]:
        """
        Create all visualization outputs for the diversion detection system.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            features_file: Path to the features CSV file
            
        Returns:
            Dictionary mapping visualization types to lists of created file paths
        """
        self.logger.info("Creating all visualization outputs...")
        
        all_files = {}
        
        try:
            # 1. Anomaly detection plots
            all_files['anomaly_plots'] = self.create_anomaly_detection_plots(assessments, features_file)
            
            # 2. Feature contribution analysis
            all_files['feature_analysis'] = self.create_feature_contribution_analysis(assessments, features_file)
            
            # 3. Provider behavior patterns
            all_files['behavior_patterns'] = self.create_provider_behavior_patterns(assessments, features_file)
            
            # 4. Export final CSV
            csv_file = self.export_final_csv(assessments)
            all_files['csv_export'] = [csv_file]
            
            # 5. Generate comprehensive report
            report_file = self.generate_comprehensive_report(assessments, features_file)
            all_files['report'] = [report_file]
            
            # Summary
            total_files = sum(len(files) for files in all_files.values())
            self.logger.info(f"Successfully created {total_files} output files")
            
            for category, files in all_files.items():
                self.logger.info(f"  {category}: {len(files)} files")
            
        except Exception as e:
            self.logger.error(f"Error creating visualizations: {str(e)}")
            raise
        
        return all_files


if __name__ == "__main__":
    # Test the visualization system
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    print("Visualization System - Test Mode")
    print("This system creates comprehensive visualizations for diversion detection results")
    print("Outputs include: anomaly plots, feature analysis, behavior patterns, CSV export, and reports")