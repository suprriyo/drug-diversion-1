# System Architecture Summary

## High-Level Data Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           HEALTHCARE DATA SOURCES                           │
├─────────────────┬─────────────────┬─────────────────┬─────────────────────┤
│ ADC Transactions│ Med Admin Events│ Order Records   │ Pain Documentation  │
│ • Pull events   │ • Administrations│ • Orders        │ • Pain scores       │
│ • Waste records │ • Dosages       │ • Cancellations │ • Timestamps        │
│ • Timestamps    │ • Providers     │ • Providers     │ • Providers         │
└─────────────────┴─────────────────┴─────────────────┴─────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            MODULE 1: DATA LOADER                            │
│                                                                             │
│  HealthcareDataLoader                    ProviderAggregator                 │
│  ├─ load_healthcare_data()              ├─ aggregate_adc_transactions()     │
│  ├─ validate_required_columns()         ├─ aggregate_med_admin()            │
│  └─ load_csv_files()                    └─ combine_provider_data()          │
│                                                                             │
│  Output: Dictionary of DataFrames {dataset_name: DataFrame}                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        MODULE 2: FEATURE ENGINEERING                       │
│                                                                             │
│  DiversionFeatureEngineer                                                   │
│  ├─ compute_provider_features()     ┌─ 12 DIVERSION PATTERNS ─────────────┐ │
│  ├─ _compute_feature_1_cs_admins()  │ 1. Controlled Substance Usage       │ │
│  ├─ _compute_feature_2_late_night() │ 2. Late Night Activity (10PM-6AM)   │ │
│  ├─ _compute_feature_3_cancelled()  │ 3. Cancelled Order Administrations  │ │
│  ├─ _compute_feature_4_waste()      │ 4. Waste Patterns                   │ │
│  ├─ _compute_feature_5_escalation() │ 5. Dose Escalation Frequency        │ │
│  ├─ _compute_feature_6_cosign()     │ 6. Missing Co-signatures            │ │
│  ├─ _compute_feature_7_adc_only()   │ 7. ADC-Only Pulls                   │ │
│  ├─ _compute_feature_8_pain()       │ 8. Pain Score Non-improvement       │ │
│  ├─ _compute_feature_9_excess()     │ 9. Quantity Excess                  │ │
│  ├─ _compute_feature_10_delay()     │ 10. Administration Delays           │ │
│  ├─ _compute_feature_11_discharge() │ 11. Post-discharge Pulls            │ │
│  └─ _compute_feature_12_volume()    │ 12. Total Waste Volume              │ │
│                                     └─────────────────────────────────────┘ │
│  Output: DataFrame [provider_id, feature_1, feature_2, ..., feature_12]     │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         MODULE 3: DATA PREPROCESSOR                        │
│                                                                             │
│  DataPreprocessor                                                           │
│  ├─ handle_missing_values()        ┌─ PREPROCESSING STEPS ──────────────┐   │
│  ├─ encode_categorical_features()  │ • Fill missing values strategically │   │
│  ├─ validate_features()            │ • Remove constant features          │   │
│  ├─ remove_constant_features()     │ • StandardScaler normalization     │   │
│  └─ scale_features()               │ • Validation and quality checks     │   │
│                                    └─────────────────────────────────────┘   │
│  Output: {scaled_features: ndarray, scaler: StandardScaler, ...}            │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        MODULE 4: ANOMALY DETECTOR                          │
│                                                                             │
│  DiversionDetector                                                          │
│  ├─ fit_isolation_forest()         ┌─ ISOLATION FOREST ──────────────────┐  │
│  ├─ predict_anomalies()            │ • Contamination rate: 10%           │  │
│  ├─ calculate_risk_scores()        │ • 100 isolation trees               │  │
│  ├─ detect_provider_anomalies()    │ • Random sampling for efficiency    │  │
│  └─ get_feature_importance()       │ • Anomaly score → Risk score 0-100  │  │
│                                    └──────────────────────────────────────┘  │
│  Output: List[ProviderRiskAssessment(provider_id, risk_score, anomaly_flag)]│
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
┌─────────────────────┐ ┌─────────────────────┐ ┌─────────────────────┐
│    MODULE 5A:       │ │    MODULE 5B:       │ │     MODULE 6:       │
│ SUPERVISED EVAL     │ │ UNSUPERVISED EVAL   │ │   VISUALIZATION     │
│                     │ │                     │ │                     │
│ DiversionEvaluation │ │ UnsupervisedEval    │ │ VisualizationSystem │
│ System              │ │ System              │ │                     │
│ ├─ load_ground_truth│ │ ├─ silhouette_score │ │ ├─ anomaly_plots()  │
│ ├─ evaluate_perf()  │ │ ├─ separation_score │ │ ├─ feature_heatmaps│
│ ├─ confusion_matrix │ │ ├─ stability_score  │ │ ├─ behavior_patterns│
│ └─ classification   │ │ └─ cluster_quality  │ │ └─ export_final_csv │
│    _report()        │ │                     │ │                     │
│                     │ │ Uses: No labels     │ │ Creates: 8+ plots   │
│ Uses: Injected      │ │ Metrics: Clustering │ │ Exports: CSV files  │
│ labels as ground    │ │ quality, feature    │ │ Reports: Text       │
│ truth for validation│ │ importance, score   │ │ summaries           │
│                     │ │ distributions       │ │                     │
└─────────────────────┘ └─────────────────────┘ └─────────────────────┘
                    │               │               │
                    └───────────────┼───────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         MODULE 7: MAIN PIPELINE                            │
│                                                                             │
│  DiversionDetectionPipeline                                                 │
│  ├─ run_complete_pipeline()        ┌─ ORCHESTRATION ─────────────────────┐  │
│  ├─ load_data()                    │ 1. Load and validate data           │  │
│  ├─ engineer_features()            │ 2. Engineer 12 diversion features   │  │
│  ├─ preprocess_features()          │ 3. Preprocess and scale features    │  │
│  ├─ detect_anomalies()             │ 4. Train Isolation Forest model     │  │
│  ├─ evaluate_performance()         │ 5. Evaluate with/without labels     │  │
│  ├─ generate_visualizations()      │ 6. Generate comprehensive visuals   │  │
│  └─ export_results()               │ 7. Export all results and reports   │  │
│                                    └─────────────────────────────────────┘  │
│  Manages: Logging, Error Handling, Configuration, File Management          │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              FINAL OUTPUTS                                  │
├─────────────────┬─────────────────┬─────────────────┬─────────────────────┤
│ Risk Assessment │ Visualizations  │ Evaluation      │ Model Artifacts     │
│ • CSV with      │ • Distribution  │ • Performance   │ • Trained model     │
│   risk scores   │   plots         │   metrics       │ • Feature scaler    │
│ • Feature       │ • Heatmaps      │ • Confusion     │ • Configuration     │
│   contributions │ • Scatter plots │   matrix        │ • Logs              │
│ • Rankings      │ • Correlations  │ • Reports       │                     │
└─────────────────┴─────────────────┴─────────────────┴─────────────────────┘
```

## Key Design Principles

### 1. Separation of Concerns
- **Data Layer:** Loading and validation (Module 1)
- **Feature Layer:** Domain-specific feature engineering (Module 2)  
- **Processing Layer:** ML preprocessing (Module 3)
- **Model Layer:** Anomaly detection (Module 4)
- **Evaluation Layer:** Performance assessment (Modules 5A/5B)
- **Presentation Layer:** Visualization and reporting (Module 6)
- **Orchestration Layer:** End-to-end workflow (Module 7)

### 2. Dependency Flow
```
Data → Features → Preprocessing → Model → Evaluation → Visualization
  ↓                                ↓         ↓           ↓
Validation                    Risk Scores  Metrics    Reports
```

### 3. Interface Design
Each module has clean input/output interfaces:
- **Input:** Well-defined data structures (DataFrames, arrays, objects)
- **Output:** Standardized formats for next module
- **Configuration:** Parameterized for flexibility
- **Error Handling:** Graceful failure with informative messages

### 4. Testing Strategy
```
Unit Tests → Integration Tests → End-to-End Tests → Performance Tests
     ↓              ↓                ↓                    ↓
Individual      Module          Complete           Scalability
Functions      Interactions     Pipeline           Benchmarks
```

## Technology Stack

- **Core:** Python 3.8+
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (Isolation Forest)
- **Visualization:** Matplotlib, Seaborn
- **Testing:** unittest, pytest
- **Logging:** Python logging module
- **Persistence:** Pickle (models), CSV (data)

## Scalability Considerations

- **Memory:** Chunked processing for large datasets
- **Performance:** Vectorized operations, efficient algorithms
- **Storage:** Compressed model serialization
- **Deployment:** Modular design allows distributed processing