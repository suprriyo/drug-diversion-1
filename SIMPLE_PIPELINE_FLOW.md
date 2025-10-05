# Simple Pipeline Flow - Start Here!

## 🎯 **The Confusion Solved**

You have multiple Python files, but here's the **simple truth**:

---

## 📋 **TWO MAIN PIPELINES TO UNDERSTAND**

### **🟢 Pipeline 1: `run_anomaly_detection.py` (SIMPLE)**
**Purpose:** Core anomaly detection only  
**Best for:** Understanding the basic concept  
**Output:** `provider_diversion_risk_scores.csv` ✅ (11 features - CORRECT)

```
Raw CSV Files → Feature Engineering → Preprocessing → Isolation Forest → Risk Scores
     ↓                ↓                   ↓              ↓               ↓
Healthcare Data → 12 Patterns → Scaled Features → ML Model → CSV Results
```

### **🔵 Pipeline 2: `diversion_detection_pipeline.py` (COMPLETE)**
**Purpose:** Full production system  
**Best for:** Showing complete capabilities  
**Output:** `final_provider_risk_assessment.csv` ❌ (13 features - has injection flags)

```
Raw CSV Files → Feature Engineering → Preprocessing → Isolation Forest → Evaluation → Visualization → Reports
     ↓                ↓                   ↓              ↓               ↓            ↓             ↓
Healthcare Data → 12 Patterns → Scaled Features → ML Model → Metrics → Charts → Final Results
```

---

## 🎯 **WHICH ONE TO USE?**

### **For Your Senior Presentation:**
**Use Pipeline 1** (`run_anomaly_detection.py`) because:
- ✅ Simpler to explain
- ✅ Uses correct 11 features (no data leakage)
- ✅ Shows core ML workflow clearly
- ✅ Generates legitimate results

### **For Production Deployment:**
**Fix Pipeline 2** to exclude injection flags, then use it for:
- Complete evaluation system
- Comprehensive visualizations
- Detailed reporting

---

## 🚀 **STEP-BY-STEP WALKTHROUGH**

### **Step 1: Run the Simple Pipeline**
```bash
python run_anomaly_detection.py
```

**What happens:**
1. Loads healthcare CSV files
2. Computes 12 diversion pattern features per provider
3. Scales features using StandardScaler
4. Trains Isolation Forest model
5. Generates risk scores (0-100) for each provider
6. Exports `provider_diversion_risk_scores.csv`

### **Step 2: Examine the Results**
```bash
# Look at the output
head provider_diversion_risk_scores.csv
```

**You'll see:**
```csv
provider_id,risk_score,model_score,anomaly_flag
10372,100.0,-0.7046,True
10123,88.94,-0.6645,True
10338,87.23,-0.6583,True
```

### **Step 3: Understand What Each Column Means**
- `provider_id`: Healthcare provider identifier
- `risk_score`: 0-100 risk score (higher = more suspicious)
- `model_score`: Raw Isolation Forest anomaly score
- `anomaly_flag`: True if flagged as anomaly, False if normal

---

## 📊 **THE 12 DIVERSION PATTERNS (Core Features)**

| # | Feature Name | What It Detects |
|---|--------------|-----------------|
| 1 | `cs_total_admins` | High controlled substance usage |
| 2 | `late_night_ratio` | Working unusual hours (10PM-6AM) |
| 3 | `cancelled_admin_pct` | Administering cancelled medications |
| 4 | `waste_ratio` | Excessive medication waste |
| 5 | `dose_escalation_pct` | Frequently increasing doses |
| 6 | `missing_cosign_pct` | Missing required co-signatures |
| 7 | `adc_only_pull_pct` | Pulling meds without administering |
| 8 | `pain_not_decreased_pct` | Pain meds not improving pain scores |
| 9 | `qty_excess_ratio` | Pulling more than needed |
| 10 | `delay_mean` | Delays between order and administration |
| 11 | `post_discharge_pull_pct` | Pulling meds after patient discharge |
| 12 | `waste_volume_total` | Total volume of wasted medications |

---

## 🎯 **FOR YOUR SENIOR PRESENTATION**

### **Slide 1: The Problem**
"Healthcare providers are diverting controlled substances. Manual detection is slow and incomplete."

### **Slide 2: Our Solution**
"Automated system using 12 behavioral patterns + machine learning to identify suspicious providers."

### **Slide 3: The Workflow**
```
Healthcare Data → 12 Behavioral Features → Isolation Forest → Risk Scores → Investigation Priorities
```

### **Slide 4: The Results**
"Risk scores from 0-100 for each provider. High scores = investigate first."

### **Slide 5: The Implementation**
"Modular Python system. Core pipeline in `run_anomaly_detection.py`. Production ready."

---

## 🚨 **CRITICAL POINTS**

### **✅ DO Use:**
- `provider_diversion_risk_scores.csv` (11 legitimate features)
- `run_anomaly_detection.py` pipeline
- Behavioral features only (no injection flags)

### **❌ DON'T Use:**
- `final_provider_risk_assessment.csv` (has injection flags)
- Any results that include `injected_*` features
- The 13-feature model (it's cheating!)

---

## 🎯 **BOTTOM LINE**

**Focus on `run_anomaly_detection.py`** - it's the clean, correct implementation that:
- Uses legitimate behavioral features only
- Shows the core ML workflow clearly
- Generates unbiased results
- Is easy to explain to your senior

**Everything else is either supporting code or contaminated with ground truth flags.**