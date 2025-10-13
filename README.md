# 🏥 Drug Diversion Detection System

An advanced healthcare analytics system that detects potential drug diversion activities using machine learning and behavioral pattern analysis.

## 🚀 Quick Start

### Simple Execution
```bash
python main.py
```

### Direct Pipeline Execution
```bash
# Standard detection
python examples/run_drug_diversion_detection.py

# High-sensitivity (minimize false negatives)  
python examples/run_high_sensitivity_detection.py
```

## 📊 Key Results

The system identifies:
- **High-risk providers** requiring immediate investigation
- **Medium-risk providers** for secondary review
- **Detailed explanations** for each risk assessment  
- **Pattern-specific breakdowns** showing suspicious behaviors

Results are automatically saved to the `results/` directory.

## Project Structure

```
drug_diversion_detection/
├── __init__.py                 # Package initialization
├── config.py                   # Configuration settings
├── data/
│   ├── __init__.py
│   └── loader.py              # DataLoader class for loading parquet files
├── patterns/
│   └── __init__.py            # Pattern detection modules (future)
├── models/
│   └── __init__.py            # ML models (future)
└── scoring/
    └── __init__.py            # Risk scoring and export (future)
```

## Getting Started

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Test the data loader:
```bash
python test_data_loader.py
```

## Data Requirements

The system expects parquet files in the `output/` directory:
- `adc_transactions_cleaned.parquet` - ADC transaction data
- `med_admin.parquet` - Medication administration records
- `personnel.parquet` - Healthcare personnel information
- `formulary.parquet` - Medication formulary with controlled substance schedules
- Additional supporting data files

## Usage

```python
from drug_diversion_detection.data.loader import DataLoader

# Initialize and load data
loader = DataLoader(data_directory="output")
data = loader.load_data()

# Validate data quality
loader.validate_data()

# Get controlled substances
controlled_substances = loader.get_controlled_substances()
```