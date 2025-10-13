
import sys
import os
from pathlib import Path

def main():
    
    
    print("=" * 60)
    print("🏥 DRUG DIVERSION DETECTION SYSTEM")
    print("=" * 60)
    print()
    print("Choose an option:")
    print("1. Run Standard Detection Pipeline")
    print("2. Run High-Sensitivity Detection (Minimize False Negatives)")
    print("3. Run Versioned Detection (Track & Compare Results)")
    print("4. Version Dashboard (View/Compare Previous Runs)")
    print("5. Test Isolation Forest Model Only")
    print("6. View Latest Results")
    print("7. Clean Up Generated Files")
    print("0. Exit")
    print()
    
    try:
        choice = input("Enter your choice (0-7): ").strip()
        
        if choice == "1":
            print("\n Running Standard Detection Pipeline...")
            os.system("python examples/run_drug_diversion_detection.py")
            
        elif choice == "2":
            print("\n Running High-Sensitivity Detection...")
            os.system("python examples/run_high_sensitivity_detection.py")
            
        elif choice == "3":
            print("\n Running Versioned Detection...")
            os.system("python examples/run_versioned_detection.py")
            
        elif choice == "4":
            print("\n Opening Version Dashboard...")
            os.system("python examples/version_dashboard.py")
            
        elif choice == "5":
            print("\n Testing Isolation Forest Model...")
            os.system("python drug_diversion_detection/models/isolation_forest.py")
            
        elif choice == "6":
            print("\n Viewing Latest Results...")
            view_latest_results()
            
        elif choice == "7":
            print("\n🧹 Cleaning Up...")
            cleanup_files()
            
        elif choice == "0":
            print("\n Goodbye!")
            sys.exit(0)
            
        else:
            print("\n Invalid choice. Please try again.")
            main()
            
    except KeyboardInterrupt:
        print("\n\n Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n Error: {e}")
        sys.exit(1)


def view_latest_results():
    """View the latest results files."""
    
    results_dir = Path("results")
    output_dir = Path("output")
    
  
    csv_files = list(results_dir.glob("*.csv")) if results_dir.exists() else []
    output_csv_files = list(output_dir.glob("*provider_risk_scores.csv")) if output_dir.exists() else []
    
    all_csv_files = csv_files + output_csv_files
    
    if not all_csv_files:
        print("No results found. Run the detection pipeline first.")
        return
    

    latest_file = max(all_csv_files, key=lambda f: f.stat().st_mtime)
    
    print(f" Latest results file: {latest_file}")
    print("\nTop 10 highest risk providers:")
    
    try:
        import pandas as pd
        df = pd.read_csv(latest_file)
        
        if 'combined_risk_score' in df.columns:
            top_10 = df.nlargest(10, 'combined_risk_score')
            print(top_10[['provider_id', 'combined_risk_score', 'risk_level']].to_string(index=False))
        else:
            print(df.head(10).to_string(index=False))
            
    except Exception as e:
        print(f"Error reading results: {e}")


def cleanup_files():
    """Clean up temporary and generated files."""
    
    import shutil
    
    cleanup_patterns = [
        "*.csv",
        "*.joblib", 
        "temp/*",
        "__pycache__",
        "*.pyc"
    ]
    
    print("Cleaning up generated files...")
    
  
    for csv_file in Path(".").glob("*.csv"):
        if csv_file.name not in ["requirements.txt"]: 
            dest = Path("results") / csv_file.name
            csv_file.rename(dest)
            print(f"Moved {csv_file} to results/")
    
   
    Path("models").mkdir(exist_ok=True)
    for model_file in Path(".").glob("*.joblib"):
        dest = Path("models") / model_file.name
        model_file.rename(dest)
        print(f"Moved {model_file} to models/")
    
    
    for pycache in Path(".").rglob("__pycache__"):
        if pycache.is_dir():
            shutil.rmtree(pycache)
            print(f"Removed {pycache}")
    
    print(" Cleanup completed!")


if __name__ == "__main__":
    main()