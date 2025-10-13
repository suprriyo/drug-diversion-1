
import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set
import os

logger = logging.getLogger(__name__)


class DataLoader:    # I design to load,validate and manage multiple healthcare data sources
    
    
    def __init__(self, data_directory: str = "output"):
        
        self.data_directory = Path(data_directory)   # turns plain string like "output" into a Path object which makes file operations easier
        self.data_files = {
            
            'adc_transactions': 'adc_transactions_cleaned.parquet',
            'med_admin': 'med_admin.parquet',
            'personnel': 'personnel.parquet',
            'formulary': 'formulary.parquet',
            'encounters': 'encounters.parquet',
            'pain_doc': 'pain_doc.parquet',
            'med_catalog': 'med_catalog.parquet',
            'med_dispense': 'med_dispense.parquet',
            'patients': 'patients.parquet',
            'locations': 'locations.parquet',
            
            'allergies': 'allergies.parquet',
            'diagnosis': 'diagnosis.parquet',
            'encounter_history': 'encounter_history.parquet',
            'height_weight': 'height_weight.parquet',
            'immunizations': 'immunizations.parquet',
            'iv_infusion_injected': 'iv_infusion_injected.parquet',
            'mar_injected_cleaned': 'MAR_injected_cleaned.parquet',
            'med_admin_event_injected': 'med_admin_event_injected.parquet',
            'med_catalog_synonym': 'med_catalog_synonym.parquet',
            'med_order_acute': 'med_order_acute.parquet',
            'med_order_ingredients': 'med_order_ingredients.parquet',
            'med_order_rx': 'med_order_rx.parquet',
            'order_comments': 'order_comments.parquet',
            'problems': 'problems.parquet',
            'vital_signs': 'vital_signs.parquet',
            
           
        }
        self.loaded_data: Dict[str, pd.DataFrame] = {}
        
    def load_data(self) -> Dict[str, pd.DataFrame]:  # fucntion 1
        
        logger.info(f"Loading data from directory: {self.data_directory}")
        
        for data_name, filename in self.data_files.items():
            file_path = self.data_directory / filename
            
            if not file_path.exists():
                raise FileNotFoundError(f"Required data file not found: {file_path}")
            
            try:
                df = pd.read_parquet(file_path)
                
                if df.empty:
                    raise ValueError(f"Data file {filename} is empty")
                
                self.loaded_data[data_name] = df
                logger.info(f"Loaded {data_name}: {len(df)} rows, {len(df.columns)} columns")
                
            except Exception as e:
                logger.error(f"Error loading {filename}: {str(e)}")
                raise
        
        logger.info(f"Successfully loaded {len(self.loaded_data)} data sources")
        return self.loaded_data
    
    def validate_data(self) -> bool:    # function 2
        
        if not self.loaded_data:
            raise ValueError("No data loaded. Call load_data() first.")
        
        
        required_columns = {
            'adc_transactions': ['person_id', 'catalog_cd', 'xact_dati'],
            'med_admin': ['admin_prsnl_id', 'catalog_cd', 'administration_dt_tm'],
            'personnel': ['personnel_id', 'position'],
            'formulary': ['catalog_cd', 'legal_status']
        }
        
        for data_name, columns in required_columns.items():
            if data_name not in self.loaded_data:
                continue
                
            df = self.loaded_data[data_name]
            missing_columns = [col for col in columns if col not in df.columns]
            
            if missing_columns:
                raise ValueError(f"{data_name} missing required columns: {missing_columns}")
        
        
        min_rows = {
            'adc_transactions': 100,
            'med_admin': 100,
            'personnel': 10,
            'formulary': 50
        }
        
        for data_name, min_count in min_rows.items():
            if data_name in self.loaded_data:
                df = self.loaded_data[data_name]
                if len(df) < min_count:
                    logger.warning(f"{data_name} has only {len(df)} rows, minimum {min_count} recommended")
        
        logger.info("Data validation completed successfully")
        return True
    
    def get_controlled_substances(self) -> Set[str]:   # function 3
        
        if 'formulary' not in self.loaded_data:
            raise ValueError("Formulary data not loaded. Call load_data() first.")
        
        formulary_df = self.loaded_data['formulary']
        
        if 'legal_status' not in formulary_df.columns:
            raise ValueError("Formulary missing 'legal_status' column")
        
        if 'catalog_cd' not in formulary_df.columns:
            raise ValueError("Formulary missing 'catalog_cd' column")
        
       
        controlled_substances = set()
        
        for _, row in formulary_df.iterrows():
            legal_status = str(row['legal_status']).strip()
            
            
            if legal_status.startswith('Schedule'):
                controlled_substances.add(row['catalog_cd'])
        
        logger.info(f"Identified {len(controlled_substances)} controlled substance catalog codes")
        return controlled_substances
    
    def get_data(self, data_name: str) -> pd.DataFrame:      # function 4
        
        if data_name not in self.loaded_data:
            available = list(self.loaded_data.keys())
            raise KeyError(f"Dataset '{data_name}' not found. Available: {available}")
        
        return self.loaded_data[data_name]
    
    def get_available_datasets(self) -> List[str]:  # function 5
       
        return list(self.loaded_data.keys())



if __name__ == "__main__":
    
    print("=" * 5)
    print(" DATA LOADER - STANDALONE TEST")
    print("=" * 5)
    
    try:
        
        print("1. Creating DataLoader object...")
        data_loader = DataLoader("output")    # object created of DataLoader class
        print(" DataLoader created successfully")
        
        
        print("\n2. Loading healthcare data...")
        data = data_loader.load_data()
        
        print(f"\n   Successfully loaded {len(data)} data tables:")
        for table_name, df in data.items():
            print(f"     - {table_name}: {len(df):,} rows × {len(df.columns)} columns")
        
        
        print("\n3. Validating data quality...")
        data_loader.validate_data()
        print(" Data validation passed")
        
        
        print("\n4. Identifying controlled substances...")
        controlled_substances = data_loader.get_controlled_substances()
        print(f"   ✓ Found {len(controlled_substances)} controlled substances")
        
        
        cs_list = list(controlled_substances)[:5]
        print(f"   Examples: {cs_list}")
        
        
        print(f"\n" + "=" * 60)
        print(" SAMPLE DATA FROM EACH TABLE")
        print("=" * 60)
        
        for table_name, df in data.items():
            print(f"\n {table_name.upper()} (showing first 3 rows):")
            print("-" * 40)
            
            
            sample_cols = df.columns[:5].tolist()  
            sample_data = df[sample_cols].head(3)
            
            print(sample_data.to_string(index=False))
            
            if len(df.columns) > 5:
                print(f"   ... and {len(df.columns) - 5} more columns")
        
        
        print(f"\n" + "=" * 60)
        print(" DATA SUMMARY STATISTICS")
        print("=" * 60)
        
        total_records = sum(len(df) for df in data.values())
        print(f"\nOverall Statistics:")
        print(f"  Total data tables: {len(data)}")
        print(f"  Total records across all tables: {total_records:,}")
        print(f"  Controlled substances identified: {len(controlled_substances)}")
        
        
        key_tables = ['personnel', 'med_admin', 'adc_transactions']
        print(f"\nKey Tables Analysis:")
        
        for table in key_tables:
            if table in data:
                df = data[table]
                print(f"  {table}:")
                print(f"    - Records: {len(df):,}")
                print(f"    - Columns: {len(df.columns)}")
                
                
                if table == 'personnel' and 'personnel_id' in df.columns:
                    print(f"    - Unique providers: {df['personnel_id'].nunique():,}")
                elif table == 'med_admin' and 'admin_prsnl_id' in df.columns:
                    print(f"    - Unique providers: {df['admin_prsnl_id'].nunique():,}")
                elif table == 'adc_transactions' and 'user_id' in df.columns:
                    print(f"    - Unique users: {df['user_id'].nunique():,}")
        
        
        print(f"\n" + "=" * 60)
        print(" TESTING INDIVIDUAL METHODS")
        print("=" * 60)
        
        
        print(f"\n Testing get_data() method:")
        try:
            personnel_data = data_loader.get_data('personnel')
            print(f"    Retrieved personnel data: {len(personnel_data)} records")
        except Exception as e:
            print(f"   Error: {e}")
        
        
        print(f"\nTesting get_available_datasets() method:")
        available = data_loader.get_available_datasets()
        print(f"   Available datasets: {available}")
        
        
        print(f"\n Testing error handling:")
        try:
            data_loader.get_data('nonexistent_table')
        except KeyError as e:
            print(f"   ✓ Correctly caught error for invalid table: {e}")
        
        
        print(f"\n" + "=" * 60)
        print(" PROVIDER ID ANALYSIS")
        print("=" * 60)
        
        print(f"\nProvider ID Ranges in Each Table:")
        
        
        if 'personnel' in data:
            personnel_ids = data['personnel']['personnel_id']
            print(f"  Personnel table (personnel_id):")
            print(f"    - Range: {personnel_ids.min()} to {personnel_ids.max()}")
            print(f"    - Count: {len(personnel_ids)} unique IDs")
        
        
        if 'med_admin' in data:
            admin_ids = data['med_admin']['admin_prsnl_id']
            print(f"  Med Admin table (admin_prsnl_id):")
            print(f"    - Range: {admin_ids.min()} to {admin_ids.max()}")
            print(f"    - Count: {admin_ids.nunique()} unique IDs")
        
        
        if 'adc_transactions' in data:
            if 'user_id' in data['adc_transactions'].columns:
                user_ids = data['adc_transactions']['user_id']
                print(f"  ADC Transactions (user_id):")
                print(f"    - Range: {user_ids.min()} to {user_ids.max()}")
                print(f"    - Count: {user_ids.nunique()} unique IDs")
        
        
        print(f"\n" + "=" * 60)
        print(" DATA LOADER TEST COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        
        print(f"   DataLoader can load {len(data)} healthcare data tables")
        print(f"   Total of {total_records:,} healthcare records available")
        print(f"  {len(controlled_substances)} controlled substances identified")
        print(f"   Data validation passed - ready for analysis")
        
       
        
    except Exception as e:
        print(f" Error during data loading test: {str(e)}")
        import traceback
        traceback.print_exc()