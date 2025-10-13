"""
Model Version Dashboard

Interactive dashboard for viewing, comparing, and analyzing
different versions of model results.
"""

import pandas as pd
import sys
import os

# Add the project directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drug_diversion_detection.versioning import ModelVersionManager


def show_version_dashboard():
    """Interactive dashboard for version management."""
    
    manager = ModelVersionManager()
    
    while True:
        print("\n" + "=" * 60)
        print("📊 MODEL VERSION DASHBOARD")
        print("=" * 60)
        
        print("1. List All Versions")
        print("2. Compare Versions")
        print("3. View Version Details")
        print("4. Show Version Trends")
        print("5. Filter by Tags")
        print("6. Delete Version")
        print("0. Exit")
        
        choice = input("\nEnter your choice (0-6): ").strip()
        
        if choice == "1":
            list_all_versions(manager)
            
        elif choice == "2":
            compare_versions_interactive(manager)
            
        elif choice == "3":
            view_version_details(manager)
            
        elif choice == "4":
            show_version_trends(manager)
            
        elif choice == "5":
            filter_by_tags(manager)
            
        elif choice == "6":
            delete_version_interactive(manager)
            
        elif choice == "0":
            print("👋 Goodbye!")
            break
            
        else:
            print("❌ Invalid choice. Please try again.")


def list_all_versions(manager: ModelVersionManager):
    """List all versions with summary information."""
    
    print("\n📋 ALL MODEL VERSIONS")
    print("-" * 40)
    
    versions = manager.list_versions()
    
    if versions.empty:
        print("No versions found. Run the detection pipeline first.")
        return
    
    print(f"Found {len(versions)} versions:\n")
    
    # Display with better formatting
    for _, version in versions.iterrows():
        print(f"🔹 {version['version_id']}")
        print(f"   📅 {version['timestamp']}")
        print(f"   📝 {version['description']}")
        print(f"   🏷️  {version['tags']}")
        print(f"   👥 {version['providers']} providers, {version['high_risk']} high-risk")
        print()


def compare_versions_interactive(manager: ModelVersionManager):
    """Interactive version comparison."""
    
    print("\n🔍 COMPARE VERSIONS")
    print("-" * 30)
    
    versions = manager.list_versions()
    
    if len(versions) < 2:
        print("Need at least 2 versions to compare.")
        return
    
    print("Available versions:")
    for i, (_, version) in enumerate(versions.iterrows(), 1):
        print(f"{i:2d}. {version['version_id']} - {version['description'][:50]}")
    
    # Get user selection
    selection = input("\nEnter version numbers to compare (e.g., 1,3,5): ")
    
    try:
        indices = [int(x.strip()) - 1 for x in selection.split(",")]
        version_ids = [versions.iloc[i]['version_id'] for i in indices]
        
        comparison = manager.compare_versions(version_ids)
        
        if comparison.empty:
            print("No valid versions selected.")
            return
        
        print(f"\n📊 COMPARISON RESULTS")
        print("-" * 50)
        
        # Display key metrics
        display_cols = [
            'version_id', 'timestamp', 'high_risk_count', 'high_risk_pct', 
            'anomaly_rate', 'mean_risk_score', 'max_risk_score'
        ]
        
        available_cols = [col for col in display_cols if col in comparison.columns]
        print(comparison[available_cols].to_string(index=False))
        
        # Show differences
        if len(comparison) > 1:
            print(f"\n📈 KEY DIFFERENCES:")
            
            # Compare high-risk counts
            high_risk_diff = comparison['high_risk_count'].max() - comparison['high_risk_count'].min()
            print(f"   High-risk provider difference: {high_risk_diff}")
            
            # Compare anomaly rates
            if 'anomaly_rate' in comparison.columns:
                anomaly_diff = comparison['anomaly_rate'].max() - comparison['anomaly_rate'].min()
                print(f"   Anomaly rate difference: {anomaly_diff:.1f}%")
            
            # Compare mean scores
            score_diff = comparison['mean_risk_score'].max() - comparison['mean_risk_score'].min()
            print(f"   Mean risk score difference: {score_diff:.2f}")
        
    except (ValueError, IndexError) as e:
        print(f"❌ Invalid selection: {e}")


def view_version_details(manager: ModelVersionManager):
    """View detailed information about a specific version."""
    
    print("\n🔍 VERSION DETAILS")
    print("-" * 25)
    
    versions = manager.list_versions()
    
    if versions.empty:
        print("No versions found.")
        return
    
    print("Available versions:")
    for i, (_, version) in enumerate(versions.iterrows(), 1):
        print(f"{i:2d}. {version['version_id']} - {version['description'][:50]}")
    
    try:
        selection = int(input("\nEnter version number: ")) - 1
        version_id = versions.iloc[selection]['version_id']
        
        # Get detailed information
        details = manager.get_version_details(version_id)
        
        print(f"\n📋 DETAILS FOR VERSION: {version_id}")
        print("-" * 50)
        
        print(f"Timestamp: {details['timestamp']}")
        print(f"Description: {details['description']}")
        print(f"Tags: {', '.join(details['tags'])}")
        print(f"Config Hash: {details['config_hash']}")
        
        # Performance metrics
        perf = details['performance']
        print(f"\n📊 Performance Metrics:")
        print(f"   Total Providers: {perf['total_providers']}")
        print(f"   High Risk: {perf['high_risk_count']} ({perf['high_risk_count']/perf['total_providers']*100:.1f}%)")
        print(f"   Medium Risk: {perf['medium_risk_count']} ({perf['medium_risk_count']/perf['total_providers']*100:.1f}%)")
        print(f"   Low Risk: {perf['low_risk_count']} ({perf['low_risk_count']/perf['total_providers']*100:.1f}%)")
        
        print(f"\n📈 Risk Score Statistics:")
        print(f"   Mean: {perf['mean_risk_score']:.2f}")
        print(f"   Median: {perf['median_risk_score']:.2f}")
        print(f"   Max: {perf['max_risk_score']:.2f}")
        print(f"   Std Dev: {perf['std_risk_score']:.2f}")
        
        if 'anomalies_detected' in perf:
            print(f"\n🤖 ML Metrics:")
            print(f"   Anomalies: {perf['anomalies_detected']} ({perf['anomaly_rate']*100:.1f}%)")
        
        # Show top providers
        results_df = manager.load_version_results(version_id)
        top_5 = results_df.nlargest(5, 'combined_risk_score')
        
        print(f"\n🔝 Top 5 Highest Risk Providers:")
        for i, (_, row) in enumerate(top_5.iterrows(), 1):
            print(f"   {i}. Provider {row['provider_id']}: {row['combined_risk_score']:.1f} ({row['risk_level']})")
        
    except (ValueError, IndexError) as e:
        print(f"❌ Invalid selection: {e}")


def show_version_trends(manager: ModelVersionManager):
    """Show trends across versions over time."""
    
    print("\n📈 VERSION TRENDS")
    print("-" * 25)
    
    versions = manager.list_versions()
    
    if len(versions) < 2:
        print("Need at least 2 versions to show trends.")
        return
    
    # Get comparison data for all versions
    version_ids = versions['version_id'].tolist()
    comparison = manager.compare_versions(version_ids)
    
    if comparison.empty:
        print("No comparison data available.")
        return
    
    # Sort by timestamp
    comparison = comparison.sort_values('timestamp')
    
    print(f"Trend analysis across {len(comparison)} versions:\n")
    
    # Show key metrics over time
    print("📊 High-Risk Provider Trend:")
    for _, row in comparison.iterrows():
        print(f"   {row['timestamp']}: {row['high_risk_count']} providers ({row['high_risk_pct']:.1f}%)")
    
    if 'anomaly_rate' in comparison.columns:
        print(f"\n🤖 ML Anomaly Rate Trend:")
        for _, row in comparison.iterrows():
            print(f"   {row['timestamp']}: {row['anomaly_rate']:.1f}%")
    
    print(f"\n📈 Mean Risk Score Trend:")
    for _, row in comparison.iterrows():
        print(f"   {row['timestamp']}: {row['mean_risk_score']:.2f}")
    
    # Calculate trends
    if len(comparison) >= 2:
        print(f"\n📊 TREND SUMMARY:")
        
        first_high_risk = comparison.iloc[0]['high_risk_count']
        last_high_risk = comparison.iloc[-1]['high_risk_count']
        high_risk_change = last_high_risk - first_high_risk
        
        print(f"   High-risk providers: {first_high_risk} → {last_high_risk} (change: {high_risk_change:+d})")
        
        first_mean_score = comparison.iloc[0]['mean_risk_score']
        last_mean_score = comparison.iloc[-1]['mean_risk_score']
        score_change = last_mean_score - first_mean_score
        
        print(f"   Mean risk score: {first_mean_score:.2f} → {last_mean_score:.2f} (change: {score_change:+.2f})")


def filter_by_tags(manager: ModelVersionManager):
    """Filter versions by tags."""
    
    print("\n🏷️  FILTER BY TAGS")
    print("-" * 25)
    
    # Get all unique tags
    all_versions = manager.list_versions()
    all_tags = set()
    
    for _, version in all_versions.iterrows():
        if version['tags']:
            tags = [tag.strip() for tag in version['tags'].split(',')]
            all_tags.update(tags)
    
    if not all_tags:
        print("No tags found in versions.")
        return
    
    print("Available tags:")
    for i, tag in enumerate(sorted(all_tags), 1):
        print(f"{i:2d}. {tag}")
    
    tag_input = input("\nEnter tag name to filter by: ").strip()
    
    if tag_input not in all_tags:
        print(f"Tag '{tag_input}' not found.")
        return
    
    filtered_versions = manager.list_versions(tags=[tag_input])
    
    print(f"\n📋 VERSIONS WITH TAG '{tag_input}':")
    print("-" * 40)
    
    if filtered_versions.empty:
        print("No versions found with this tag.")
    else:
        for _, version in filtered_versions.iterrows():
            print(f"🔹 {version['version_id']} - {version['description']}")
            print(f"   📅 {version['timestamp']}")
            print(f"   👥 {version['providers']} providers, {version['high_risk']} high-risk")
            print()


def delete_version_interactive(manager: ModelVersionManager):
    """Interactive version deletion."""
    
    print("\n🗑️  DELETE VERSION")
    print("-" * 25)
    
    versions = manager.list_versions()
    
    if versions.empty:
        print("No versions found.")
        return
    
    print("Available versions:")
    for i, (_, version) in enumerate(versions.iterrows(), 1):
        print(f"{i:2d}. {version['version_id']} - {version['description'][:50]}")
    
    try:
        selection = int(input("\nEnter version number to delete: ")) - 1
        version_id = versions.iloc[selection]['version_id']
        
        # Confirm deletion
        confirm = input(f"Are you sure you want to delete version {version_id}? (yes/no): ")
        
        if confirm.lower() == 'yes':
            success = manager.delete_version(version_id)
            if success:
                print(f"✅ Version {version_id} deleted successfully.")
            else:
                print(f"❌ Failed to delete version {version_id}.")
        else:
            print("Deletion cancelled.")
            
    except (ValueError, IndexError) as e:
        print(f"❌ Invalid selection: {e}")


if __name__ == "__main__":
    show_version_dashboard()