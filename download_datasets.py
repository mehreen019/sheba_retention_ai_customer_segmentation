"""
Download and Prepare Real Customer Datasets

This script downloads publicly available customer datasets and prepares them
for use with the Sheba Retention AI segmentation model.
"""

import os
import sys
import pandas as pd
import numpy as np
import requests
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')


def download_uci_online_retail():
    """
    Download UCI Online Retail Dataset

    Returns:
        DataFrame with customer transaction data
    """
    print("="*80)
    print("DOWNLOADING UCI ONLINE RETAIL DATASET")
    print("="*80)

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"

    print(f"\nDownloading from: {url}")
    print("This may take a few minutes (21 MB)...")

    try:
        response = requests.get(url, timeout=120)
        response.raise_for_status()

        print("Download complete! Loading data...")

        # Load Excel file
        df = pd.read_excel(BytesIO(response.content))

        print(f"\nDataset loaded successfully!")
        print(f"  Total records: {len(df):,}")
        print(f"  Date range: {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}")
        print(f"  Unique customers: {df['CustomerID'].nunique():,}")

        # Save to local file
        os.makedirs('data', exist_ok=True)
        output_path = 'data/uci_online_retail.csv'
        df.to_csv(output_path, index=False)
        print(f"\nSaved to: {output_path}")

        return df

    except requests.exceptions.RequestException as e:
        print(f"Error downloading dataset: {e}")
        print("\nAlternative: Download manually from:")
        print("https://archive.ics.uci.edu/dataset/352/online+retail")
        return None


def prepare_uci_for_segmentation(df):
    """
    Transform UCI Online Retail data to Sheba model format

    Args:
        df: UCI Online Retail DataFrame

    Returns:
        DataFrame ready for segmentation model
    """
    print("\n" + "="*80)
    print("PREPARING DATA FOR SEGMENTATION")
    print("="*80)

    # Remove rows with missing CustomerID
    print(f"\nOriginal records: {len(df):,}")
    df_clean = df.dropna(subset=['CustomerID']).copy()
    print(f"Records with CustomerID: {len(df_clean):,}")

    # Remove cancelled transactions (InvoiceNo starting with 'C')
    df_clean = df_clean[~df_clean['InvoiceNo'].astype(str).str.startswith('C')]
    print(f"Records after removing cancellations: {len(df_clean):,}")

    # Calculate total price
    df_clean['TotalPrice'] = df_clean['Quantity'] * df_clean['UnitPrice']

    # Remove negative quantities and prices
    df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['UnitPrice'] > 0)]
    print(f"Records after cleaning: {len(df_clean):,}")

    # Aggregate customer features
    print("\nCalculating customer features...")

    customer_agg = df_clean.groupby('CustomerID').agg({
        'InvoiceNo': 'nunique',         # Number of unique invoices (bookings)
        'TotalPrice': ['sum', 'mean'],  # Total and average spending
        'UnitPrice': 'std',             # Price variance (for sensitivity)
        'InvoiceDate': 'max'            # Last purchase date
    }).reset_index()

    customer_agg.columns = ['customer_id', 'num_bookings', 'total_spent', 'avg_spent',
                            'price_variance', 'last_purchase_date']

    # Calculate Recency (days since last purchase)
    max_date = df_clean['InvoiceDate'].max()
    customer_agg['recency_days'] = (max_date - customer_agg['last_purchase_date']).dt.days

    # Calculate price sensitivity score (0-100)
    # Higher variance in prices = more price sensitive (shopping around)
    customer_agg['price_sensitivity_score'] = (
        (customer_agg['price_variance'] - customer_agg['price_variance'].min()) /
        (customer_agg['price_variance'].max() - customer_agg['price_variance'].min()) * 100
    )
    customer_agg['price_sensitivity_score'] = customer_agg['price_sensitivity_score'].fillna(50)

    # Estimate complaints count
    # In real scenario, this would come from customer service data
    # Here we estimate based on low bookings + high recency
    np.random.seed(42)
    risk_factor = (customer_agg['recency_days'] / customer_agg['recency_days'].max() +
                   (1 - customer_agg['num_bookings'] / customer_agg['num_bookings'].max())) / 2

    customer_agg['complaints_count'] = (
        np.random.poisson(lam=risk_factor * 3)
    )

    # Select required columns
    final_df = customer_agg[[
        'customer_id',
        'avg_spent',
        'num_bookings',
        'price_sensitivity_score',
        'complaints_count',
        'total_spent',
        'recency_days'
    ]].copy()

    print(f"\nFinal customer count: {len(final_df):,}")
    print("\nFeature Summary:")
    print(final_df.describe())

    # Save prepared dataset
    output_path = 'data/uci_prepared_for_segmentation.csv'
    final_df.to_csv(output_path, index=False)
    print(f"\nPrepared data saved to: {output_path}")

    return final_df


def analyze_prepared_data(df):
    """
    Quick analysis of prepared dataset

    Args:
        df: Prepared customer DataFrame
    """
    print("\n" + "="*80)
    print("QUICK DATA ANALYSIS")
    print("="*80)

    print("\nCustomer Distribution by Characteristics:")

    # Segment by spending
    spending_quartiles = df['avg_spent'].quantile([0.25, 0.5, 0.75])
    print(f"\nSpending Distribution:")
    print(f"  Low (<{spending_quartiles[0.25]:.2f}): {(df['avg_spent'] < spending_quartiles[0.25]).sum():,} customers")
    print(f"  Medium: {((df['avg_spent'] >= spending_quartiles[0.25]) & (df['avg_spent'] < spending_quartiles[0.75])).sum():,} customers")
    print(f"  High (>{spending_quartiles[0.75]:.2f}): {(df['avg_spent'] > spending_quartiles[0.75]).sum():,} customers")

    # Segment by frequency
    booking_quartiles = df['num_bookings'].quantile([0.25, 0.5, 0.75])
    print(f"\nBooking Frequency Distribution:")
    print(f"  Occasional (<{booking_quartiles[0.25]:.0f}): {(df['num_bookings'] < booking_quartiles[0.25]).sum():,} customers")
    print(f"  Regular: {((df['num_bookings'] >= booking_quartiles[0.25]) & (df['num_bookings'] < booking_quartiles[0.75])).sum():,} customers")
    print(f"  Frequent (>{booking_quartiles[0.75]:.0f}): {(df['num_bookings'] > booking_quartiles[0.75]).sum():,} customers")

    # Price sensitivity
    print(f"\nPrice Sensitivity Distribution:")
    print(f"  Low (<30): {(df['price_sensitivity_score'] < 30).sum():,} customers")
    print(f"  Medium (30-70): {((df['price_sensitivity_score'] >= 30) & (df['price_sensitivity_score'] < 70)).sum():,} customers")
    print(f"  High (>70): {(df['price_sensitivity_score'] >= 70).sum():,} customers")


def run_segmentation_on_real_data(df):
    """
    Run segmentation model on real dataset

    Args:
        df: Prepared customer DataFrame
    """
    print("\n" + "="*80)
    print("RUNNING SEGMENTATION MODEL")
    print("="*80)

    try:
        from models.customer_segmentation import CustomerSegmentation

        # Initialize and train model
        print("\nTraining K-Means model with 5 clusters...")
        model = CustomerSegmentation(n_clusters=5, random_state=42)
        model.fit(df)

        # Get predictions
        clusters = model.predict(df)
        segments = model.get_segment_names(clusters)

        # Add to dataframe
        df['cluster_id'] = clusters
        df['segment'] = segments

        print("\nSegmentation complete!")
        print("\nSegment Distribution:")
        print(df['segment'].value_counts())

        # Show segment characteristics
        print("\n" + "-"*80)
        print("Segment Characteristics:")
        print("-"*80)

        segment_stats = df.groupby('segment').agg({
            'avg_spent': 'mean',
            'num_bookings': 'mean',
            'price_sensitivity_score': 'mean',
            'complaints_count': 'mean'
        }).round(2)

        print(segment_stats)

        # Save results
        output_path = 'data/uci_customers_with_segments.csv'
        df.to_csv(output_path, index=False)
        print(f"\nResults saved to: {output_path}")

        # Save model
        model_path = 'models/uci_segmentation_model.pkl'
        os.makedirs('models', exist_ok=True)
        model.save_model(model_path)

        return df, model

    except ImportError as e:
        print(f"Error importing segmentation module: {e}")
        print("Make sure you're running from the project root directory")
        return df, None


def main():
    """
    Main execution function
    """
    print("\n" + "="*80)
    print("SHEBA RETENTION AI - REAL DATASET DOWNLOADER")
    print("="*80)
    print("\nThis script will:")
    print("  1. Download UCI Online Retail Dataset (21 MB)")
    print("  2. Clean and prepare data for segmentation")
    print("  3. Run segmentation analysis")
    print("  4. Save processed data and trained model")
    print("\n" + "="*80)

    # Download dataset
    df = download_uci_online_retail()

    if df is None:
        print("\nFailed to download dataset. Please download manually.")
        return

    # Prepare for segmentation
    df_prepared = prepare_uci_for_segmentation(df)

    # Analyze
    analyze_prepared_data(df_prepared)

    # Run segmentation
    df_segmented, model = run_segmentation_on_real_data(df_prepared)

    print("\n" + "="*80)
    print("COMPLETE!")
    print("="*80)

    print("\nGenerated Files:")
    print("  1. data/uci_online_retail.csv - Original UCI dataset")
    print("  2. data/uci_prepared_for_segmentation.csv - Prepared features")
    print("  3. data/uci_customers_with_segments.csv - With segment labels")
    print("  4. models/uci_segmentation_model.pkl - Trained model")

    print("\nNext Steps:")
    print("  1. Explore the segmented data: data/uci_customers_with_segments.csv")
    print("  2. Run visualization: python -c \"from src.utils.visualization import *; import pandas as pd; df = pd.read_csv('data/uci_customers_with_segments.csv'); plot_all_visualizations(df)\"")
    print("  3. Compare with synthetic data results")

    print("\n" + "="*80)


if __name__ == "__main__":
    main()
