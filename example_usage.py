"""
Example Usage: Sheba Retention AI - Customer Segmentation

This script demonstrates how to:
1. Generate synthetic customer data
2. Apply K-Means clustering for segmentation
3. Visualize and analyze segments
4. Get personalized intervention recommendations
"""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

# Add src to path
sys.path.append('src')

from data.data_generator import generate_sheba_dataset
from models.customer_segmentation import CustomerSegmentation, find_optimal_clusters
from utils.visualization import (
    plot_segment_distribution,
    plot_segment_features,
    plot_pca_segments,
    plot_churn_risk_by_segment,
    plot_ltv_by_segment,
    plot_clustering_metrics,
    create_segment_report,
    plot_all_visualizations
)


def main():
    """
    Main execution function
    """
    print("="*80)
    print("SHEBA RETENTION AI - CUSTOMER SEGMENTATION DEMO")
    print("="*80)
    print()

    # Create output directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('output', exist_ok=True)
    os.makedirs('output/visualizations', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    # ========== Step 1: Generate Synthetic Data ==========
    print("\n" + "="*80)
    print("STEP 1: GENERATING SYNTHETIC CUSTOMER DATA")
    print("="*80)

    data = generate_sheba_dataset(
        n_customers=10000,
        include_bookings=True,
        save_path='data'
    )

    customers_df = data['customers']
    bookings_df = data['bookings']

    print("\nData Summary:")
    print(f"  Total Customers: {len(customers_df):,}")
    print(f"  Total Bookings: {len(bookings_df):,}")
    print(f"  Date Range: {bookings_df['booking_date'].min()} to {bookings_df['booking_date'].max()}")

    # ========== Step 2: Find Optimal Number of Clusters ==========
    print("\n" + "="*80)
    print("STEP 2: FINDING OPTIMAL NUMBER OF CLUSTERS")
    print("="*80)

    metrics_df = find_optimal_clusters(customers_df, max_clusters=10)
    print("\nClustering Metrics:")
    print(metrics_df.to_string(index=False))

    # Plot metrics
    fig = plot_clustering_metrics(metrics_df)
    fig.savefig('output/visualizations/clustering_metrics.png', dpi=300, bbox_inches='tight')
    print("\nClustering metrics plot saved to: output/visualizations/clustering_metrics.png")

    # Recommendation based on silhouette score
    best_k = metrics_df.loc[metrics_df['silhouette'].idxmax(), 'k']
    print(f"\nRecommended number of clusters (highest silhouette): {int(best_k)}")

    # ========== Step 3: Train Segmentation Model ==========
    print("\n" + "="*80)
    print("STEP 3: TRAINING CUSTOMER SEGMENTATION MODEL")
    print("="*80)

    # Use 5 clusters as specified in requirements
    segmentation_model = CustomerSegmentation(n_clusters=5, random_state=42)

    # Fit the model
    print("\nFitting K-Means model with 5 clusters...")
    segmentation_model.fit(customers_df)

    # Get predictions
    clusters = segmentation_model.predict(customers_df)
    segments = segmentation_model.get_segment_names(clusters)

    # Add to dataframe
    customers_df['cluster_id'] = clusters
    customers_df['segment'] = segments

    print("Model training complete!")
    print(f"\nSegment Distribution:")
    print(customers_df['segment'].value_counts())

    # ========== Step 4: Evaluate Model ==========
    print("\n" + "="*80)
    print("STEP 4: EVALUATING MODEL PERFORMANCE")
    print("="*80)

    evaluation = segmentation_model.evaluate(customers_df)
    print("\nEvaluation Metrics:")
    for metric, value in evaluation.items():
        print(f"  {metric}: {value:.4f}" if isinstance(value, float) else f"  {metric}: {value}")

    # ========== Step 5: Analyze Segments ==========
    print("\n" + "="*80)
    print("STEP 5: ANALYZING CUSTOMER SEGMENTS")
    print("="*80)

    # Get cluster centers
    cluster_centers = segmentation_model.get_cluster_centers()
    print("\nCluster Centers (Average Features):")
    print(cluster_centers.to_string(index=False))

    # Get detailed statistics
    segment_stats = segmentation_model.get_segment_statistics(customers_df)
    print("\n" + "-"*80)
    print("Detailed Segment Statistics:")
    print("-"*80)
    print(segment_stats)

    # Save statistics
    segment_stats.to_csv('output/segment_statistics.csv')
    print("\nSegment statistics saved to: output/segment_statistics.csv")

    # ========== Step 6: Generate Visualizations ==========
    print("\n" + "="*80)
    print("STEP 6: GENERATING VISUALIZATIONS")
    print("="*80)

    figures = plot_all_visualizations(
        customers_df,
        segment_column='segment',
        save_dir='output/visualizations'
    )

    print("\nAll visualizations saved to: output/visualizations/")

    # ========== Step 7: Generate Intervention Recommendations ==========
    print("\n" + "="*80)
    print("STEP 7: INTERVENTION RECOMMENDATIONS")
    print("="*80)

    print("\nPersonalized Retention Strategies by Segment:\n")

    for segment in customers_df['segment'].unique():
        recommendation = segmentation_model.recommend_intervention(segment)

        print(f"\n{segment.upper()}")
        print("-" * 60)
        print(f"  Priority: {recommendation.get('priority', 'N/A')}")
        print(f"  Discount Range: {recommendation.get('discount_range', 'N/A')}")
        print(f"  Message: {recommendation.get('message', 'N/A')}")
        print(f"  Channels: {', '.join(recommendation.get('channel', []))}")
        print(f"  Timing: {recommendation.get('timing', 'N/A')}")
        print(f"  Expected Success Rate: {recommendation.get('success_rate', 'N/A')}")

        # Calculate potential impact
        segment_customers = customers_df[customers_df['segment'] == segment]
        high_churn = segment_customers[segment_customers['churn_risk'] == 'High']

        if len(high_churn) > 0:
            avg_ltv = high_churn['lifetime_value'].mean()
            potential_recovery = len(high_churn) * avg_ltv * 0.68  # 68% success rate
            print(f"  High Churn Customers: {len(high_churn):,}")
            print(f"  Potential Revenue Recovery: Tk {potential_recovery:,.2f}")

    # ========== Step 8: Save Model ==========
    print("\n" + "="*80)
    print("STEP 8: SAVING MODEL")
    print("="*80)

    model_path = 'models/customer_segmentation_model.pkl'
    segmentation_model.save_model(model_path)

    # ========== Step 9: Generate Report ==========
    print("\n" + "="*80)
    print("STEP 9: GENERATING COMPREHENSIVE REPORT")
    print("="*80)

    report = create_segment_report(
        customers_df,
        segment_stats,
        segment_column='segment',
        save_path='output/segmentation_report.txt'
    )

    print("\nReport Preview:")
    print(report)

    # Save customer data with segments
    customers_df.to_csv('output/customers_with_segments.csv', index=False)
    print("\nCustomer data with segments saved to: output/customers_with_segments.csv")

    # ========== Step 10: Example Predictions ==========
    print("\n" + "="*80)
    print("STEP 10: EXAMPLE - PREDICTING NEW CUSTOMER SEGMENTS")
    print("="*80)

    # Create sample new customers
    new_customers = pd.DataFrame([
        {
            'avg_spent': 2500,
            'num_bookings': 25,
            'price_sensitivity_score': 15,
            'complaints_count': 1
        },
        {
            'avg_spent': 600,
            'num_bookings': 3,
            'price_sensitivity_score': 85,
            'complaints_count': 2
        },
        {
            'avg_spent': 1800,
            'num_bookings': 8,
            'price_sensitivity_score': 45,
            'complaints_count': 6
        }
    ])

    print("\nNew Customer Data:")
    print(new_customers)

    # Predict segments
    predicted_clusters = segmentation_model.predict(new_customers)
    predicted_segments = segmentation_model.get_segment_names(predicted_clusters)

    print("\nPredicted Segments:")
    for i, segment in enumerate(predicted_segments):
        print(f"  Customer {i+1}: {segment}")
        recommendation = segmentation_model.recommend_intervention(segment)
        print(f"    Recommended Action: {recommendation.get('message', 'N/A')}")
        print(f"    Discount: {recommendation.get('discount_range', 'N/A')}")

    # ========== Summary ==========
    print("\n" + "="*80)
    print("EXECUTION COMPLETE!")
    print("="*80)

    print("\nOutput Files Generated:")
    print("  1. data/customers.csv - Raw customer data")
    print("  2. data/bookings.csv - Booking history")
    print("  3. output/customers_with_segments.csv - Customers with segment labels")
    print("  4. output/segment_statistics.csv - Detailed segment stats")
    print("  5. output/segmentation_report.txt - Text report")
    print("  6. output/visualizations/*.png - All visualization plots")
    print("  7. models/customer_segmentation_model.pkl - Trained model")

    print("\nNext Steps:")
    print("  1. Review visualizations in output/visualizations/")
    print("  2. Analyze segment statistics in output/segment_statistics.csv")
    print("  3. Implement intervention campaigns based on recommendations")
    print("  4. Monitor retention rates and adjust strategies")

    # Keep plots open
    print("\nClose all plot windows to exit...")
    plt.show()


if __name__ == "__main__":
    main()
