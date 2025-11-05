"""
Visualization utilities for Customer Segmentation Analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def plot_segment_distribution(customers_df, segment_column='segment'):
    """
    Plot distribution of customers across segments

    Args:
        customers_df: DataFrame with customer data
        segment_column: Name of the segment column
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Count plot
    segment_counts = customers_df[segment_column].value_counts()
    colors = sns.color_palette("husl", len(segment_counts))

    ax1.bar(segment_counts.index, segment_counts.values, color=colors)
    ax1.set_xlabel('Customer Segment', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Number of Customers', fontsize=12, fontweight='bold')
    ax1.set_title('Customer Distribution by Segment', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)

    # Add value labels on bars
    for i, v in enumerate(segment_counts.values):
        ax1.text(i, v + 50, str(v), ha='center', fontweight='bold')

    # Pie chart
    ax2.pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%',
            colors=colors, startangle=90)
    ax2.set_title('Customer Segment Proportions', fontsize=14, fontweight='bold')

    plt.tight_layout()
    return fig


def plot_segment_features(customers_df, segment_column='segment'):
    """
    Plot key features for each segment

    Args:
        customers_df: DataFrame with customer data
        segment_column: Name of the segment column
    """
    features = ['avg_spent', 'num_bookings', 'price_sensitivity_score', 'complaints_count']

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.ravel()

    for idx, feature in enumerate(features):
        ax = axes[idx]
        segment_order = customers_df.groupby(segment_column)[feature].median().sort_values(ascending=False).index

        sns.boxplot(data=customers_df, x=segment_column, y=feature, order=segment_order,
                   palette="Set2", ax=ax)

        ax.set_xlabel('Customer Segment', fontsize=12, fontweight='bold')
        ax.set_ylabel(feature.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        ax.set_title(f'{feature.replace("_", " ").title()} by Segment', fontsize=13, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    return fig


def plot_segment_comparison(customers_df, segment_column='segment'):
    """
    Create radar chart comparing segment characteristics

    Args:
        customers_df: DataFrame with customer data
        segment_column: Name of the segment column
    """
    features = ['avg_spent', 'num_bookings', 'price_sensitivity_score', 'complaints_count']

    # Calculate mean values for each segment (normalized)
    segment_stats = customers_df.groupby(segment_column)[features].mean()

    # Normalize to 0-100 scale
    segment_stats_norm = (segment_stats - segment_stats.min()) / (segment_stats.max() - segment_stats.min()) * 100

    fig = plt.figure(figsize=(14, 10))

    num_segments = len(segment_stats_norm)
    cols = 3
    rows = (num_segments + cols - 1) // cols

    for idx, segment in enumerate(segment_stats_norm.index):
        ax = fig.add_subplot(rows, cols, idx + 1, projection='polar')

        values = segment_stats_norm.loc[segment].values.tolist()
        values += values[:1]  # Complete the circle

        angles = [n / float(len(features)) * 2 * np.pi for n in range(len(features))]
        angles += angles[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=segment)
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([f.replace('_', '\n') for f in features], size=8)
        ax.set_ylim(0, 100)
        ax.set_title(f'{segment} Profile', fontsize=12, fontweight='bold', pad=20)
        ax.grid(True)

    plt.tight_layout()
    return fig


def plot_pca_segments(customers_df, segment_column='segment', features=None):
    """
    Visualize segments in 2D using PCA

    Args:
        customers_df: DataFrame with customer data
        segment_column: Name of the segment column
        features: List of features to use for PCA (uses default if None)
    """
    if features is None:
        features = ['avg_spent', 'num_bookings', 'price_sensitivity_score', 'complaints_count']

    # Prepare data
    X = customers_df[features].fillna(customers_df[features].median())

    # Apply PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    # Create DataFrame for plotting
    pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    pca_df[segment_column] = customers_df[segment_column].values

    # Plot
    fig, ax = plt.subplots(figsize=(12, 8))

    segments = pca_df[segment_column].unique()
    colors = sns.color_palette("husl", len(segments))

    for segment, color in zip(segments, colors):
        mask = pca_df[segment_column] == segment
        ax.scatter(pca_df.loc[mask, 'PC1'], pca_df.loc[mask, 'PC2'],
                  label=segment, alpha=0.6, s=50, color=color, edgecolors='black', linewidth=0.5)

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12, fontweight='bold')
    ax.set_title('Customer Segments - PCA Visualization', fontsize=14, fontweight='bold')
    ax.legend(title='Segment', fontsize=10, title_fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_churn_risk_by_segment(customers_df, segment_column='segment', churn_column='churn_risk'):
    """
    Plot churn risk distribution across segments

    Args:
        customers_df: DataFrame with customer data
        segment_column: Name of the segment column
        churn_column: Name of the churn risk column
    """
    if churn_column not in customers_df.columns:
        print(f"Warning: {churn_column} not found in dataset")
        return None

    fig, ax = plt.subplots(figsize=(12, 6))

    # Create cross-tabulation
    ct = pd.crosstab(customers_df[segment_column], customers_df[churn_column], normalize='index') * 100

    # Plot
    ct.plot(kind='bar', stacked=False, ax=ax, color=['#2ecc71', '#f39c12', '#e74c3c'])

    ax.set_xlabel('Customer Segment', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage of Customers', fontsize=12, fontweight='bold')
    ax.set_title('Churn Risk Distribution by Segment', fontsize=14, fontweight='bold')
    ax.legend(title='Churn Risk', fontsize=10, title_fontsize=11)
    ax.tick_params(axis='x', rotation=45)

    # Add percentage labels
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f%%', fontsize=9)

    plt.tight_layout()
    return fig


def plot_ltv_by_segment(customers_df, segment_column='segment'):
    """
    Plot Lifetime Value distribution by segment

    Args:
        customers_df: DataFrame with customer data
        segment_column: Name of the segment column
    """
    if 'lifetime_value' not in customers_df.columns:
        print("Warning: lifetime_value not found in dataset")
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Box plot
    segment_order = customers_df.groupby(segment_column)['lifetime_value'].median().sort_values(ascending=False).index
    sns.boxplot(data=customers_df, x=segment_column, y='lifetime_value', order=segment_order,
               palette="Set3", ax=ax1)
    ax1.set_xlabel('Customer Segment', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Lifetime Value (Tk)', fontsize=12, fontweight='bold')
    ax1.set_title('Lifetime Value Distribution by Segment', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)

    # Average LTV bar chart
    avg_ltv = customers_df.groupby(segment_column)['lifetime_value'].mean().sort_values(ascending=False)
    colors = sns.color_palette("viridis", len(avg_ltv))

    ax2.barh(avg_ltv.index, avg_ltv.values, color=colors)
    ax2.set_xlabel('Average Lifetime Value (Tk)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Customer Segment', fontsize=12, fontweight='bold')
    ax2.set_title('Average LTV by Segment', fontsize=14, fontweight='bold')

    # Add value labels
    for i, v in enumerate(avg_ltv.values):
        ax2.text(v + 500, i, f'Tk {v:,.0f}', va='center', fontweight='bold')

    plt.tight_layout()
    return fig


def plot_clustering_metrics(metrics_df):
    """
    Plot clustering evaluation metrics for different k values

    Args:
        metrics_df: DataFrame with clustering metrics (from find_optimal_clusters)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Elbow plot (Inertia)
    axes[0].plot(metrics_df['k'], metrics_df['inertia'], 'bo-', linewidth=2, markersize=8)
    axes[0].set_xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Inertia', fontsize=12, fontweight='bold')
    axes[0].set_title('Elbow Method', fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    # Silhouette score
    axes[1].plot(metrics_df['k'], metrics_df['silhouette'], 'go-', linewidth=2, markersize=8)
    axes[1].set_xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Silhouette Score', fontsize=12, fontweight='bold')
    axes[1].set_title('Silhouette Score (Higher is Better)', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    # Davies-Bouldin score
    axes[2].plot(metrics_df['k'], metrics_df['davies_bouldin'], 'ro-', linewidth=2, markersize=8)
    axes[2].set_xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('Davies-Bouldin Score', fontsize=12, fontweight='bold')
    axes[2].set_title('Davies-Bouldin Score (Lower is Better)', fontsize=13, fontweight='bold')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def create_segment_report(customers_df, segment_stats, segment_column='segment', save_path=None):
    """
    Create comprehensive text report of segment analysis

    Args:
        customers_df: DataFrame with customer data
        segment_stats: DataFrame with segment statistics
        segment_column: Name of the segment column
        save_path: Path to save report (optional)

    Returns:
        String containing the report
    """
    report = []
    report.append("="*80)
    report.append("SHEBA RETENTION AI - CUSTOMER SEGMENTATION REPORT")
    report.append("="*80)
    report.append("")

    # Overall statistics
    report.append("OVERALL STATISTICS")
    report.append("-"*80)
    report.append(f"Total Customers: {len(customers_df):,}")
    report.append(f"Total Revenue: Tk {customers_df['total_spent'].sum():,.2f}")
    report.append(f"Average Customer Value: Tk {customers_df['total_spent'].mean():,.2f}")
    report.append("")

    # Segment breakdown
    report.append("SEGMENT BREAKDOWN")
    report.append("-"*80)

    for segment in customers_df[segment_column].unique():
        segment_data = customers_df[customers_df[segment_column] == segment]
        count = len(segment_data)
        percentage = (count / len(customers_df)) * 100

        report.append(f"\n{segment.upper()}")
        report.append(f"  Customers: {count:,} ({percentage:.1f}%)")
        report.append(f"  Avg Spent: Tk {segment_data['avg_spent'].mean():,.2f}")
        report.append(f"  Avg Bookings: {segment_data['num_bookings'].mean():.1f}")
        report.append(f"  Price Sensitivity: {segment_data['price_sensitivity_score'].mean():.1f}/100")
        report.append(f"  Avg Complaints: {segment_data['complaints_count'].mean():.2f}")

        if 'lifetime_value' in segment_data.columns:
            report.append(f"  Avg LTV: Tk {segment_data['lifetime_value'].mean():,.2f}")

        if 'churn_risk' in segment_data.columns:
            high_churn = (segment_data['churn_risk'] == 'High').sum()
            high_churn_pct = (high_churn / count) * 100
            report.append(f"  High Churn Risk: {high_churn:,} ({high_churn_pct:.1f}%)")

    report.append("")
    report.append("="*80)

    report_text = "\n".join(report)

    if save_path:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"Report saved to {save_path}")

    return report_text


def plot_all_visualizations(customers_df, segment_column='segment', save_dir=None):
    """
    Generate all visualizations and optionally save them

    Args:
        customers_df: DataFrame with customer data
        segment_column: Name of the segment column
        save_dir: Directory to save plots (optional)

    Returns:
        Dictionary of figure objects
    """
    figures = {}

    print("Generating visualizations...")

    # 1. Segment distribution
    print("  - Segment distribution")
    figures['distribution'] = plot_segment_distribution(customers_df, segment_column)
    if save_dir:
        figures['distribution'].savefig(f"{save_dir}/segment_distribution.png", dpi=300, bbox_inches='tight')

    # 2. Feature comparison
    print("  - Feature comparison")
    figures['features'] = plot_segment_features(customers_df, segment_column)
    if save_dir:
        figures['features'].savefig(f"{save_dir}/segment_features.png", dpi=300, bbox_inches='tight')

    # 3. Radar charts
    print("  - Segment profiles (radar)")
    figures['radar'] = plot_segment_comparison(customers_df, segment_column)
    if save_dir:
        figures['radar'].savefig(f"{save_dir}/segment_radar.png", dpi=300, bbox_inches='tight')

    # 4. PCA visualization
    print("  - PCA visualization")
    figures['pca'] = plot_pca_segments(customers_df, segment_column)
    if save_dir:
        figures['pca'].savefig(f"{save_dir}/segment_pca.png", dpi=300, bbox_inches='tight')

    # 5. Churn risk (if available)
    if 'churn_risk' in customers_df.columns:
        print("  - Churn risk analysis")
        figures['churn'] = plot_churn_risk_by_segment(customers_df, segment_column)
        if save_dir and figures['churn'] is not None:
            figures['churn'].savefig(f"{save_dir}/churn_risk.png", dpi=300, bbox_inches='tight')

    # 6. LTV analysis (if available)
    if 'lifetime_value' in customers_df.columns:
        print("  - Lifetime value analysis")
        figures['ltv'] = plot_ltv_by_segment(customers_df, segment_column)
        if save_dir and figures['ltv'] is not None:
            figures['ltv'].savefig(f"{save_dir}/ltv_analysis.png", dpi=300, bbox_inches='tight')

    print("Visualization generation complete!")

    return figures
