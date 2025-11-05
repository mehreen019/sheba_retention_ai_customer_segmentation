"""
Customer Segmentation Module for Sheba Retention AI
Uses K-Means clustering to segment customers into actionable groups
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import joblib
import warnings
warnings.filterwarnings('ignore')


class CustomerSegmentation:
    """
    Customer Segmentation using K-Means clustering

    Segments customers into groups based on behavioral features:
    - avg_spent: Average amount spent per booking
    - num_bookings: Total number of bookings
    - price_sensitivity_score: Score indicating price sensitivity (0-100)
    - complaints_count: Number of complaints filed
    """

    def __init__(self, n_clusters=5, random_state=42):
        """
        Initialize the segmentation model

        Args:
            n_clusters: Number of customer segments (default: 5)
            random_state: Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans = None
        self.feature_names = ['avg_spent', 'num_bookings', 'price_sensitivity_score', 'complaints_count']
        self.segment_labels = {}

    def fit(self, X):
        """
        Fit the K-Means clustering model

        Args:
            X: DataFrame or numpy array with features

        Returns:
            self
        """
        # Convert to DataFrame if numpy array
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names)

        # Select only required features
        X_features = X[self.feature_names].copy()

        # Handle missing values
        X_features = X_features.fillna(X_features.median())

        # Standardize features
        X_scaled = self.scaler.fit_transform(X_features)

        # Fit K-Means
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
            max_iter=300
        )
        self.kmeans.fit(X_scaled)

        # Assign segment labels based on cluster characteristics
        self._assign_segment_labels(X_features)

        return self

    def predict(self, X):
        """
        Predict cluster assignments for new customers

        Args:
            X: DataFrame or numpy array with features

        Returns:
            Array of cluster assignments
        """
        if self.kmeans is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        # Convert to DataFrame if numpy array
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names)

        # Select only required features
        X_features = X[self.feature_names].copy()

        # Handle missing values
        X_features = X_features.fillna(X_features.median())

        # Standardize and predict
        X_scaled = self.scaler.transform(X_features)
        clusters = self.kmeans.predict(X_scaled)

        return clusters

    def fit_predict(self, X):
        """
        Fit the model and return cluster assignments

        Args:
            X: DataFrame or numpy array with features

        Returns:
            Array of cluster assignments
        """
        self.fit(X)
        return self.predict(X)

    def _assign_segment_labels(self, X_features):
        """
        Assign meaningful labels to clusters based on their characteristics

        Segments:
        - High-Value: High avg_spent, high num_bookings, low price_sensitivity
        - Loyal: High num_bookings, moderate avg_spent, low complaints
        - Price-Sensitive: Low avg_spent, high price_sensitivity_score
        - Quality-Focused: High complaints_count, moderate-high avg_spent
        - Occasional: Low num_bookings, varied spending
        """
        # Get cluster predictions for training data
        X_scaled = self.scaler.transform(X_features)
        clusters = self.kmeans.predict(X_scaled)

        # Calculate statistics for each cluster
        X_with_clusters = X_features.copy()
        X_with_clusters['cluster'] = clusters

        cluster_stats = X_with_clusters.groupby('cluster').agg({
            'avg_spent': 'mean',
            'num_bookings': 'mean',
            'price_sensitivity_score': 'mean',
            'complaints_count': 'mean'
        })

        # Normalize stats for comparison (0-1 scale)
        cluster_stats_norm = (cluster_stats - cluster_stats.min()) / (cluster_stats.max() - cluster_stats.min())
        cluster_stats_norm = cluster_stats_norm.fillna(0)

        # Assign labels based on characteristics
        for cluster_id in range(self.n_clusters):
            stats = cluster_stats_norm.loc[cluster_id]

            # High-Value: High spending + High bookings + Low price sensitivity
            if stats['avg_spent'] > 0.7 and stats['num_bookings'] > 0.6 and stats['price_sensitivity_score'] < 0.4:
                label = 'High-Value'

            # Loyal: High bookings + Low complaints
            elif stats['num_bookings'] > 0.7 and stats['complaints_count'] < 0.3:
                label = 'Loyal'

            # Price-Sensitive: High price sensitivity + Lower spending
            elif stats['price_sensitivity_score'] > 0.6 and stats['avg_spent'] < 0.5:
                label = 'Price-Sensitive'

            # Quality-Focused: High complaints + Moderate-high spending
            elif stats['complaints_count'] > 0.6 and stats['avg_spent'] > 0.4:
                label = 'Quality-Focused'

            # Occasional: Low bookings
            elif stats['num_bookings'] < 0.4:
                label = 'Occasional'

            else:
                # Default to most prominent characteristic
                max_feature = stats.idxmax()
                if max_feature == 'avg_spent':
                    label = 'High-Value'
                elif max_feature == 'num_bookings':
                    label = 'Loyal'
                elif max_feature == 'price_sensitivity_score':
                    label = 'Price-Sensitive'
                elif max_feature == 'complaints_count':
                    label = 'Quality-Focused'
                else:
                    label = 'Occasional'

            self.segment_labels[cluster_id] = label

    def get_segment_names(self, clusters):
        """
        Convert cluster IDs to segment names

        Args:
            clusters: Array of cluster IDs

        Returns:
            Array of segment names
        """
        return np.array([self.segment_labels.get(c, f'Cluster_{c}') for c in clusters])

    def get_cluster_centers(self):
        """
        Get the cluster centers in original feature space

        Returns:
            DataFrame with cluster centers
        """
        if self.kmeans is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        # Inverse transform to get original scale
        centers = self.scaler.inverse_transform(self.kmeans.cluster_centers_)
        centers_df = pd.DataFrame(centers, columns=self.feature_names)
        centers_df['segment'] = [self.segment_labels.get(i, f'Cluster_{i}') for i in range(self.n_clusters)]

        return centers_df

    def get_segment_statistics(self, X):
        """
        Get detailed statistics for each segment

        Args:
            X: DataFrame with customer features

        Returns:
            DataFrame with segment statistics
        """
        if self.kmeans is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        # Get predictions
        clusters = self.predict(X)
        segments = self.get_segment_names(clusters)

        # Add segments to dataframe
        X_with_segments = X.copy()
        X_with_segments['segment'] = segments
        X_with_segments['cluster_id'] = clusters

        # Calculate statistics
        stats = X_with_segments.groupby('segment').agg({
            'avg_spent': ['mean', 'std', 'min', 'max'],
            'num_bookings': ['mean', 'std', 'min', 'max'],
            'price_sensitivity_score': ['mean', 'std', 'min', 'max'],
            'complaints_count': ['mean', 'std', 'min', 'max'],
            'cluster_id': 'count'
        })

        stats.columns = ['_'.join(col).strip() for col in stats.columns.values]
        stats.rename(columns={'cluster_id_count': 'customer_count'}, inplace=True)

        return stats

    def evaluate(self, X):
        """
        Evaluate clustering quality

        Args:
            X: DataFrame or numpy array with features

        Returns:
            Dictionary with evaluation metrics
        """
        if self.kmeans is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        # Convert to DataFrame if numpy array
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names)

        X_features = X[self.feature_names].fillna(X[self.feature_names].median())
        X_scaled = self.scaler.transform(X_features)

        clusters = self.kmeans.predict(X_scaled)

        metrics = {
            'inertia': self.kmeans.inertia_,
            'silhouette_score': silhouette_score(X_scaled, clusters),
            'davies_bouldin_score': davies_bouldin_score(X_scaled, clusters),
            'n_clusters': self.n_clusters
        }

        return metrics

    def save_model(self, filepath):
        """
        Save the trained model to disk

        Args:
            filepath: Path to save the model
        """
        if self.kmeans is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        model_data = {
            'kmeans': self.kmeans,
            'scaler': self.scaler,
            'segment_labels': self.segment_labels,
            'n_clusters': self.n_clusters,
            'feature_names': self.feature_names
        }

        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """
        Load a trained model from disk

        Args:
            filepath: Path to the saved model
        """
        model_data = joblib.load(filepath)

        self.kmeans = model_data['kmeans']
        self.scaler = model_data['scaler']
        self.segment_labels = model_data['segment_labels']
        self.n_clusters = model_data['n_clusters']
        self.feature_names = model_data['feature_names']

        print(f"Model loaded from {filepath}")
        return self

    def recommend_intervention(self, segment_name):
        """
        Recommend retention intervention based on segment

        Args:
            segment_name: Name of the customer segment

        Returns:
            Dictionary with intervention recommendations
        """
        interventions = {
            'High-Value': {
                'priority': 'Critical',
                'discount_range': '500-800 Tk',
                'message': 'Premium loyalty rewards + early access to new services',
                'channel': ['SMS', 'Email', 'App Push'],
                'timing': 'Immediate',
                'success_rate': '78%'
            },
            'Loyal': {
                'priority': 'High',
                'discount_range': '200-400 Tk',
                'message': 'Thank you rewards + exclusive offers for preferred providers',
                'channel': ['Email', 'App Push'],
                'timing': 'Within 24 hours',
                'success_rate': '71%'
            },
            'Price-Sensitive': {
                'priority': 'High',
                'discount_range': '300-500 Tk',
                'message': 'Budget service category + special offers',
                'channel': ['SMS', 'bKash notification'],
                'timing': 'Peak hours (evening)',
                'success_rate': '68%'
            },
            'Quality-Focused': {
                'priority': 'Critical',
                'discount_range': '400-600 Tk',
                'message': 'Verified premium providers + quality guarantee',
                'channel': ['Email', 'Phone Call'],
                'timing': 'Within 12 hours',
                'success_rate': '73%'
            },
            'Occasional': {
                'priority': 'Medium',
                'discount_range': '150-300 Tk',
                'message': 'Seasonal service reminders + first booking discount',
                'channel': ['SMS', 'App Push'],
                'timing': 'Seasonal (AC season, Eid)',
                'success_rate': '45%'
            }
        }

        return interventions.get(segment_name, {
            'priority': 'Low',
            'discount_range': '100-200 Tk',
            'message': 'General re-engagement offer',
            'channel': ['SMS'],
            'timing': 'Weekly',
            'success_rate': '35%'
        })


def find_optimal_clusters(X, max_clusters=10):
    """
    Find optimal number of clusters using elbow method and silhouette score

    Args:
        X: DataFrame with customer features
        max_clusters: Maximum number of clusters to test

    Returns:
        Dictionary with scores for each k
    """
    if isinstance(X, pd.DataFrame):
        X_features = X[['avg_spent', 'num_bookings', 'price_sensitivity_score', 'complaints_count']]
    else:
        X_features = X

    X_features = X_features.fillna(X_features.median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_features)

    results = {
        'k': [],
        'inertia': [],
        'silhouette': [],
        'davies_bouldin': []
    }

    for k in range(2, min(max_clusters + 1, len(X_features))):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)

        results['k'].append(k)
        results['inertia'].append(kmeans.inertia_)
        results['silhouette'].append(silhouette_score(X_scaled, clusters))
        results['davies_bouldin'].append(davies_bouldin_score(X_scaled, clusters))

    return pd.DataFrame(results)
