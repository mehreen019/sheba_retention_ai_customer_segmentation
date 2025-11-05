"""
Synthetic Customer Data Generator for Sheba Retention AI

Generates realistic customer behavior data matching Bangladesh service marketplace patterns
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random


class ShebaCustomerDataGenerator:
    """
    Generates synthetic customer data for Sheba.xyz-like service marketplace

    Creates realistic customer profiles with:
    - Booking history
    - Spending patterns
    - Service preferences
    - Churn indicators
    """

    def __init__(self, seed=42):
        """
        Initialize the data generator

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)

        # Service categories and price ranges (in Taka)
        self.service_categories = {
            'AC Service': {'min': 800, 'max': 2500, 'avg': 1500},
            'Electrical': {'min': 400, 'max': 1800, 'avg': 900},
            'Plumbing': {'min': 500, 'max': 1500, 'avg': 800},
            'Cleaning': {'min': 600, 'max': 2000, 'avg': 1200},
            'Appliance Repair': {'min': 700, 'max': 2200, 'avg': 1300},
            'Painting': {'min': 1500, 'max': 5000, 'avg': 3000},
            'Carpentry': {'min': 800, 'max': 3000, 'avg': 1800},
            'Pest Control': {'min': 1000, 'max': 2500, 'avg': 1500}
        }

        # Bangladesh cities
        self.cities = ['Dhaka', 'Chittagong', 'Sylhet', 'Rajshahi', 'Khulna', 'Barisal', 'Rangpur', 'Mymensingh']

        # Payment methods
        self.payment_methods = ['bKash', 'Nagad', 'Bank Card', 'Cash', 'Rocket']

    def generate_customers(self, n_customers=10000):
        """
        Generate synthetic customer dataset

        Args:
            n_customers: Number of customers to generate

        Returns:
            DataFrame with customer features
        """
        customers = []

        for i in range(n_customers):
            # Randomly assign customer to a segment archetype
            segment_type = np.random.choice(
                ['high_value', 'loyal', 'price_sensitive', 'quality_focused', 'occasional'],
                p=[0.15, 0.20, 0.30, 0.15, 0.20]  # Distribution matching realistic market
            )

            customer = self._generate_customer_profile(i, segment_type)
            customers.append(customer)

        df = pd.DataFrame(customers)
        return df

    def _generate_customer_profile(self, customer_id, segment_type):
        """
        Generate individual customer profile based on segment

        Args:
            customer_id: Unique customer identifier
            segment_type: Type of customer segment

        Returns:
            Dictionary with customer features
        """
        # Base profile
        profile = {
            'customer_id': f'CUST_{customer_id:06d}',
            'city': np.random.choice(self.cities),
            'registration_date': self._random_date(days_back=1095)  # 3 years
        }

        # Generate segment-specific behavior
        if segment_type == 'high_value':
            profile.update(self._high_value_customer())
        elif segment_type == 'loyal':
            profile.update(self._loyal_customer())
        elif segment_type == 'price_sensitive':
            profile.update(self._price_sensitive_customer())
        elif segment_type == 'quality_focused':
            profile.update(self._quality_focused_customer())
        else:  # occasional
            profile.update(self._occasional_customer())

        # Add derived features
        profile['avg_spent'] = profile['total_spent'] / max(profile['num_bookings'], 1)
        profile['days_since_last_booking'] = (datetime.now() - profile['last_booking_date']).days

        # Calculate lifetime value (LTV) - simplified model
        profile['lifetime_value'] = profile['total_spent'] * (1 + profile['num_bookings'] * 0.1)

        # Add churn risk indicator (days since last booking)
        if profile['days_since_last_booking'] > 60:
            profile['churn_risk'] = 'High'
        elif profile['days_since_last_booking'] > 30:
            profile['churn_risk'] = 'Medium'
        else:
            profile['churn_risk'] = 'Low'

        return profile

    def _high_value_customer(self):
        """Generate high-value customer characteristics"""
        num_bookings = np.random.randint(15, 50)
        avg_booking_value = np.random.uniform(1500, 3500)

        return {
            'num_bookings': num_bookings,
            'total_spent': num_bookings * avg_booking_value,
            'price_sensitivity_score': np.random.uniform(5, 25),
            'complaints_count': np.random.randint(0, 3),
            'preferred_payment': np.random.choice(['Bank Card', 'bKash', 'Nagad'], p=[0.5, 0.3, 0.2]),
            'last_booking_date': self._random_date(days_back=30),
            'favorite_service': np.random.choice(list(self.service_categories.keys())),
            'segment_true': 'High-Value'
        }

    def _loyal_customer(self):
        """Generate loyal customer characteristics"""
        num_bookings = np.random.randint(12, 40)
        avg_booking_value = np.random.uniform(800, 2000)

        return {
            'num_bookings': num_bookings,
            'total_spent': num_bookings * avg_booking_value,
            'price_sensitivity_score': np.random.uniform(20, 50),
            'complaints_count': np.random.randint(0, 2),
            'preferred_payment': np.random.choice(['bKash', 'Nagad', 'Bank Card'], p=[0.5, 0.3, 0.2]),
            'last_booking_date': self._random_date(days_back=20),
            'favorite_service': np.random.choice(list(self.service_categories.keys())),
            'segment_true': 'Loyal'
        }

    def _price_sensitive_customer(self):
        """Generate price-sensitive customer characteristics"""
        num_bookings = np.random.randint(3, 15)
        avg_booking_value = np.random.uniform(400, 1000)

        return {
            'num_bookings': num_bookings,
            'total_spent': num_bookings * avg_booking_value,
            'price_sensitivity_score': np.random.uniform(70, 95),
            'complaints_count': np.random.randint(0, 4),
            'preferred_payment': np.random.choice(['bKash', 'Nagad', 'Cash'], p=[0.4, 0.4, 0.2]),
            'last_booking_date': self._random_date(days_back=50),
            'favorite_service': np.random.choice(['Electrical', 'Plumbing', 'Cleaning']),
            'segment_true': 'Price-Sensitive'
        }

    def _quality_focused_customer(self):
        """Generate quality-focused customer characteristics"""
        num_bookings = np.random.randint(8, 25)
        avg_booking_value = np.random.uniform(1200, 2800)

        return {
            'num_bookings': num_bookings,
            'total_spent': num_bookings * avg_booking_value,
            'price_sensitivity_score': np.random.uniform(25, 55),
            'complaints_count': np.random.randint(3, 10),
            'preferred_payment': np.random.choice(['Bank Card', 'bKash'], p=[0.6, 0.4]),
            'last_booking_date': self._random_date(days_back=40),
            'favorite_service': np.random.choice(list(self.service_categories.keys())),
            'segment_true': 'Quality-Focused'
        }

    def _occasional_customer(self):
        """Generate occasional customer characteristics"""
        num_bookings = np.random.randint(1, 6)
        avg_booking_value = np.random.uniform(500, 1800)

        return {
            'num_bookings': num_bookings,
            'total_spent': num_bookings * avg_booking_value,
            'price_sensitivity_score': np.random.uniform(40, 80),
            'complaints_count': np.random.randint(0, 2),
            'preferred_payment': np.random.choice(['bKash', 'Cash', 'Nagad'], p=[0.4, 0.3, 0.3]),
            'last_booking_date': self._random_date(days_back=90),
            'favorite_service': np.random.choice(list(self.service_categories.keys())),
            'segment_true': 'Occasional'
        }

    def _random_date(self, days_back=365):
        """
        Generate random date within specified days back from now

        Args:
            days_back: Maximum days in the past

        Returns:
            datetime object
        """
        days_ago = np.random.randint(1, days_back)
        return datetime.now() - timedelta(days=days_ago)

    def generate_booking_history(self, customers_df, bookings_per_customer=None):
        """
        Generate detailed booking history for customers

        Args:
            customers_df: DataFrame with customer data
            bookings_per_customer: Average bookings per customer (uses actual if None)

        Returns:
            DataFrame with booking history
        """
        bookings = []

        for _, customer in customers_df.iterrows():
            num_bookings = customer['num_bookings']

            for booking_idx in range(num_bookings):
                # Generate booking
                service = np.random.choice(list(self.service_categories.keys()))
                service_price_range = self.service_categories[service]

                # Price variation based on customer segment
                if 'High-Value' in str(customer.get('segment_true', '')):
                    price_factor = np.random.uniform(0.9, 1.3)
                elif 'Price-Sensitive' in str(customer.get('segment_true', '')):
                    price_factor = np.random.uniform(0.6, 0.9)
                else:
                    price_factor = np.random.uniform(0.8, 1.1)

                booking_amount = service_price_range['avg'] * price_factor

                # Random booking date
                days_ago = np.random.randint(
                    max(1, customer['days_since_last_booking'] - 100),
                    customer['days_since_last_booking'] + 30
                )
                booking_date = datetime.now() - timedelta(days=days_ago)

                booking = {
                    'booking_id': f"BKG_{len(bookings):08d}",
                    'customer_id': customer['customer_id'],
                    'booking_date': booking_date,
                    'service_category': service,
                    'amount': round(booking_amount, 2),
                    'payment_method': customer['preferred_payment'],
                    'status': np.random.choice(['Completed', 'Cancelled'], p=[0.92, 0.08]),
                    'rating': np.random.choice([1, 2, 3, 4, 5], p=[0.02, 0.05, 0.13, 0.35, 0.45]),
                    'city': customer['city']
                }

                bookings.append(booking)

        return pd.DataFrame(bookings)

    def add_noise(self, df, noise_level=0.05):
        """
        Add realistic noise to the dataset

        Args:
            df: Input DataFrame
            noise_level: Amount of noise to add (0-1)

        Returns:
            DataFrame with noise added
        """
        df_noisy = df.copy()

        # Add noise to numeric columns
        numeric_cols = ['avg_spent', 'num_bookings', 'price_sensitivity_score', 'complaints_count']

        for col in numeric_cols:
            if col in df_noisy.columns:
                noise = np.random.normal(0, df_noisy[col].std() * noise_level, len(df_noisy))
                df_noisy[col] = df_noisy[col] + noise
                df_noisy[col] = df_noisy[col].clip(lower=0)  # Ensure non-negative

        return df_noisy


def generate_sheba_dataset(n_customers=10000, include_bookings=False, save_path=None):
    """
    Convenience function to generate complete Sheba customer dataset

    Args:
        n_customers: Number of customers to generate
        include_bookings: Whether to generate booking history
        save_path: Path to save CSV files (optional)

    Returns:
        Dictionary with 'customers' DataFrame and optionally 'bookings' DataFrame
    """
    generator = ShebaCustomerDataGenerator()

    print(f"Generating {n_customers} customer records...")
    customers_df = generator.generate_customers(n_customers)

    result = {'customers': customers_df}

    if include_bookings:
        print("Generating booking history...")
        bookings_df = generator.generate_booking_history(customers_df)
        result['bookings'] = bookings_df

    if save_path:
        customers_path = f"{save_path}/customers.csv"
        customers_df.to_csv(customers_path, index=False)
        print(f"Customers saved to {customers_path}")

        if include_bookings:
            bookings_path = f"{save_path}/bookings.csv"
            bookings_df.to_csv(bookings_path, index=False)
            print(f"Bookings saved to {bookings_path}")

    print("\nDataset generation complete!")
    print(f"Total customers: {len(customers_df)}")
    if include_bookings:
        print(f"Total bookings: {len(bookings_df)}")

    return result


if __name__ == "__main__":
    # Example usage
    data = generate_sheba_dataset(n_customers=10000, include_bookings=True, save_path="data")

    print("\nCustomer DataFrame preview:")
    print(data['customers'].head())

    print("\nSegment distribution:")
    print(data['customers']['segment_true'].value_counts())
