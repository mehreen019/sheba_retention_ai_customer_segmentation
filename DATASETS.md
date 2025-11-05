# Credible Customer Datasets for Segmentation & Churn Analysis

This document provides a curated list of publicly available datasets suitable for customer segmentation, churn prediction, and behavioral analysis. These datasets can be used as alternatives or complements to the synthetic data generator.

---

## <¯ Recommended Primary Datasets

### 1. UCI Online Retail Dataset (P Most Popular)

**Description**: Transactional data from a UK-based online retailer spanning December 2010 to December 2011.

- **URL**: https://archive.ics.uci.edu/dataset/352/online+retail
- **Size**: 541,909 transactions
- **Features**: 8 columns
  - InvoiceNo: Invoice number (unique per transaction)
  - StockCode: Product code
  - Description: Product name
  - Quantity: Quantity purchased
  - InvoiceDate: Invoice date and time
  - UnitPrice: Unit price in sterling
  - CustomerID: Customer identifier
  - Country: Customer country

**License**: Creative Commons Attribution 4.0 International (CC BY 4.0)

**Use Cases**:
- RFM (Recency, Frequency, Monetary) analysis
- Customer segmentation
- Market basket analysis
- Purchase pattern analysis

**Citation**:
Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository.

**Why It's Great**:
-  Real-world e-commerce data
-  Large dataset with diverse customers
-  Free and unrestricted commercial use
-  Well-documented and widely used in research
-  Perfect for RFM analysis and segmentation

---

### 2. UCI Wholesale Customers Dataset

**Description**: Annual spending data from clients of a wholesale distributor across different product categories.

- **URL**: https://archive.ics.uci.edu/ml/datasets/wholesale+customers
- **Size**: 440 instances
- **Features**: 8 columns
  - Fresh: Annual spending on fresh products
  - Milk: Annual spending on milk products
  - Grocery: Annual spending on grocery products
  - Frozen: Annual spending on frozen products
  - Detergents_Paper: Annual spending on detergents and paper
  - Delicatessen: Annual spending on delicatessen products
  - Channel: Customer channel (Horeca/Retail)
  - Region: Customer region

**License**: CC BY 4.0

**Use Cases**:
- B2B customer segmentation
- Spending pattern analysis
- Channel-based segmentation

**Why It's Great**:
-  Clean, pre-processed data
-  Perfect for K-Means clustering tutorials
-  Multiple spending categories
-  Small size, easy to work with

---

## =Ê Kaggle Datasets

### 3. Online Retail Customer Churn Dataset (2024)

**Description**: Recent dataset specifically designed for customer churn analysis in online retail.

- **URL**: https://www.kaggle.com/datasets/hassaneskikri/online-retail-customer-churn-dataset
- **Released**: February 2024
- **Features**: Customer behavior metrics optimized for churn prediction

**Use Cases**:
- Churn prediction modeling
- Customer retention analysis
- Behavioral pattern identification

**Requirements**: Kaggle account (free)

---

### 4. Customer Churn Dataset for Retail Industry (2024)

**Description**: Comprehensive retail customer churn dataset with modern features.

- **URL**: https://www.kaggle.com/datasets/nastaranzandi/customer-churn-dataset-for-a-retail-industry
- **Released**: August 2024
- **Industry Focus**: Retail sector

**Use Cases**:
- Retail-specific churn prediction
- Segment-based retention strategies
- Industry benchmarking

**Requirements**: Kaggle account (free)

---

### 5. E-commerce Customer Behavior Dataset

**Description**: Comprehensive dataset covering various aspects of e-commerce customer behavior.

- **URL**: https://www.kaggle.com/datasets/uom190346a/e-commerce-customer-behavior-dataset
- **Features**: Demographics, browsing history, purchase patterns, engagement metrics

**Use Cases**:
- Behavioral segmentation
- User journey analysis
- Conversion optimization

**Requirements**: Kaggle account (free)

---

### 6. Customer Segmentation Dataset

**Description**: Pre-cleaned dataset optimized for unsupervised learning and segmentation.

- **URL**: https://www.kaggle.com/datasets/yasserh/customer-segmentation-dataset
- **Released**: January 2022
- **Focus**: Online retail customer segmentation

**Use Cases**:
- K-Means clustering practice
- Unsupervised learning projects
- Segmentation strategy development

**Requirements**: Kaggle account (free)

---

### 7. E-commerce Customer Churn Analysis and Prediction

**Description**: Dataset with features engineered for churn analysis and prediction.

- **URL**: https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction
- **Released**: January 2021

**Use Cases**:
- Churn prediction
- Feature engineering practice
- ML model comparison

**Requirements**: Kaggle account (free)

---

## <“ Additional Open Datasets

### 8. REES46 E-commerce Behavior Datasets

**Description**: Free datasets with detailed behavior of e-commerce users from different retail categories.

- **URL**: https://rees46.com/en/datasets
- **Features**:
  - User click streams
  - Purchase history
  - Session data
  - Product interactions

**Use Cases**:
- Neural network training
- Recommendation systems
- Behavioral analysis
- Session-based models

**Why It's Great**:
-  Real e-commerce behavior data
-  Multiple retailer categories
-  Session-level granularity
-  Free for research

---

### 9. E-commerce Customer Behaviour Dataset (GitHub - Gretel AI)

**Description**: Synthetic dataset created by Gretel AI for educational purposes.

- **URL**: https://github.com/paulsamuel-w-e/E-commerce-Customer-Behaviour-Dataset
- **Features**:
  - Demographics
  - Browsing history
  - Purchase history
  - Product reviews
  - Customer feedback

**License**: CC BY 4.0

**Use Cases**:
- Educational projects
- Algorithm testing
- Proof-of-concept development

**Why It's Great**:
-  Synthetic but realistic
-  No privacy concerns
-  Well-structured
-  GitHub-hosted (easy access)

---

### 10. Mendeley Data - E-commerce User Activities

**Description**: Real user activity data collected from an e-shop with multi-variant UI.

- **URL**: https://data.mendeley.com/datasets/pvh7jcryx2/1
- **Period**: 2023-04-01 to 2023-07-15
- **Features**: User sessions, clicks, purchases, UI variants

**Use Cases**:
- A/B testing analysis
- User behavior studies
- Conversion optimization

---

## < API-Based Data Sources

### 11. AWS Open Data - Amazon Customer Reviews

**Description**: Large-scale dataset of Amazon customer reviews.

- **URL**: https://registry.opendata.aws/amazon-reviews/
- **Size**: 100+ million reviews
- **Features**: Review text, ratings, product info, customer metadata

**Use Cases**:
- Sentiment analysis
- Customer satisfaction scoring
- Product quality assessment
- Review-based segmentation

**Requirements**: AWS account (data access is free)

**Note**: Requires data processing skills (Spark/AWS tools recommended)

---

## =Ý Dataset Comparison Table

| Dataset | Size | Real/Synthetic | License | Best For | Difficulty |
|---------|------|----------------|---------|----------|------------|
| UCI Online Retail | 541K | Real | CC BY 4.0 | Segmentation, RFM | Easy |
| UCI Wholesale | 440 | Real | CC BY 4.0 | Learning, B2B | Easy |
| Kaggle Churn (2024) | Varies | Real | Varies | Churn prediction | Medium |
| E-commerce Behavior | Varies | Real | Varies | Behavioral analysis | Medium |
| REES46 | Large | Real | Free | Neural nets, Rec. | Medium |
| Gretel AI | Custom | Synthetic | CC BY 4.0 | Education, POC | Easy |
| AWS Amazon Reviews | 100M+ | Real | Free | NLP, Sentiment | Hard |

---

## =à How to Use These Datasets

### For UCI Datasets

```python
import pandas as pd

# Option 1: Direct download
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
df = pd.read_excel(url)

# Option 2: Download first, then load
df = pd.read_excel('Online Retail.xlsx')
```

### For Kaggle Datasets

```bash
# Install Kaggle CLI
pip install kaggle

# Configure API credentials (get from kaggle.com/account)
mkdir ~/.kaggle
# Copy kaggle.json to ~/.kaggle/

# Download dataset
kaggle datasets download -d hassaneskikri/online-retail-customer-churn-dataset

# Unzip
unzip online-retail-customer-churn-dataset.zip
```

### For GitHub Datasets

```bash
# Clone repository
git clone https://github.com/paulsamuel-w-e/E-commerce-Customer-Behaviour-Dataset.git

# Or download directly
wget https://raw.githubusercontent.com/[username]/[repo]/main/data.csv
```

---

## = Data Preprocessing for Sheba Model

When using external datasets, transform them to match the required format:

```python
import pandas as pd
import numpy as np

def prepare_for_sheba_model(df):
    """
    Transform external dataset to Sheba model format

    Required columns:
    - avg_spent
    - num_bookings
    - price_sensitivity_score
    - complaints_count
    """

    # Example transformation for UCI Online Retail
    customer_features = df.groupby('CustomerID').agg({
        'InvoiceNo': 'count',  # num_bookings
        'UnitPrice': 'mean',    # avg_spent
        'Quantity': 'std'       # for price_sensitivity
    }).reset_index()

    customer_features.columns = ['customer_id', 'num_bookings', 'avg_spent', 'price_var']

    # Calculate price sensitivity (high variance = more sensitive)
    customer_features['price_sensitivity_score'] = (
        (customer_features['price_var'] - customer_features['price_var'].min()) /
        (customer_features['price_var'].max() - customer_features['price_var'].min()) * 100
    )

    # Estimate complaints (synthetic - replace with real data if available)
    customer_features['complaints_count'] = np.random.poisson(
        lam=0.5, size=len(customer_features)
    )

    return customer_features[['customer_id', 'avg_spent', 'num_bookings',
                              'price_sensitivity_score', 'complaints_count']]

# Usage
df = pd.read_excel('Online Retail.xlsx')
df_cleaned = df.dropna(subset=['CustomerID'])
customer_data = prepare_for_sheba_model(df_cleaned)

# Now use with Sheba model
from src.models.customer_segmentation import CustomerSegmentation

model = CustomerSegmentation(n_clusters=5)
model.fit(customer_data)
```

---

## <“ Dataset Selection Guide

### Choose UCI Online Retail if:
-  You want real e-commerce transaction data
-  You need to practice RFM analysis
-  You want unrestricted commercial use
-  You're building a retail/e-commerce solution

### Choose UCI Wholesale if:
-  You're learning K-Means clustering
-  You want a small, clean dataset
-  You're focusing on B2B segmentation
-  You need quick prototyping

### Choose Kaggle datasets if:
-  You need pre-processed churn data
-  You want recent (2024) data
-  You need specific industry focus
-  You're comfortable with Kaggle platform

### Choose REES46 if:
-  You need session-level behavioral data
-  You're building recommendation systems
-  You want neural network training data
-  You need clickstream analysis

### Choose Synthetic Generator (included) if:
-  You need Bangladesh-specific patterns
-  You want bKash/Nagad payment data
-  You need customizable data volume
-  You have privacy/compliance concerns

---

## =Ú Additional Resources

### Research Papers Using These Datasets

1. **Online Retail Dataset**
   - "An Exploration of Clustering Algorithms for Customer Segmentation in the UK Retail Market" (2024)
   - arXiv: https://arxiv.org/abs/2402.04103

2. **Customer Segmentation Methods**
   - Harvard Business Review: Customer Retention Economics
   - Multiple academic papers on RFM analysis

### Tutorials & Guides

1. **RFM Analysis with UCI Dataset**
   - Medium: https://medium.com/@zargi.teddy7/a-comparative-study-of-k-means-clustering-and-rule-based-segmentation

2. **Customer Segmentation Projects**
   - GitHub: https://github.com/danieltlo/Customer_Segmentation
   - GitHub: https://github.com/nelsoncardenas/Customer-segmentation-on-Online-Retail-Data-Set

---

## – Legal & Ethical Considerations

### License Compliance
- **CC BY 4.0**: Requires attribution only
- **Free for Research**: Check commercial use restrictions
- **Kaggle**: Review individual dataset licenses

### Data Privacy
- All recommended datasets are:
  -  Publicly available
  -  Anonymized (no PII)
  -  Legal for commercial use (with proper licensing)
  -  Ethically collected

### Best Practices
1. Always cite the dataset source
2. Check license before commercial deployment
3. Verify data collection was ethical
4. Consider data freshness for production use

---

## =€ Quick Start Recommendation

**For Sheba Retention AI Project, we recommend starting with:**

1. **Primary**: UCI Online Retail Dataset
   - Most similar to Sheba's use case
   - Real transactional data
   - Free commercial use
   - Well-documented

2. **Secondary**: Kaggle Customer Churn Dataset (2024)
   - Specifically designed for churn
   - Recent data
   - Good for model validation

3. **Backup**: Included Synthetic Generator
   - Perfect for demos and testing
   - Customizable for Bangladesh market
   - No privacy concerns

---

## =Þ Support & Questions

If you need help with:
- **Dataset access**: Check dataset URL and requirements
- **Data preprocessing**: See preprocessing examples above
- **API integration**: Refer to API documentation
- **License questions**: Contact dataset authors

---

**Last Updated**: January 2025
**Maintained By**: Sheba Retention AI Team

For updates or suggestions, please open an issue or submit a pull request.
