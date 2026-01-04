# Customer Segmentation Analysis

## 📊 Project Overview

This portfolio project demonstrates customer segmentation analysis using RFM (Recency, Frequency, Monetary) metrics and K-means clustering on e-commerce transaction data. The analysis provides actionable insights for targeted marketing strategies and customer relationship management.

## 🎯 Business Value

Customer segmentation enables businesses to:
- **Identify high-value customers** for VIP treatment and retention programs
- **Target at-risk customers** with re-engagement campaigns
- **Optimize marketing spend** by tailoring messages to specific segments
- **Improve customer lifetime value** through personalized experiences
- **Increase conversion rates** with segment-specific strategies

## 📁 Project Structure

```
demo-customer-segmentation/
├── data/
│   ├── raw/              # Original dataset (Online Retail from Kaggle)
│   └── processed/        # Cleaned and processed data
├── notebooks/
│   └── customer_segmentation.ipynb  # Main analysis notebook
├── src/
│   ├── __init__.py
│   ├── data_processing.py    # Data cleaning functions
│   ├── rfm_analysis.py       # RFM metric calculations
│   └── clustering.py         # K-means clustering functions
├── requirements.txt      # Project dependencies
└── README.md            # Project documentation
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/neilSchroeder/demo-customer-segmentation.git
cd demo-customer-segmentation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the dataset:
   - Visit [Kaggle's Online Retail Dataset](https://www.kaggle.com/datasets/vijayuv/onlineretail)
   - Download `Online Retail.xlsx`
   - Place it in the `data/raw/` directory

### Usage

Open and run the Jupyter notebook:
```bash
jupyter notebook notebooks/customer_segmentation.ipynb
```

Or run the example script with sample data:
```bash
python example_usage.py
```

**Note**: The example script uses synthetic data for demonstration. For real insights, use the Jupyter notebook with the actual dataset.

## 📈 Analysis Workflow

1. **Data Loading & Cleaning**
   - Load e-commerce transaction data
   - Handle missing values and duplicates
   - Remove cancelled orders and invalid entries
   - Filter relevant date ranges

2. **RFM Metrics Calculation**
   - **Recency**: Days since last purchase
   - **Frequency**: Number of transactions
   - **Monetary**: Total spending amount

3. **Customer Segmentation**
   - Apply K-means clustering algorithm
   - Determine optimal number of clusters using elbow method
   - Assign customers to segments

4. **Visualization & Insights**
   - Cluster profiles and characteristics
   - 3D scatter plots of RFM metrics
   - Distribution analysis per segment
   - Business recommendations

## 📊 Key Insights

The analysis identifies distinct customer segments such as:

- **Champions**: High frequency, recent purchases, high spending
- **Loyal Customers**: Regular purchasers with good monetary value
- **At Risk**: Previously valuable customers who haven't purchased recently
- **Lost Customers**: Haven't made purchases in a long time
- **New Customers**: Recent first-time buyers

Each segment receives tailored business recommendations for engagement strategies.

## 🛠️ Technologies Used

- **Python**: Core programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Scikit-learn**: Machine learning (K-means clustering)
- **Matplotlib & Seaborn**: Data visualization
- **Jupyter**: Interactive analysis environment

## 📝 Notes for Freelance Clients

This project showcases:
- ✅ Clean, well-documented code with professional comments
- ✅ Modular structure for easy maintenance and extension
- ✅ Business-focused insights that drive action
- ✅ Reproducible analysis workflow
- ✅ Production-ready code patterns
- ✅ Clear visualizations for stakeholder presentations

## 🤝 Contributing

This is a portfolio project, but suggestions and feedback are welcome! Feel free to open an issue or submit a pull request.

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

**Neil Schroeder**

## 🙏 Acknowledgments

- Dataset provided by [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Online+Retail)
- Available on [Kaggle](https://www.kaggle.com/datasets/vijayuv/onlineretail)