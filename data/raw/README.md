# Dataset Instructions

## Download the Online Retail Dataset

This project uses the **Online Retail Dataset** from Kaggle.

### Steps to Download:

1. Visit the Kaggle dataset page: https://www.kaggle.com/datasets/vijayuv/onlineretail

2. Sign in to your Kaggle account (or create one if you don't have one)

3. Click the "Download" button to download `Online Retail.xlsx`

4. Place the downloaded file in this directory (`data/raw/`)

### Alternative: Using Kaggle API

If you have the Kaggle API configured, you can download the dataset using:

```bash
kaggle datasets download -d vijayuv/onlineretail
unzip onlineretail.zip -d data/raw/
```

### Dataset Information

- **Name**: Online Retail Dataset
- **Format**: Excel (.xlsx)
- **Size**: ~18 MB
- **Rows**: ~540,000 transactions
- **Time Period**: December 2010 - December 2011
- **Source**: UCI Machine Learning Repository

### About the Dataset

This is a transnational dataset which contains all the transactions occurring between 01/12/2010 and 09/12/2011 for a UK-based and registered non-store online retail.

**Columns:**
- `InvoiceNo`: Invoice number (6-digit unique number)
- `StockCode`: Product code (5-digit unique number)
- `Description`: Product name
- `Quantity`: Quantities of each product per transaction
- `InvoiceDate`: Invoice date and time
- `UnitPrice`: Unit price in sterling
- `CustomerID`: Customer number (5-digit unique number)
- `Country`: Country name

The company mainly sells unique all-occasion gifts. Many customers of the company are wholesalers.
