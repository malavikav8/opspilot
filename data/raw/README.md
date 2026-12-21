# Data Setup

This folder is intentionally empty in git. The Olist dataset is CC BY-NC-SA 4.0 and isn't redistributed from this repository.

## Get the data

1. Download from Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
   (requires a free Kaggle account, download via the browser)
2. Unzip into this folder, so it contains exactly these 9 files:
   - olist_orders_dataset.csv
   - olist_order_items_dataset.csv
   - olist_order_payments_dataset.csv
   - olist_order_reviews_dataset.csv
   - olist_customers_dataset.csv
   - olist_sellers_dataset.csv
   - olist_products_dataset.csv
   - product_category_name_translation.csv
   - olist_geolocation_dataset.csv

Or, if the Kaggle CLI is set up (`pip install kaggle`, token at `~/.kaggle/kaggle.json`):

```bash
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip
```

## Attribution

Olist Brazilian E-Commerce Public Dataset, provided by Olist via Kaggle, licensed CC BY-NC-SA 4.0. This project is a non-commercial portfolio demonstration.
