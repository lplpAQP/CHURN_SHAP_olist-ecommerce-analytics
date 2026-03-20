# UTF-8 Encoding Fix for Reviews Table

One of the Olist source files, olist_order_reviews_dataset.csv, had a UTF-8 encoding issue during the PostgreSQL import step. To resolve it, the file was re-saved in UTF-8 format using PowerShell before loading it into the database.

# PowerShell fix
Get-Content "C:\User\<your_path>\olist\olist_order_reviews_dataset.csv" |
Set-Content -Encoding UTF8 "C:\User\<your_path>\olist\olist_order_reviews_dataset_utf8.csv"

# PostgreSQL Tool import 
\copy order_reviews
FROM 'C:\User\<your_path>/olist/olist_order_reviews_dataset_utf8.csv'
WITH (FORMAT csv, HEADER true);