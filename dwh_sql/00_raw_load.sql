-- Load generated source CSVs into a temporary staging DuckDB database.
-- {{SEED_DIR}} is substituted with the absolute path to data/seed by rag.dwh.etl.
-- Column types are explicit so CSV parsing never depends on type sniffing.

CREATE OR REPLACE TABLE raw_products AS
SELECT * FROM read_csv('{{SEED_DIR}}/products.csv',
    header = true, delim = ',', auto_detect = false,
    columns = {
        'product_id': 'VARCHAR',
        'product_name': 'VARCHAR',
        'category': 'VARCHAR',
        'unit_price': 'DOUBLE',
        'unit_cost': 'DOUBLE',
        'launch_date': 'DATE',
        'warranty_policy_code': 'VARCHAR',
        'recall_bulletin_code': 'VARCHAR'
    });

CREATE OR REPLACE TABLE raw_customers AS
SELECT * FROM read_csv('{{SEED_DIR}}/customers.csv',
    header = true, delim = ',', auto_detect = false,
    columns = {
        'customer_id': 'VARCHAR',
        'customer_name': 'VARCHAR',
        'region': 'VARCHAR',
        'segment': 'VARCHAR',
        'signup_date': 'DATE'
    });

CREATE OR REPLACE TABLE raw_orders AS
SELECT * FROM read_csv('{{SEED_DIR}}/orders.csv',
    header = true, delim = ',', auto_detect = false,
    columns = {
        'order_id': 'VARCHAR',
        'customer_id': 'VARCHAR',
        'product_id': 'VARCHAR',
        'order_date': 'TIMESTAMP',
        'quantity': 'INTEGER',
        'unit_price': 'DOUBLE',
        'discount_amount': 'DOUBLE',
        'net_revenue': 'DOUBLE',
        'cost': 'DOUBLE',
        'status': 'VARCHAR',
        'channel': 'VARCHAR',
        'batch_code': 'VARCHAR',
        'warranty_registered_at': 'TIMESTAMP'
    });

CREATE OR REPLACE TABLE raw_warranty_claims AS
SELECT * FROM read_csv('{{SEED_DIR}}/warranty_claims.csv',
    header = true, delim = ',', auto_detect = false,
    columns = {
        'claim_id': 'VARCHAR',
        'order_id': 'VARCHAR',
        'customer_id': 'VARCHAR',
        'product_id': 'VARCHAR',
        'claim_date': 'TIMESTAMP',
        'failure_code': 'VARCHAR',
        'batch_code': 'VARCHAR',
        'repair_cost': 'DOUBLE',
        'resolution_days': 'INTEGER',
        'status': 'VARCHAR'
    });
