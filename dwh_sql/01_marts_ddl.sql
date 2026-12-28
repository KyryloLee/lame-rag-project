-- Star-schema marts. Primary keys enforce one row per business entity,
-- which is the guarantee the semantic layer relies on to prevent fact fan-out.

CREATE OR REPLACE TABLE dim_products (
    product_id VARCHAR PRIMARY KEY,
    product_name VARCHAR NOT NULL,
    category VARCHAR NOT NULL,
    unit_price DOUBLE NOT NULL,
    unit_cost DOUBLE NOT NULL,
    launch_date DATE NOT NULL,
    warranty_policy_code VARCHAR NOT NULL,
    recall_bulletin_code VARCHAR
);

CREATE OR REPLACE TABLE dim_customers (
    customer_id VARCHAR PRIMARY KEY,
    customer_name VARCHAR NOT NULL,
    region VARCHAR NOT NULL,
    segment VARCHAR NOT NULL,
    signup_date DATE NOT NULL
);

CREATE OR REPLACE TABLE fact_orders (
    order_id VARCHAR PRIMARY KEY,
    customer_id VARCHAR NOT NULL,
    product_id VARCHAR NOT NULL,
    order_date TIMESTAMP NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price DOUBLE NOT NULL,
    discount_amount DOUBLE NOT NULL,
    net_revenue DOUBLE NOT NULL,
    cost DOUBLE NOT NULL,
    status VARCHAR NOT NULL,
    channel VARCHAR NOT NULL,
    batch_code VARCHAR,
    warranty_registered_at TIMESTAMP,
    order_year INTEGER NOT NULL,
    order_month INTEGER NOT NULL
);

CREATE OR REPLACE TABLE fact_warranty_claims (
    claim_id VARCHAR PRIMARY KEY,
    order_id VARCHAR NOT NULL,
    customer_id VARCHAR NOT NULL,
    product_id VARCHAR NOT NULL,
    claim_date TIMESTAMP NOT NULL,
    failure_code VARCHAR NOT NULL,
    batch_code VARCHAR,
    repair_cost DOUBLE NOT NULL,
    resolution_days INTEGER NOT NULL,
    status VARCHAR NOT NULL,
    claim_year INTEGER NOT NULL,
    claim_month INTEGER NOT NULL
);
