-- Populate conformed dimensions and fact tables from raw staging tables.
-- Grain: dim_products (1/product), dim_customers (1/customer),
--        fact_orders (1/order), fact_warranty_claims (1/claim).

INSERT INTO dim_products
SELECT product_id, product_name, category, unit_price, unit_cost,
       launch_date, warranty_policy_code, recall_bulletin_code
FROM raw_products;

INSERT INTO dim_customers
SELECT customer_id, customer_name, region, segment, signup_date
FROM raw_customers;

INSERT INTO fact_orders
SELECT o.order_id, o.customer_id, o.product_id, o.order_date,
       o.quantity, o.unit_price, o.discount_amount,
       ROUND(o.quantity * p.unit_price - o.discount_amount, 2) AS net_revenue,
       ROUND(o.quantity * p.unit_cost, 2) AS cost,
       o.status, o.channel, o.batch_code, o.warranty_registered_at,
       CAST(YEAR(o.order_date) AS INTEGER) AS order_year,
       CAST(MONTH(o.order_date) AS INTEGER) AS order_month
FROM raw_orders o
JOIN raw_products p ON p.product_id = o.product_id;

INSERT INTO fact_warranty_claims
SELECT claim_id, order_id, customer_id, product_id, claim_date,
       failure_code, batch_code, repair_cost, resolution_days, status,
       CAST(YEAR(claim_date) AS INTEGER) AS claim_year,
       CAST(MONTH(claim_date) AS INTEGER) AS claim_month
FROM raw_warranty_claims;
