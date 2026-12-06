select customer_id, sum(amount) as revenue from {{ ref('int_shop__orders_enriched') }} group by 1
