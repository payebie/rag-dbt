select o.*, c.* from {{ ref('stg_shop__order') }} o join {{ ref('stg_shop__customer') }} c using (customer_id)
