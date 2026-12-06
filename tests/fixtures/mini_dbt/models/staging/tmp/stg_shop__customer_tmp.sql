{%- set history_or_customer = 'customer_history'
    if var('shop__using_history', false)
    else 'customer' -%}
{{ fivetran_utils.union_data(table_identifier=history_or_customer) }}
