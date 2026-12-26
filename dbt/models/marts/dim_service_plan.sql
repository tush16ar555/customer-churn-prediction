-- Each distinct bundle of services and contract, with a hashed key.
select distinct
    {{ plan_key() }} as plan_key,
    {{ plan_columns() | join(', ') }}
from {{ ref('stg_customers') }}
