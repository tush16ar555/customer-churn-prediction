-- Who the customer is.
select customer_id, gender, is_senior, has_partner, has_dependents
from {{ ref('stg_customers') }}
