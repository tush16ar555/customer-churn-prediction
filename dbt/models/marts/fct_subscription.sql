-- One row per customer's subscription: its plan, billing measures and churn outcome.
select
    customer_id,
    {{ plan_key() }} as plan_key,
    payment_method,
    is_paperless,
    tenure_months,
    monthly_charge,
    total_charged,
    is_churned
from {{ ref('stg_customers') }}
