-- The model's input: one row per customer, joined back from the star schema.
-- gender and is_senior are carried for the subgroup check only; train.py does not use them.
-- total_charged is left out because it is almost exactly tenure x monthly charge.
select
    f.customer_id,
    c.gender,
    c.is_senior,
    c.has_partner,
    c.has_dependents,
    p.contract_type,
    p.internet_type,
    p.has_phone,
    p.has_multiple_lines,
    p.has_online_security,
    p.has_online_backup,
    p.has_device_protection,
    p.has_tech_support,
    p.has_streaming_tv,
    p.has_streaming_movies,
    f.payment_method,
    f.is_paperless,
    f.tenure_months,
    f.monthly_charge,
    -- Current bill minus the average bill so far: positive means the price has gone up.
    case when f.tenure_months > 0
         then cast(f.monthly_charge - f.total_charged / f.tenure_months as double)
         else 0 end as charge_vs_average,
    f.is_churned
from {{ ref('fct_subscription') }} f
join {{ ref('dim_customer') }} c using (customer_id)
join {{ ref('dim_service_plan') }} p using (plan_key)
