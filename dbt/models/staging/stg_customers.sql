-- One row per customer: typed columns, snake_case names, Yes/No turned into booleans.
-- "No internet service" and "No phone service" become false here; whether the customer
-- has the parent service at all is kept in has_phone and internet_type.
select
    customerID                                    as customer_id,
    gender,
    SeniorCitizen = '1'                           as is_senior,
    Partner = 'Yes'                               as has_partner,
    Dependents = 'Yes'                            as has_dependents,
    cast(tenure as integer)                       as tenure_months,
    PhoneService = 'Yes'                          as has_phone,
    MultipleLines = 'Yes'                         as has_multiple_lines,
    case InternetService when 'No' then 'None' else InternetService end as internet_type,
    OnlineSecurity = 'Yes'                        as has_online_security,
    OnlineBackup = 'Yes'                          as has_online_backup,
    DeviceProtection = 'Yes'                      as has_device_protection,
    TechSupport = 'Yes'                           as has_tech_support,
    StreamingTV = 'Yes'                           as has_streaming_tv,
    StreamingMovies = 'Yes'                       as has_streaming_movies,
    Contract                                      as contract_type,
    PaperlessBilling = 'Yes'                      as is_paperless,
    PaymentMethod                                 as payment_method,
    cast(MonthlyCharges as decimal(10, 2))        as monthly_charge,
    -- 11 customers in their first month have a blank total: nothing billed yet, so 0.
    coalesce(cast(nullif(trim(TotalCharges), '') as decimal(10, 2)), 0) as total_charged,
    Churn = 'Yes'                                 as is_churned
from {{ source('raw', 'telco_customer_churn') }}
