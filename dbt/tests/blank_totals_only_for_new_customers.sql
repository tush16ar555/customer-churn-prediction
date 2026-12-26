-- Staging turns a blank TotalCharges into 0. That is only right for customers with no tenure.
select customerID
from {{ source('raw', 'telco_customer_churn') }}
where trim(TotalCharges) = '' and cast(tenure as integer) > 0
