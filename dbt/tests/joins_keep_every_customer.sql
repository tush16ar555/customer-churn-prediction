-- Fails if building the star schema and joining it back loses or adds customers or churners.
with raw as (
    select count(*) as n, count(*) filter (where Churn = 'Yes') as churned
    from {{ source('raw', 'telco_customer_churn') }}
), features as (
    select count(*) as n, count(*) filter (where is_churned) as churned
    from {{ ref('churn_features') }}
)
select * from raw, features
where raw.n <> features.n or raw.churned <> features.churned
