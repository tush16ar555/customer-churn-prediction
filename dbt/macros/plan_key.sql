{% macro plan_columns() %}
    {{ return(['contract_type', 'internet_type', 'has_phone', 'has_multiple_lines',
               'has_online_security', 'has_online_backup', 'has_device_protection',
               'has_tech_support', 'has_streaming_tv', 'has_streaming_movies']) }}
{% endmacro %}

{% macro plan_key() %}
    md5(concat_ws('|', {{ plan_columns() | join(', ') }}))
{% endmacro %}
