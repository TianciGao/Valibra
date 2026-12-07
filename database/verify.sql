\set ON_ERROR_STOP on

DO $verify$
DECLARE
    expected text[] := ARRAY[
        'archeology_scan', 'cold_chain_pharma_compliance', 'cross_border',
        'crypto_exchange', 'cybermarket_pattern', 'disaster_relief',
        'exchange_traded_funds', 'fake_account', 'households', 'hulushows',
        'insider_trading', 'labor_certification_applications', 'mental_health',
        'museum_artifact', 'organ_transplant', 'planets_data', 'polar_equipment',
        'reverse_logistics', 'robot_fault_prediction', 'solar_panel',
        'sports_events', 'virtual_idol'
    ];
    missing text[];
BEGIN
    SELECT array_agg(db ORDER BY db)
      INTO missing
      FROM unnest(expected) AS names(db)
     WHERE NOT EXISTS (
           SELECT 1 FROM pg_database
            WHERE datname::text = names.db AND datallowconn AND NOT datistemplate
     );

    IF missing IS NOT NULL THEN
        RAISE EXCEPTION 'Missing or unavailable Full databases: %', missing;
    END IF;
    RAISE NOTICE 'Full benchmark databases present: % of %', cardinality(expected), cardinality(expected);
END
$verify$;
