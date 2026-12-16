# Exercises: 13.1 Multi-tenancy and tenant isolation

1. **Easy: tenancy ADR.** Choose pool, bridge or silo for each resource of the orders SaaS (database, object storage, search, cache, encryption keys) and record it in an ADR.
2. **Medium: RLS.** Add `tenant_id` and RLS policies to the orders tables, set the tenant per transaction, and write a test that runs every endpoint as two tenants.
3. **Medium: carry the context.** Make every job, cache key, storage path and log line carry the tenant, and make code without tenant context fail loudly.
4. **Hard: move a whale.** Script moving one tenant from the pooled database to its own database with export, copy, verification and a short write freeze. Measure the downtime.
