-- =============================================================================
-- Day 16: PostgreSQL Setup & Least-Privilege Read-Only User
-- =============================================================================
-- Database schema matches Day 3 (`day3/data/vendor_payments.csv` and `day3/queries.sql`).
--
-- IMPORTANT SECURITY NOTES:
-- 1. Replace 'CHANGE_ME_STRONG_PASSWORD' before executing in PostgreSQL.
-- 2. NEVER commit real passwords to Git.
-- 3. NEVER connect the Text-to-SQL agent using `postgres` or any superuser/admin role.
--
-- Windows PowerShell Setup Steps (PostgreSQL 18 example):
--   Step 1: Create database (run once as admin):
--     & "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U postgres -c "CREATE DATABASE bootcamp_day16;"
--
--   Step 2: Run this script against `bootcamp_day16`:
--     & "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U postgres -d bootcamp_day16 -f "day16\setup_readonly.sql"
--
--   Step 3: Configure `day16\.env` with the read-only role:
--     DB_BACKEND=postgres
--     DATABASE_URL=postgresql://readonly_analyst:YOUR_STRONG_PASSWORD@localhost:5432/bootcamp_day16
-- =============================================================================

-- 1. Create the Day 3 `vendor_payments` table
CREATE TABLE IF NOT EXISTS public.vendor_payments (
    vendor_id      INTEGER        NOT NULL,
    vendor_name    VARCHAR(255)   NOT NULL,
    invoice_number VARCHAR(50)    NOT NULL PRIMARY KEY,
    invoice_date   DATE           NOT NULL,
    payment_date   DATE           NOT NULL,
    amount         NUMERIC(12, 2) NOT NULL CHECK (amount >= 0),
    status         VARCHAR(20)    NOT NULL CHECK (status IN ('Paid', 'Pending'))
);

-- 2. Seed exact records from day3/data/vendor_payments.csv (idempotent)
--    Alternatively, load directly from CSV using psql:
--    \copy public.vendor_payments(vendor_id, vendor_name, invoice_number, invoice_date, payment_date, amount, status) FROM 'C:/Users/HP/OneDrive/Desktop/ai-studio-bootcamp/day3/data/vendor_payments.csv' WITH (FORMAT csv, HEADER true);
INSERT INTO public.vendor_payments
    (vendor_id, vendor_name, invoice_number, invoice_date, payment_date, amount, status)
VALUES
    (101, 'ABC Traders', 'INV001', '2026-01-01', '2026-01-10', 5000.00, 'Paid'),
    (102, 'XYZ Stores',  'INV002', '2026-01-05', '2026-01-20', 7500.00, 'Paid'),
    (103, 'ABC Traders', 'INV003', '2026-01-08', '2026-01-15', 3000.00, 'Pending')
ON CONFLICT (invoice_number) DO NOTHING;

-- 3. Create a dedicated, least-privilege read-only role
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'readonly_analyst') THEN
        CREATE ROLE readonly_analyst WITH
            LOGIN
            PASSWORD 'CHANGE_ME_STRONG_PASSWORD'
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOINHERIT
            NOREPLICATION
            NOBYPASSRLS;
    END IF;
END
$$;

-- 4. Lock down default PUBLIC access and grant ONLY SELECT on approved table
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON TABLE public.vendor_payments FROM PUBLIC;

GRANT CONNECT ON DATABASE bootcamp_day16 TO readonly_analyst;
GRANT USAGE ON SCHEMA public TO readonly_analyst;
GRANT SELECT ON TABLE public.vendor_payments TO readonly_analyst;

-- Explicitly revoke any write privileges (defense-in-depth)
REVOKE INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER
    ON TABLE public.vendor_payments FROM readonly_analyst;

-- Ensure any future tables are NOT automatically accessible unless explicitly granted
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    REVOKE ALL ON TABLES FROM readonly_analyst;

-- 5. Enforce session-level safety defaults on the read-only role
ALTER ROLE readonly_analyst SET default_transaction_read_only = on;
ALTER ROLE readonly_analyst SET statement_timeout = '5s';
ALTER ROLE readonly_analyst SET lock_timeout = '2s';
ALTER ROLE readonly_analyst SET idle_in_transaction_session_timeout = '10s';

-- =============================================================================
-- Verification Commands (run as readonly_analyst after setup):
--   & "C:\Program Files\PostgreSQL\18\bin\psql.exe" "postgresql://readonly_analyst:YOUR_STRONG_PASSWORD@localhost:5432/bootcamp_day16"
--
-- Expected PASS:
--   SELECT * FROM public.vendor_payments LIMIT 10;
--
-- Expected FAIL (permission denied / read-only transaction):
--   DELETE FROM public.vendor_payments WHERE status = 'Pending';
--   INSERT INTO public.vendor_payments VALUES (104, 'Test', 'INV999', '2026-02-01', '2026-02-02', 100, 'Paid');
--   CREATE TABLE public.should_fail (id INT);
--   DROP TABLE public.vendor_payments;
-- =============================================================================
