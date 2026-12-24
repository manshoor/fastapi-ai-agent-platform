-- Runs after the dump, in the same transaction, so the database is either empty or safe.
-- scripts/prod_restore.py and the weekly restore test use it. Plain SQL only: the tests
-- run this file as it is. Names are schema-qualified because pg_dump empties search_path.

-- The restored rows must be the manifest's, before anything here changes them.
DO $$
DECLARE
    expected record;
    found bigint;
BEGIN
    FOR expected IN
        SELECT key, value::bigint AS rows
        FROM json_each_text(current_setting('restore.expected')::json)
    LOOP
        EXECUTE format('SELECT count(*) FROM public.%I', expected.key) INTO found;
        IF found <> expected.rows THEN
            RAISE EXCEPTION 'table % has % rows, the manifest says %',
                expected.key, found, expected.rows;
        END IF;
    END LOOP;
END $$;

-- RAG and the assistant do not run in production, so nothing here neutralises them.
DO $$
BEGIN
    IF EXISTS (SELECT FROM public.rag_documents)
        OR EXISTS (SELECT FROM public.rag_chunks)
        OR EXISTS (SELECT FROM public.rag_graph_nodes)
        OR EXISTS (SELECT FROM public.rag_graph_edges)
        OR EXISTS (SELECT FROM public.rag_outbox)
        OR EXISTS (SELECT FROM public.rag_outbox_deliveries)
        OR EXISTS (SELECT FROM public.rag_connector_runs)
        OR EXISTS (SELECT FROM public.rag_queries)
        OR EXISTS (SELECT FROM public.buildings)
        OR EXISTS (SELECT FROM public.apartments)
        OR EXISTS (SELECT FROM public.memberships)
        OR EXISTS (SELECT FROM public.devices)
        OR EXISTS (SELECT FROM public.bookings)
        OR EXISTS (SELECT FROM public.tickets)
        OR EXISTS (SELECT FROM public.assistant_turns)
        OR EXISTS (SELECT FROM public.pending_actions)
        OR EXISTS (SELECT FROM public.assistant_tool_calls)
        OR EXISTS (SELECT FROM public.totp_credentials)
        OR EXISTS (SELECT FROM public.assistant_memories)
        OR EXISTS (SELECT FROM public.assistant_memory_writes)
    THEN
        RAISE EXCEPTION 'the dump holds RAG or assistant data, which production does not run';
    END IF;
END $$;

-- A rewrite whose provider call had started may have been paid for: never send it again.
UPDATE public.ai_jobs
SET status = 'needs_reconciliation', error_code = 'restored_call_unknown',
    finished_at = now(), updated_at = now(), content_expires_at = now() + interval '7 days',
    lease_token = NULL, lease_expires_at = NULL
WHERE status = 'calling'
    OR (status IN ('pending', 'leased') AND provider_started_at IS NOT NULL);

-- The rest may have run after the dump was taken: they fail, and the user can ask again.
UPDATE public.ai_jobs
SET status = 'failed', error_code = 'restored',
    finished_at = now(), updated_at = now(), content_expires_at = now() + interval '7 days',
    lease_token = NULL, lease_expires_at = NULL
WHERE status IN ('pending', 'leased');

UPDATE public.ai_jobs SET admission_released_at = now() WHERE admission_released_at IS NULL;

DELETE FROM public.ai_outbox WHERE published_at IS NULL;

-- Old mail must not go out. Codes and logins may have been used or revoked since the dump.
DELETE FROM public.email_outbox WHERE sent_at IS NULL;
DELETE FROM public.email_tokens;
DELETE FROM public.refresh_tokens;
UPDATE public.invites SET revoked_at = now() WHERE used_at IS NULL AND revoked_at IS NULL;
