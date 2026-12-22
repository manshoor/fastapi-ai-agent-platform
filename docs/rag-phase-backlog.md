# RAG phase backlog

Known faults in RAG and the assistant, and one sign-in fault that affects launch, most serious
first. Line numbers are from commit `58c6ff1`.

**Findings 1 and 2 must be fixed before `RAG_ENABLED` is turned on in production.**

The launch setup has RAG and the assistant off.

"Reproduced" means the fault was run on a local stack with the provider simulator.
"Read only" means it comes from reading the code.

## Must fix before RAG is on

### 1. Paid ingestion has no limit

- Where: `app/rag/documents.py:90-101,152-156`
- Case: the limits count only documents that exist now. Deleting a document frees its place,
  so one account can keep uploading and pay nothing while every upload costs provider calls.
  Updating a document's content also embeds it again.
- Fix: a 24-hour chunk budget per owner and for everyone, stored where a delete cannot
  reduce it.
- Status: reproduced for upload and delete. Read only for updates.

### 2. Queries and turns have no daily limit

- Where: `app/rag/pipeline.py:221`, `app/assistant/turns.py:244`
- Case: the only limit is 10 per minute. That allows one account 14,400 queries a day, or
  14,400 assistant turns of up to 4 model calls each.
- Fix: daily limits per owner and for everyone.
- Status: read only.

## Should fix

### 3. A removed building manager can still read and delete building documents

- Where: `app/rag/documents.py:444` (delete lacks the check that update has at `:353`)
- Case: after the manager membership is removed, the old manager can still read the
  document and its graph, and can delete it. Residents then lose it. No route removes a
  manager today.
- Fix: graph read and delete of a building document need a current manager of that
  building. Let any current manager do it, not only the uploader.
- Status: reproduced.

### 4. A document claim can still report an action

Two related gaps. Word lists close them only partly.

- Where: `app/assistant/turns.py`, `_DONE_WORDS` and `_ACTION_WORDS`
- Case: a reply built from a building document can say something was done, in words the
  list does not hold. A request for a change, in words the other list does not hold, gets
  no "no action runs" notice.
- Known misses: "the room is cooler than before" (claim passes); "Can you book the gym?"
  and "bring it down a bit" (no notice).
- Fix: none chosen. More words narrow the gaps but do not close them.
- Status: read only.

### 5. A large account may never be deleted

Came with account deletion (PR 23). Does not affect launch: these routes are off, so no
account has RAG or assistant rows.

- Where: `app/auth.py:290`; time limit at `app/config.py:30` and `app/db.py:25`
- Case: items are deleted in batches, but one statement removes the user row and cascades to
  every RAG and assistant row of that user. Query and turn rows are never purged. A large
  account can pass the 2 second statement timeout, and every retry fails the same way.
- Fix: delete the user's RAG and assistant rows in batches first, as items are.
- Status: read only. Not timed.

### 6. Deleting an account can deadlock with assistant writes

Came with account deletion (PR 23). Does not affect launch: these routes are off.

- Where: `app/assistant/step_up.py:117-119` (`verify`, `activate`);
  `app/assistant/tools.py:362,518` (ticket, unlock) and `forget`;
  `app/assistant/actions.py:69` (confirm); delete at `app/auth.py:290`
- Case: each of these locks one of the user's rows, then writes a row that needs the user
  row. Account deletion locks the user row, then removes those rows. If both run at once for
  one user, each waits for the other and the database cancels one.
- Fix: each of these transactions locks the user row (`FOR KEY SHARE`) before any other row
  of the user.
- Status: read only.

### 7. A few accounts can block all uploads

- Where: `app/rag/documents.py:93`
- Case: 100 unfinished uploads in total stop uploads for everyone, and each account may hold
  5. So 20 accounts fill it. Invite-only sign-up makes this less likely.
- Fix: the budget in finding 1, or a lower share per owner.
- Status: read only.

## Later

### 8. Parallel wrong passwords can pass the failure limit

Affects launch slightly. Accepted.

- Where: `app/auth.py:200,208` (login); `app/auth.py:108,116` (`/password` and account
  deletion)
- Case: the limit is checked before the password is verified, and the failure is recorded
  after. Requests sent at the same moment can all pass the check, so more guesses are tried
  than the limit allows. Hashing capacity and the edge request limit keep the excess small.
- Fix, if wanted: count and record the attempt in one step, under the user row lock, before
  the password is verified.
- Status: reproduced for login on `86049d5` (12 of 64 parallel guesses were checked,
  against a limit of 10). Read only for the other two. Not run on `58c6ff1`, where
  production waits longer for a hashing slot, so the excess may differ.

### 9. A deleted account's token gets 500, not 401, on some writes

Came with account deletion (PR 23). Does not affect launch: these routes are off.

- Where: `app/rag/documents.py:184` (upload), `app/rag/pipeline.py:227` (query),
  `app/assistant/memory.py:216` (add memory), `app/assistant/residence.py:172` (demo
  residence)
- Case: an access token still works for a short time after its account is deleted. These
  writes then fail on the missing user row and return 500. Other assistant writes answer
  403 or 409, also not 401.
- Fix: return 401 when the account is gone, as the AI submit route does
  (`app/ai/router.py`).
- Status: read only.

### 10. One unreadable note breaks the memory list

- Where: `app/assistant/memory.py:319-324`
- Case: one note that cannot be decrypted makes `GET /api/v1/assistant/memories` return 500.
  The code says this is intended (`:298`). But a changed `ASSISTANT_MEMORY_KEY` then breaks
  the list for every user with notes, and they can only delete all of them.
- Fix, if wanted: skip the note and log it, as recall does.
- Status: reproduced.

### 11. Vector search may miss a small owner's text in a large table

- Where: `app/rag/retrieval.py:498-500`
- Case: the index scan has a row limit. If other owners' text is closer to the question, the
  scan may stop before it reaches this owner's text, and the answer is `no_context`.
- Fix: check the query plan on seeded data first.
- Status: read only. Not reproduced.

### 12. Hidden routes show that they exist

- Where: `app/rag/router.py:220,227`, `app/assistant/router.py:178,185`
- Case: with the flag off, these routes should answer 404. A request body that is not valid
  JSON gets 422 instead, because the body is read before the flag check. No data is read,
  written or echoed. The production edge already answers 404 for these paths
  (`docker/edge/nginx.prod.conf:182-192`), so launch is not affected.
- Fix, for stacks without that edge: check the flag before reading the body.
- Status: reproduced.

### 13. Prompt `assistant-v7` has no paid evaluation

- Where: `README.md`, assistant evaluation notes
- Case: the current assistant prompt has only run against the simulator, so its answer
  quality with a real model is not measured.
- Fix: run `scripts/evaluate_assistant.py` with paid requests allowed, and record the score.
