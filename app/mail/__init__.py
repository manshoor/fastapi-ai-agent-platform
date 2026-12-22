"""Account mail: verification and password reset.

    API        inserts an email_outbox row (user, kind). No code exists yet.
    mailer     python -m app.mail.worker: claims a row, creates the code, stores its hash,
               sends over TLS, marks the row sent
    API        takes the code back on /email/verify (signed in) and /password/reset

No code, token or address is written to the outbox or to a log.
"""
