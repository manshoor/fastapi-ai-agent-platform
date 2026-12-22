#!/bin/sh
# Put the certificate certbot holds where nginx reads it: one file with the chain and the
# key, so that one rename replaces both. scripts/prod_certs.py runs it after every issue
# and renewal, then reloads nginx.
set -eu

tls=${TLS_DIR:?}
umask 077

# No copy of the key is left behind, whether or not the install happens.
trap 'rm -f "${tls:?}/edge.pem.new"' EXIT
cat "${RENEWED_LINEAGE:?}/fullchain.pem" "${RENEWED_LINEAGE:?}/privkey.pem" >"$tls/edge.pem.new"

# A key that is not the certificate's would be noticed only when the edge next restarts,
# which then fails for good. Refused here: the old file stays.
certified=$(openssl x509 -noout -pubkey -in "$tls/edge.pem.new")
held=$(openssl pkey -pubout -in "$tls/edge.pem.new")
if [ "$certified" != "$held" ]; then
    echo "install-cert: the certificate and key do not match; nothing installed" >&2
    exit 1
fi

mv -f "$tls/edge.pem.new" "$tls/edge.pem"
