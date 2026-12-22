#!/bin/sh
# Copy the certificate certbot holds to where nginx reads it. scripts/prod_certs.py runs it
# after every issue and renewal, then reloads nginx.
set -eu

tls=${TLS_DIR:?}
umask 077

# Copy both first, then rename, so neither file is ever half written.
for name in fullchain.pem privkey.pem; do
    rm -f "${tls:?}/${name:?}.new"
    cp -L "${RENEWED_LINEAGE:?}/$name" "$tls/$name.new"
done
for name in fullchain.pem privkey.pem; do
    mv -f "$tls/$name.new" "$tls/$name"
done
