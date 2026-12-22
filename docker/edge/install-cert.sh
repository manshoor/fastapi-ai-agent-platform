#!/bin/sh
# Copy the certificate certbot holds to where nginx reads it. scripts/prod_certs.py runs it
# after every issue and renewal, then reloads nginx.
set -eu

tls=${TLS_DIR:?}
umask 077

# No copy of the key is left behind, whether or not the install happens.
trap 'rm -f "${tls:?}/fullchain.pem.new" "${tls:?}/privkey.pem.new"' EXIT

# Copy both first, then rename, so neither file is ever half written.
for name in fullchain.pem privkey.pem; do
    rm -f "${tls:?}/${name:?}.new"
    cp -L "${RENEWED_LINEAGE:?}/$name" "$tls/$name.new"
done

# A key that is not the certificate's would be noticed only when the edge next restarts,
# which then fails for good. Refused here: the old pair stays.
certified=$(openssl x509 -noout -pubkey -in "$tls/fullchain.pem.new")
held=$(openssl pkey -pubout -in "$tls/privkey.pem.new")
if [ "$certified" != "$held" ]; then
    echo "install-cert: the certificate and key do not match; nothing installed" >&2
    exit 1
fi

for name in fullchain.pem privkey.pem; do
    mv -f "$tls/$name.new" "$tls/$name"
done
