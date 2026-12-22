# PostgreSQL 19.0 plus the pgvector extension used by RAG chunk search.
# pgvector comes from the PGDG archive, which keeps every release: the main repository
# deletes old ones, and then a pinned version no longer installs. The archive needs
# HTTPS, which this base image has no certificates for, so BuildKit downloads each
# package and checks its SHA-256. The values are the ones in the archive's signed index.
# pgvector 0.8.7-2.pgdg12+1, published 2026-11-27.
# PostgreSQL 19.0 (19.0-2.pgdg12+1); this index built 2026-11-24.
FROM postgres:19.0-bookworm@sha256:f8b826440669ad283328d2ac8326682539eddd91867904ad5abf4ec19269d241

ADD --checksum=sha256:59260e643bf1b1b518389bbf90a5cb78f2d281ccf58192305622b103849d3d5c \
    https://apt-archive.postgresql.org/pub/repos/apt/pool/main/p/pgvector/postgresql-19-pgvector_0.8.7-2.pgdg12%2B1_amd64.deb \
    /tmp/pgvector/amd64.deb
ADD --checksum=sha256:2b89b0bb5d301fe6876cece121ce0c2cd26c317414d9ea01055b700c55634c25 \
    https://apt-archive.postgresql.org/pub/repos/apt/pool/main/p/pgvector/postgresql-19-pgvector_0.8.7-2.pgdg12%2B1_arm64.deb \
    /tmp/pgvector/arm64.deb

# dpkg installs this one file: it cannot replace the server, and fails if the package
# needs something the image lacks.
RUN dpkg -i "/tmp/pgvector/$(dpkg --print-architecture).deb" \
    && rm -rf /tmp/pgvector \
    && test -f /usr/share/postgresql/19/extension/vector.control
