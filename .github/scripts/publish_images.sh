#!/usr/bin/env bash
# Publish the smoke-tested image archives as one multi-architecture tag per image.
#
#   publish_images.sh <registry prefix> <commit> <archive folder>
#   publish_images.sh ghcr.io/manshoor 0123...cdef archives
#
#   images-amd64.tar --+
#                      +--> local folder: two manifests + one index --> registry :sha-<commit>
#   images-arm64.tar --+
#
# Reads bytes only: it never builds or runs an image, and never moves a `sha-` tag that
# already names another index. Prints `<image>=<index digest>`
# lines on stdout and progress on stderr.
set -euo pipefail

readonly REPOSITORY=fastapi-ai-agent-platform
readonly ARCHIVE_TAG=ci
readonly IMAGES=(app postgres simulator)
readonly PLATFORMS=(amd64 arm64)
readonly MANIFEST_TYPE=application/vnd.docker.distribution.manifest.v2+json
readonly INDEX_TYPE=application/vnd.docker.distribution.manifest.list.v2+json

# shellcheck source=.github/scripts/read_pushed.sh
source "$(dirname "${BASH_SOURCE[0]}")/read_pushed.sh"

fail() {
  echo "publish_images: $1" >&2
  exit 1
}

digest_of() {
  echo "sha256:$(sha256sum "$1" | cut -d ' ' -f 1)"
}

repository_of() {
  if [[ "$1" == app ]]; then
    echo "$REPOSITORY"
  else
    echo "$REPOSITORY-$1"
  fi
}

if [[ $# -ne 3 ]]; then
  fail "expected <registry prefix> <commit> <archive folder>"
fi
prefix=$1
commit=$2
archives=$3
if [[ ! "$commit" =~ ^[0-9a-f]{40}$ ]]; then
  fail "commit must be 40 lowercase hex characters"
fi

# Plain HTTP is for the throwaway registry on this machine only.
tls_verify=true
case "$prefix" in
  localhost:* | 127.0.0.1:*) tls_verify=false ;;
esac

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Write one platform's manifest and layers into the image folder. The Docker format
# keeps the config bytes as they are; converting to OCI would rewrite them.
add_platform() {
  local image=$1 platform=$2
  local archive="$archives/images-$platform.tar"
  local reference single="$work/$image-$platform" folder="$work/$image"
  local config_path config manifest
  reference="$(repository_of "$image"):$ARCHIVE_TAG"

  # The config names what was smoke-tested: check it is this commit and platform.
  config_path=$(tar -xOf "$archive" manifest.json | jq -er --arg tag "$reference" \
    '[.[] | select((.RepoTags // []) | index($tag))] | select(length == 1) | .[0].Config') ||
    fail "$archive does not hold exactly one $reference"
  config="$work/$image-$platform.config"
  # `docker save` names every blob by its digest. Anything else could be a tar option.
  if [[ ! "$config_path" =~ ^blobs/sha256/[0-9a-f]{64}$ ]]; then
    fail "$archive names an unexpected config for $reference"
  fi
  tar -xOf "$archive" -- "$config_path" > "$config"
  jq -e --arg arch "$platform" --arg commit "$commit" '
    .os == "linux" and .architecture == $arch
    and .config.Labels["org.opencontainers.image.revision"] == $commit' "$config" > /dev/null ||
    fail "$reference is not a linux/$platform image of $commit"

  # Compress now, so the digests below are final.
  skopeo copy --quiet --format v2s2 --dest-compress \
    "docker-archive:$archive:$reference" "dir:$single" >&2
  # skopeo picks its own archive entry: it must be the one checked above.
  if [[ "$(jq -er .config.digest "$single/manifest.json")" != "$(digest_of "$config")" ]]; then
    fail "$reference in $archive is not the checked image"
  fi
  manifest=$(digest_of "$single/manifest.json")
  mv "$single/manifest.json" "$folder/${manifest#sha256:}.manifest.json"
  mv "$single/version" "$folder/version"
  mv "$single"/* "$folder/"

  jq -n --arg type "$MANIFEST_TYPE" --arg digest "$manifest" --arg arch "$platform" \
    --argjson size "$(wc -c < "$folder/${manifest#sha256:}.manifest.json")" '
    {mediaType: $type, size: $size, digest: $digest,
     platform: {architecture: $arch, os: "linux"}}' >> "$work/$image.entries"
}

# Assemble every image before pushing any, so a bad archive publishes nothing.
for image in "${IMAGES[@]}"; do
  mkdir "$work/$image"
  for platform in "${PLATFORMS[@]}"; do
    echo "Reading $image $platform" >&2
    add_platform "$image" "$platform"
  done
  jq -s --arg type "$INDEX_TYPE" '{schemaVersion: 2, mediaType: $type, manifests: .}' \
    "$work/$image.entries" > "$work/$image/manifest.json"
done

# A sha- tag names one index for good. Read all three tags before pushing any: a tag that
# names another index stops the run with nothing pushed. Only "manifest unknown" (a missing
# tag in an existing repository) reads as "absent"; any other error stops the run too. On
# GHCR a package that does not exist yet answers 403 DENIED, so it stops the run as well.
#
# The archives are compressed again on every run. A re-run on a runner with another skopeo
# or compression library can give other layer digests, so the tags pushed before name
# another index and the run stops, leaving that commit partly published and unsigned. The
# fix is a new commit on main.
for image in "${IMAGES[@]}"; do
  tag="$prefix/$(repository_of "$image"):sha-$commit"
  if skopeo inspect --raw --tls-verify="$tls_verify" "docker://$tag" \
    > "$work/existing" 2> "$work/inspect-error"; then
    if [[ "$(digest_of "$work/existing")" != "$(digest_of "$work/$image/manifest.json")" ]]; then
      fail "$tag names another index; a sha- tag is never moved"
    fi
  elif ! grep -q "reading manifest sha-$commit in .*: manifest unknown" "$work/inspect-error"; then
    cat "$work/inspect-error" >&2
    fail "could not read $tag"
  fi
done

# Push both platforms by digest and the index by tag, then read everything back.
for image in "${IMAGES[@]}"; do
  target="$prefix/$(repository_of "$image")"
  tag="$target:sha-$commit"
  echo "Pushing $tag" >&2
  skopeo copy --quiet --all --retry-times 3 --preserve-digests --dest-tls-verify="$tls_verify" \
    "dir:$work/$image" "docker://$tag" >&2

  index=$(digest_of "$work/$image/manifest.json")
  read_pushed "$work/pushed" "$index" --raw --tls-verify="$tls_verify" "docker://$tag" ||
    fail "$tag did not read back as the index that was built"
  for platform in "${PLATFORMS[@]}"; do
    manifest=$(jq -er --arg arch "$platform" \
      '.manifests[] | select(.platform.architecture == $arch) | .digest' "$work/pushed")
    read_pushed "$work/platform" "$manifest" \
      --raw --tls-verify="$tls_verify" "docker://$target@$manifest" ||
      fail "could not read back $target $platform"
    pushed=$(jq -er .config.digest "$work/platform")
    if [[ "$pushed" != "$(digest_of "$work/$image-$platform.config")" ]]; then
      fail "$target $platform config differs from the archive"
    fi
  done
  echo "$image=$index"
done
