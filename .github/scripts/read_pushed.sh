# Sourced by publish_images.sh: read back what was just pushed.
#
# A registry can answer "manifest unknown" for a tag it accepted seconds ago. Only that
# answer is read again. All reads of one run share one waiting budget:
#
#   read -> unknown -> 2 s -> unknown -> 4 s -> 8, 16, 30, 30, 30 -> give up (120 s waited)

readonly READ_WAIT_BUDGET=120
readonly READ_WAIT_FIRST=2
readonly READ_WAIT_MAX=30
read_waited=0

# read_pushed <file> <expected digest> <skopeo inspect arguments>...
# Writes the manifest to <file> and nothing to stdout. Fails on any other error, on a
# manifest with another digest, or when the waiting budget is spent.
read_pushed() {
  local file=$1 digest=$2 wait=$READ_WAIT_FIRST found
  shift 2

  until skopeo inspect "$@" > "$file" 2> "$file.error"; do
    if ! grep -q 'manifest unknown' "$file.error" ||
      ((read_waited + wait > READ_WAIT_BUDGET)); then
      cat "$file.error" >&2
      return 1
    fi

    echo "Not readable yet; reading again in ${wait}s" >&2
    sleep "$wait"
    read_waited=$((read_waited + wait))
    wait=$((wait * 2 > READ_WAIT_MAX ? READ_WAIT_MAX : wait * 2))
  done

  # A readable manifest is final: another digest is never read again.
  found=$(sha256sum "$file" | cut -d ' ' -f 1)
  if [[ "sha256:$found" != "$digest" ]]; then
    echo "read_pushed: expected $digest, got sha256:$found" >&2
    return 1
  fi
}
