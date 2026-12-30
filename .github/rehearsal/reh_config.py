"""What the rehearsal overlay may change in the merged production configuration."""

# Services the overlay adds.
_ADDED = ("simulator", "mail", "pebble")
# Settings it may set or change.
_SETTINGS = (
    "services.worker.environment.OPENAI_BASE_URL",
    "services.mailer.environment.SSL_CERT_FILE",
    "services.certbot.environment.REQUESTS_CA_BUNDLE",
)
# Volume lists it may only add to, and only below this folder in the container.
_VOLUMES = tuple(f"services.{name}.volumes" for name in ("mailer", "certbot", "restic"))
_MOUNTED = "/rehearsal/"
_MISSING = object()


def _only_added(base: object, merged: list) -> bool:
    before = [] if base is _MISSING else base
    kept = all(entry in merged for entry in before)
    added = [entry for entry in merged if entry not in before]
    return kept and all(entry.get("target", "").startswith(_MOUNTED) for entry in added)


def _differences(base: object, merged: object, path: str) -> list[str]:
    if base == merged:
        return []
    if path in _SETTINGS or path in [f"services.{name}" for name in _ADDED]:
        return []
    if path in _VOLUMES and isinstance(merged, list) and _only_added(base, merged):
        return []

    # A map that only one side has is walked too, so the key itself gets named.
    both = isinstance(base, dict) and isinstance(merged, dict)
    created = base is _MISSING and isinstance(merged, dict) and path.endswith(".environment")
    if not both and not created:
        return [path]
    before = base if both else {}
    found = []
    for key in sorted(set(before) | set(merged)):
        inner = f"{path}.{key}" if path else key
        found += _differences(before.get(key, _MISSING), merged.get(key, _MISSING), inner)
    return found


def forbidden(base: dict, merged: dict) -> list[str]:
    """The keys that differ and may not. Names only: the values hold secrets."""
    return _differences(base, merged, "")
