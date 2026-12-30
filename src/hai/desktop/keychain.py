"""Keep the keys for Claude, ChatGPT and Gemini in the login keychain of macOS, never in a file."""

from __future__ import annotations

from typing import Any

SERVICE = "Seadive"
OLD_SERVICE = "HAI"  # Before 0.3.0. Keys from then still work.
_NOT_FOUND = -25300


def _query(account: str, service: str = SERVICE) -> dict[Any, Any]:
    import Security

    return {
        Security.kSecClass: Security.kSecClassGenericPassword,
        Security.kSecAttrService: service,
        Security.kSecAttrAccount: account,
    }


def save_secret(account: str, secret: str) -> None:
    """Store the secret, or delete it if it is empty."""
    import Security

    for service in (SERVICE, OLD_SERVICE):
        status = Security.SecItemDelete(_query(account, service))
        if status not in (0, _NOT_FOUND):
            raise OSError(f"The keychain refused to change the key ({status})")
    if secret:
        status = Security.SecItemAdd({**_query(account), Security.kSecValueData: secret.encode()}, None)
        status = status[0] if isinstance(status, tuple) else status
        if status != 0:
            raise OSError(f"The keychain refused to store the key ({status})")


def load_secret(account: str) -> str | None:
    import Security

    for service in (SERVICE, OLD_SERVICE):
        wanted = {Security.kSecReturnData: True, Security.kSecMatchLimit: Security.kSecMatchLimitOne}
        status, data = Security.SecItemCopyMatching({**_query(account, service), **wanted}, None)
        if status == 0 and data is not None:
            return bytes(data).decode()
    return None


def has_secret(account: str) -> bool:
    """Whether it is stored. Unlike reading it, this never makes macOS ask for permission."""
    import Security

    found = (Security.SecItemCopyMatching(_query(account, service), None) for service in (SERVICE, OLD_SERVICE))
    return any((status[0] if isinstance(status, tuple) else status) == 0 for status in found)
