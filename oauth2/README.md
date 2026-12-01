# OAuth 2.0 Client (`oauth2`)

Pure Xu OAuth 2.0 client supporting RFC 6749, RFC 7636 PKCE (`S256`), RFC 8628 Device Authorization Grant, RFC 7009 Token Revocation, RFC 7662 Token Introspection, and concurrency-safe `TokenSource`.

## Features
- **PKCE (`S256`) & State**: `generate_pkce()`, `pkce_challenge_s256(&verifier)`, `generate_state()`, `auth_code_url(&cfg, state, challenge)`.
- **Grants**: `exchange_code`, `client_credentials`, `refresh_token`, `request_device_code` + `poll_device_token`.
- **Lifecycle**: `Token.is_valid(skew_sec)`, `Token.auth_header()`, `revoke_token`, `introspect_token`.
- **Thread-Safe Caching**: `new_client_credentials_source` and `new_refresh_source` backed by a channel lock (`TokenSource.token()` / `access_token()` / `auth_header()` / `force_refresh()`).
