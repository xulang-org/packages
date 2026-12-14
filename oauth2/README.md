# OAuth 2.0 & OIDC Client (`oauth2`)

Pure Xu OAuth 2.0 and OpenID Connect client supporting RFC 6749, RFC 7636 PKCE (`S256`), RFC 8628 Device Authorization Grant, RFC 7009 Token Revocation, RFC 7662 Token Introspection, JWKS / OIDC `id_token` verification, and concurrency-safe `TokenSource`.

## Features
- **PKCE (`S256` / RFC 7636 Validation) & State**: `generate_pkce()`, `is_valid_pkce_verifier(&verifier)` (enforcing `MIN_PKCE_VERIFIER_BYTES = 43` .. `MAX_PKCE_VERIFIER_BYTES = 128` unreserved charset), `pkce_challenge_s256(&verifier)`, `generate_state()`, `auth_code_url(&cfg, state, challenge)`.
- **Grants, Bounds & OIDC JWKS**: `exchange_code`, `client_credentials`, `refresh_token`, `request_device_code` + `poll_device_token` (`MAX_DEVICE_POLL_ATTEMPTS = 1024`, `MAX_DEVICE_POLL_INTERVAL_MS = 60000`), `fetch_jwks` / `fetch_jwks_with_config`, `verify_id_token_jwks`, `verify_id_token_hs256`, enforcing `MAX_OAUTH_BODY_BYTES = 4194304` and RFC 7617 Basic auth `client_id` validation.
- **Lifecycle**: `Token.is_valid(skew_sec)`, `Token.auth_header()`, `revoke_token`, `introspect_token`.
- **Keep-Alive Pool, `Config.is_closed()` Anti-Redial Latch, Idle TTL Eviction, Borrow Liveness & Retry**:
  - `Config` & `TokenSource` both expose `is_closed()`, `close()`, `set_idle_ttl_ns(ttl_ns)`, `idle_ttl_ns()`, `evict_expired()`, `set_ping_on_borrow(enable)`, `ping_on_borrow()`, `probe_http()`, `ping()`, `seed_conn(conn)`, `idle_connections()`, `set_timeout_ns(ns)`, `set_max_retries(n)`, `set_tls_pem(...)`, and `set_tls_server_name(name)`.
  - Calling `Config.close()` or `TokenSource.close()` drains the underlying `PoolCache` and latches `is_closed() == true`, failing fast on all grant, revoke, introspect, JWKS, `token()`, `force_refresh()`, and `seed_conn()` calls without silent re-dialing.

- **`v1.47.0` 刷新令牌保留与 OIDC/JWKS 体积边界**：`TokenSource` 在服务端未轮换 `refresh_token` 时严格保留原刷新令牌，并执行 `MAX_ID_TOKEN_BYTES = 65536` 与 `MAX_JWKS_BODY_BYTES = 1048576` 入站体积上限保护。

- **`v1.51.0` 单次授权码防重放、负 `expires_in` 与令牌 CRLF 防护、多受众 OIDC `aud` 匹配及 JWKS 读取器级 1 MiB 限流**：拆分 `flows.xu`，依据 RFC 6749 §4.1.2/§10.5 在 `oa_request_pooled_retry_ex` 中禁止单次授权码 `exchange_code` 跨 `max_retries` 重放（避免重试消耗单次授权码触发令牌吊销），并将常规流重试严格限定于瞬态错误；拦截负值 `expires_in`、超长令牌及令牌字符串 CRLF/NUL 注入（`Token.auth_header()` 同步执行防御性 CR/LF 剥离）；新增 `parse_id_token_claims_for_aud` 支持多受众 OIDC `"aud"` 字符串数组精确匹配 `client_id` 并拒绝非字符串 `"aud"` 数组元素；在 `fetch_jwks` 与 `fetch_jwks_with_config` 套接字读取器层直接按 `MAX_JWKS_BODY_BYTES`（1 MiB）截断超大响应体。

- **`v1.54.0`（面向 Xu `0.18.2`）RFC 8032 `Ed448` JWKS 验签、`HS384`/`HS512` 与 JWE 加密 `id_token` 解密**：接入 `#crypto/ed448` 与 `#crypto/jwt` JWE，在 `verify_id_token_jwks` 中原生识别 `"kty":"OKP"` / `"crv":"Ed448"`（`"alg":"EdDSA"`）公钥，并导出 `sign_ed448_jwt`、`verify_id_token_ed448`、`verify_id_token_hs384`、`verify_id_token_hs512`、`decrypt_id_token_jwe_dir` 与 `decrypt_id_token_jwe_a256kw`。

- **`v1.58.0` 出入站有界 LZ4 压缩令牌交换、内省与 JWKS 协商**：全量令牌交换、设备授权、吊销、内省与 `fetch_jwks*` 请求头统一升级为 `Accept-Encoding: gzip, zstd, lz4`（配合 `MAX_OAUTH_BODY_BYTES` / `MAX_JWKS_BODY_BYTES` 预算限幅解压），并在 `flows.xu` 中新增出站有界 LZ4 压缩表单入口 `client_credentials_lz4` 与 `introspect_token_lz4`。
