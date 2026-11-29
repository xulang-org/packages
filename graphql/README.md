# GraphQL Client & Subscriptions (`graphql`)

Pure Xu GraphQL-over-HTTP (`POST` / `GET` / batch / introspection) and `graphql-transport-ws` WebSocket subscription client.

## Features
- **HTTP Queries & Mutations**: `Client.execute`, `query`, `query_named`, `mutate`, `query_get` (HTTP `GET`), `batch_execute` (JSON array batch), `introspect_types()`.
- **Structured Errors**: Parses `GraphQLError` (`message`, `locations`, `path_json`, `extensions_json`) and `extensions`.
- **TLS & Auth**: Bearer token (`set_bearer_token`), custom headers (`add_header`), custom CA PEM / TLS options (`set_root_ca_pem`, `set_insecure_skip_verify`, `set_tls_config`).
- **WebSocket Subscriptions (`graphql-transport-ws`)**: `subscribe` / `subscribe_with_tls` over `ws://` and `wss://`, transparent `ping`/`pong` keepalive, `next_event()` (`"next"`, `"error"`, `"complete"`), and clean `close()`.
