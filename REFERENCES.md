# References & Acknowledgments

> **Maintenance Rule**: This file is audited and updated before every release (and whenever new algorithms, papers, protocols, or technical standards are introduced).

The official Xu ecosystem packages (`github.com/xulang-org/packages`) build on foundational research and open specifications across AI/RAG, agent systems, distributed coordination, networking, and GPU compute. Third-party vendored components retain their respective upstream notices.

## AI, Retrieval-Augmented Generation (RAG) & Evaluation

- **RAG**: Patrick Lewis et al. (NeurIPS 2020), [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://arxiv.org/abs/2005.11401) — `rag/`.
- **GraphRAG**: Darren Edge et al. (2024), [*From Local to Global: A Graph RAG Approach to Query-Focused Summarization*](https://arxiv.org/abs/2404.16130) — `rag/`.
- **HNSW Vector Indexing**: Yu. A. Malkov & D. A. Yashunin (IEEE TPAMI, 2020), [*Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*](https://doi.org/10.1109/TPAMI.2018.2889473) — `rag/`.
- **ReAct Agents**: Shunyu Yao et al. (ICLR 2023), [*ReAct: Synergizing Reasoning and Acting in Language Models*](https://arxiv.org/abs/2210.03629) — `agent/`.
- **Ragas & Pass@k Evaluation**: Shahul Es et al. (EACL 2024), [*Ragas: Automated Evaluation of Retrieval Augmented Generation*](https://arxiv.org/abs/2309.15217); Mark Chen et al. (2021), [*Evaluating Large Language Models Trained on Code*](https://arxiv.org/abs/2107.03374) — `eval/`.

## Distributed Systems & Consensus

- **Raft Consensus**: Diego Ongaro & John Ousterhout (USENIX ATC 2014), [*In Search of an Understandable Consensus Algorithm*](https://www.usenix.org/conference/atc14/technical-sessions/presentation/ongaro) — `etcd/`, `consul/`.
- **ZooKeeper / ZAB**: Patrick Hunt, Mahadev Konar, Flavio P. Junqueira, Benjamin Reed (USENIX ATC 2010), [*ZooKeeper: Wait-free coordination for Internet-scale systems*](https://www.usenix.org/conference/usenixatc10/zookeeper-wait-free-coordination-internet-scale-systems) — `zookeeper/`.
- **Consistent Hashing (Dynamo)**: Giuseppe DeCandia et al. (ACM SOSP 2007), [*Dynamo: Amazon's Highly Available Key-value Store*](https://doi.org/10.1145/1294261.1294281) — `cassandra/`, `redis/`.

## Networking, Messaging, Observability & Agent Protocols

- **Core Internet Protocols**: IETF [*RFC 9113 (HTTP/2)*](https://www.rfc-editor.org/rfc/rfc9113) (`grpc/`), [*RFC 6455 (WebSocket)*](https://www.rfc-editor.org/rfc/rfc6455) (`websocket/`), [*RFC 1035 (DNS)*](https://www.rfc-editor.org/rfc/rfc1035) (`dns/`), and [*RFC 5321 (SMTP)*](https://www.rfc-editor.org/rfc/rfc5321) (`smtp/`).
- **Pub/Sub & Telemetry Standards**: OASIS [*MQTT v5.0*](https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html), AMQP 0-9-1 (`rabbitmq/`), OpenTelemetry / OTLP, Prometheus Exposition Format, Model Context Protocol (`mcp/`), and Agent2Agent (`a2a/`).
- **GPU Compute Specifications**: Khronos Vulkan & SPIR-V (`vulkan_native/`), Apple Metal (`metal/`, `llm_metal/`), and NVIDIA CUDA (`cuda_native/`).

## Databases & Embedded Storage

- **SQLite Security Hardening & Prepared Statements**: SQLite Consortium, [*Defense Against the Dark Arts*](https://www.sqlite.org/security.html) (`PRAGMA trusted_schema=OFF` and `sqlite3_enable_load_extension(db, 0)` safe defaults) and [*SQLite C/C++ Interface — Prepared Statement Reuse*](https://www.sqlite.org/c3ref/stmt.html) (`sqlite3_reset` / `sqlite3_clear_bindings`) — implemented in `sqlite/` and `sqlite_native/`.
