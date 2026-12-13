# xu-rag (`rag`)

`packages/rag` 提供跨平台无网络内存直调与云端双模文档切片、BM25 与稠密向量混合检索、面向嵌入式/移动端受限内存的有界 FIFO 容量驱逐与向量紧凑压缩、并发安全与事务化的 `SqliteVectorStore` 本地持久化存储，以及面向多协程生产的 `PgVectorPool` 与双模池化 `QdrantVectorStore`。

## 核心能力

- **跨平台无网络本地直调流水线（嵌入式 / 手机端 / 本地向量模型）**：
  - 提供零网络依赖的 `index_document_local`、`retrieve_local`、`rerank_with_fn`、`expand_queries_local`、`hyde_document_local`、`contextualize_chunks_local`、`extract_triples_local` 与 `KnowledgeGraph.ingest_text_local`；
- **受限内存有界 FIFO 容量预算与压缩一致性（`memory_budget.xu`）**：
  - `MemoryStore` 提供 `set_max_chunks` / `max_chunks`、`evict_oldest`、`evicted_count` 与 `memory_bytes_estimate`，在持续实时流式写入超预算时自动按 FIFO 淘汰最旧文档块并同步重建 `flat_vecs` 与 BM25 词频索引、保持 `compact_vectors()` 紧凑状态；
  - `MemoryStore` 在 `compact_vectors()` 释放重复切片向量后，全部带过滤条件的稠密检索、MMR、RRF 混合检索、`get_chunk`、`upsert_chunk`、`delete_doc`、`evict_oldest` 及 `save_json` -> `load_json` 均通过连续缓冲区透明还原向量；
- **维度/负载硬边界、有限浮点准入与 UTF-8 安全切片**：
  - 统一强制 `MAX_RAG_DIM = 65536`、`MAX_RAG_TEXT_BYTES = 16777216`（16 MiB）、`MAX_RAG_JSON_BYTES = 67108864`（64 MiB）、`MAX_RAG_CHUNKS = 262144`、`MAX_GRAPH_TRIPLES = 262144` 与 `MAX_GRAPH_HOPS = 16`，拒绝 `NaN`/`Inf` 及 `float32` 溢出向量；
- **`SqliteVectorStore`（本地 SQLite WAL 并发安全、50% 驻留内存紧凑缓存与事务化存储）**：
  - 加载与刷新缓存时默认自动启用 `compact_vectors()` 消除重复切片向量副本，提供 `set_max_cached_chunks` / `max_cached_chunks`、`evicted_cached_count`、`compact_cache`、`cache_memory_bytes`、`open_sqlite_store`、`new_sqlite_store`、`dup()`、`is_closed()`、幂等锁外 `close()` 与 `BEGIN IMMEDIATE` / `ROLLBACK` 事务化 `upsert_batch`；
- **`PgVectorClient`、`PgVectorPool` 与 `QdrantVectorStore`**：完整透传空闲 TTL、借出探活、超时重试、mTLS 证书配置与 `is_closed` / `close`。

## 导入路径

```xu
rag #github.com/xulang-org/packages/rag
```

- **`v1.48.0` 向量库与知识图谱断电自愈恢复及 SQLite 完整性自检**：`MemoryStore.save_json` 与 `KnowledgeGraph.save_json` 升级为元数据 JSON 净化（`sanitize_chunk_metadata_json`）+ `transport.atomic_write_file` 原子落盘，新增 `load_json_recoverable` 与 `load_knowledge_graph_recoverable` 自动从 `.tmp`/`.bak` 恢复掉电截断文件并自愈主路径；`SqliteVectorStore` 新增启动 `quick_check_conn`、磁盘非有限向量拦截、`verify_integrity()` 与 `checkpoint_wal()`。

- **`v1.59.0` 本地向量库与知识图谱有界 LZ4 压缩快照持久化与掉电自愈（`compress.xu`）**：新增 `ENCODING_LZ4`、`compress_snapshot_lz4`、`decompress_snapshot_lz4_limit`、`MemoryStore.encode_lz4` / `save_lz4` / `decode_store_lz4_limit` / `load_lz4_limit` / `load_lz4` / `load_lz4_recoverable_limit` / `load_lz4_recoverable` 以及 `KnowledgeGraph.encode_lz4` / `save_lz4` / `decode_knowledge_graph_lz4_limit` / `load_knowledge_graph_lz4_limit` / `load_knowledge_graph_lz4` / `load_knowledge_graph_lz4_recoverable`；在完整保留 `compact_vectors()` 紧凑矩阵还原与 `.tmp`/`.bak` 双 inode 掉电自愈的同时，通过 `transport.lz4_decompress_limit` 逐块阻断超过 `max_bytes` / `MAX_RAG_JSON_BYTES` 的解压炸弹。

- **`v1.63.0` 跨后端混合检索融合（RRF / 归一化加权）、`PgVectorPool` 借用前预检与 `QdrantVectorStore` 批量有界 LZ4 写入**：新增 `rag/hybrid_fusion.xu`，导出 `MAX_RRF_SOURCES = 32`、`DEFAULT_RRF_K = 60`、`min_max_normalize_hits`、`fuse_search_hits_rrf` 与 `fuse_weighted_hits`，支持跨 `MemoryStore` BM25、`PgVectorPool` 与 `QdrantVectorStore` 多路召回结果的源内去重、元数据自动补全与确定性字典序平局排序；在 `PgVectorPool` 借用任何 SQL 连接或开启事务前强制预检非空无 NUL 字符串字段、JSON 对象 `metadata_json`、`float32` 向量溢出与 `top_k` 边界；在 `QdrantVectorStore` 构造期校验 `collection` URL 路径段安全，拦截负 `point_id` 与 `float32` 检索溢出，并新增 `upsert_chunk_lz4` 与 `upsert_batch_lz4(start_id, &chunks)`。
