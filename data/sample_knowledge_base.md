# NovaTech Engineering Handbook & RAG Reference Guide

## 1. Remote Work and Core Hours Policy
NovaTech follows a hybrid-first work model. Full-time engineering team members may work remotely up to 3 days per week without additional approval, or fully remote with VP of Engineering sign-off.

Core collaboration hours are 10:00 AM to 3:00 PM UTC so distributed teams across Cairo, London, and Berlin can overlap for standups, architecture reviews, and pair programming.

Each employee receives an annual home-office stipend of $1,200 USD for ergonomic chairs, external monitors, microphones, or high-speed internet upgrades.

## 2. Incident Response & On-Call Rotation
Production incidents are classified into three severity tiers:
- **SEV-1 (Critical):** Customer-facing outage or data loss. Target acknowledgment time is 15 minutes, with status page updates every 30 minutes.
- **SEV-2 (High):** Major feature degradation affecting more than 10% of active users. Target acknowledgment time is 1 hour.
- **SEV-3 (Normal):** Minor bug or internal tooling slowdown. Addressed during normal business hours.

Every SEV-1 and SEV-2 incident requires a blameless postmortem published within 48 hours of resolution, including root cause analysis, timeline, and tracked action items.

## 3. Internal RAG Architecture Standards
When building Retrieval-Augmented Generation (RAG) services at NovaTech, teams follow a transparent, framework-free pipeline:
1. **Chunking with Overlap:** Documents are split into 400–600 character chunks with 15–20% overlap so sentences and key facts crossing chunk boundaries are not lost.
2. **Task-Prefixed Embeddings:** For Nomic Embed v1.5 (`nomic-embed-text-v1.5-GGUF`), document chunks must be prefixed with `search_document: ` during ingestion and user questions must be prefixed with `search_query: ` at query time.
3. **Vector Search with Qdrant:** All vectors are stored in Qdrant with Cosine distance and payload metadata (`document_id`, `source`, `chunk_index`) to enable both semantic retrieval and metadata filtering.
4. **Grounded Generation:** Prompts must instruct the local Ollama LLM to rely strictly on retrieved chunks, cite sources inline as `[Source N]`, and admit when information is absent rather than hallucinating.
