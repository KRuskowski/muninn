# FAQ

**Does muninn compute embeddings?**
No. Compute vectors with the model of your choice and store them with the documents; search with a vector from the same model.

**Can several programs use one database?**
Not by opening the same directory: only one program at a time can have it open. Run `muninn serve` and let the other programs use the HTTP API, or share one `Database` between the threads of one program.

**Can it run on several machines, replicate or shard?**
No. muninn is a single-node database on local disk. Run one per machine (or per tenant) if that fits your application, and take [backups](operations/backups.md).

**Is it safe to expose the server to the internet?**
Not directly. Treat it as a service for your applications and staff, not for the public: encrypt the traffic (built-in HTTPS, or a reverse proxy with TLS), give every user or service its own credentials and permissions, also through your identity provider (see [Users, roles and single sign-on](operations/auth.md)) or with client certificates, and restrict the port to the machines that need it. See [Running the server](operations/server.md) and [HTTPS and client certificates](operations/tls.md).

**Why does a search return fewer than `k` results?**
Because fewer documents match: the collection is smaller than `k`, the filter matches fewer documents, or (for keyword search) fewer documents contain any of the words. Filters are applied during the search, so a filtered search never comes back short when enough documents match.

**Why are results slightly different from an exact search?**
Large collections use an approximate (HNSW) index, which finds almost all of the true nearest neighbours, not always all. Raise `ef` per query for higher accuracy, or see [Tuning](tuning.md). Small collections are always searched exactly.

**Why did keyword scores change after compaction?**
Relevance statistics count deleted and replaced documents until merging removes them (as Lucene does), so scores can shift slightly when segments are merged. The order of results rarely changes.

**Can I change a collection's schema?**
No, the schema is fixed at creation. Create a new collection with the new schema and copy the documents into it (for example, fetch them and upsert them, or re-import your source data), then drop the old one.

**How do I store documents without a vector, or without text?**
Leave the vector field out of the schema for a text-only collection, or the text fields for a vector-only one. A schema needs at least one of the two. Every document of a collection with a vector field must have a vector.

**How large can a collection get?**
There is no fixed limit on the number of documents. Practical limits are disk space and, for fast vector search, memory: see [Sizing](operations/sizing.md). The published benchmarks use 1 million vectors and 1 million text passages.

**Does it work on macOS?**
macOS is not supported at the moment. Linux (x86-64 and ARM64) and Windows (x86-64) are.

**Can I search Chinese, Japanese or Thai text?**
Only partly: those scripts are not split into words yet, so a keyword search only finds a whole run of text. Vector search works for any language your embedding model supports.

**What happens if the machine loses power during a write?**
Every write confirmed before the power cut is recovered when the database is next opened (with the default durability; see [Durability](concepts/durability.md) for the faster modes). A batch that was being written is either fully there or not at all.

**How do I see what is happening inside?**
`GET /v1/stats` or `muninn stats`, and the server's log; see [Monitoring](operations/monitoring.md).
