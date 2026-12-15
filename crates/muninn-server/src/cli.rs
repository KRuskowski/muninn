//! The `muninn` command-line tool: run the server, or work on a data
//! directory directly (import, search, stats, compact, backup, restore,
//! check), or make API keys for the server's access file (auth).
//!
//! The direct commands open the database themselves, so they cannot run
//! while a server has the same directory open; they fail with an
//! "already open" error instead. `backup` is the exception: it then asks
//! the running server to make the backup.

use std::io::{BufRead, BufReader, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand, ValueEnum};
use muninn::{
  BackupOptions, CheckReport, Collection, Database, Document, Durability,
  Error, Options, Result,
};
use serde_json::{Value, json};

use crate::auth::Access;
use crate::client::{ClientErrorKind, HttpClient, TlsClientConfig};
use crate::mcp::McpMode;
use crate::mcp::stdio::{Local, Remote};
use crate::model::{self, SearchRequest, SearchResponse};
use crate::server::{AppState, ServerConfig};
use crate::tls::TlsConfig;

/// muninn: embedded vector and full-text search database.
#[derive(Debug, Parser)]
#[command(name = "muninn", version, about, long_about = None)]
pub struct Cli {
  /// What to do.
  #[command(subcommand)]
  pub command: Command,
}

/// Subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
  /// Run the HTTP/JSON server.
  Serve(ServeArgs),
  /// Import newline-delimited JSON documents into a collection.
  Import(ImportArgs),
  /// Search a collection and print the hits as JSON.
  Search(SearchArgs),
  /// Print statistics of every collection as JSON.
  Stats(DataArgs),
  /// Merge a collection's on-disk parts into one, dropping deleted data.
  Compact(CompactArgs),
  /// Make a consistent backup of a data directory, also while a server
  /// is running on it.
  Backup(BackupArgs),
  /// Restore a backup into a new data directory (the server must not be
  /// running on that directory).
  Restore(RestoreArgs),
  /// Verify every file of a data directory or backup without changing
  /// anything. Exit code 0: no problems; 1: problems found; 2: the check
  /// could not run.
  Check(CheckArgs),
  /// Make API keys for the server's access file (--auth-config), and
  /// check access files.
  Auth(AuthArgs),
  /// Let an AI agent (Claude Code, Claude Desktop, any MCP client) search
  /// and edit a database: a Model Context Protocol server on standard
  /// input and output, over a data directory or a running server.
  Mcp(McpArgs),
  /// List and download the embedding models collections can use to turn
  /// text into vectors.
  Model(ModelArgs),
  /// Turn text into vectors with an embedding model and print them as
  /// JSON.
  Embed(EmbedArgs),
}

/// When writes are acknowledged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum DurabilityArg {
  /// On disk before the write returns (safest).
  Each,
  /// On disk within --sync-interval-ms of returning.
  Batch,
  /// Left to the operating system (survives process crashes only).
  None,
}

/// The data directory and engine settings.
#[derive(Clone, Debug, Args)]
pub struct DataArgs {
  /// Data directory (created if missing).
  #[arg(long, value_name = "DIR")]
  pub data: PathBuf,
  /// When writes are acknowledged.
  #[arg(long, value_enum, default_value_t = DurabilityArg::Each)]
  pub durability: DurabilityArg,
  /// Longest delay before a write is on disk with --durability batch.
  #[arg(long, value_name = "MS", default_value_t = 10)]
  pub sync_interval_ms: u64,
  /// Documents kept in memory per collection before they are written to
  /// an on-disk segment (default 50000).
  #[arg(long, value_name = "N")]
  pub memtable_max_docs: Option<usize>,
  /// Do not merge on-disk segments in the background.
  #[arg(long)]
  pub no_auto_compact: bool,
  /// If another process has the database open, wait up to this many
  /// seconds for it to close it (default: fail at once). A writer that
  /// waits goes ahead of readers that arrive after it.
  #[arg(long, value_name = "S", default_value_t = 0.0)]
  pub lock_timeout: f64,
  /// Directory of the embedding models (see `muninn model`).
  #[command(flatten)]
  pub models: ModelsDirArgs,
}

/// Where embedding models are, and how many threads embed.
#[derive(Clone, Debug, Default, Args)]
pub struct ModelsDirArgs {
  /// Directory holding the embedding models that collections use, one
  /// subdirectory per model (default: muninn/models in the user's data
  /// directory, e.g. ~/.local/share/muninn/models).
  #[arg(long = "models", value_name = "DIR", env = "MUNINN_MODELS")]
  pub dir: Option<PathBuf>,
  /// Threads that compute embeddings (default: half the processors, at
  /// most 8).
  #[arg(long, value_name = "N", default_value_t = 0)]
  pub embed_threads: usize,
}

impl ModelsDirArgs {
  /// Applies these settings to `o`.
  pub fn apply(&self, mut o: Options) -> Options {
    if let Some(d) = &self.dir {
      o = o.models_dir(d);
    }
    o.embed_threads(self.embed_threads)
  }

  /// The models directory in effect.
  pub fn resolve(&self) -> std::result::Result<PathBuf, String> {
    self
      .dir
      .clone()
      .or_else(muninn::embed::models_dir)
      .ok_or_else(|| {
        "no models directory: pass --models or set MUNINN_MODELS".to_string()
      })
  }
}

impl DataArgs {
  /// The engine options these flags describe.
  pub fn options(&self) -> Options {
    let mut o = Options::default().durability(match self.durability {
      DurabilityArg::Each => Durability::SyncEachWrite,
      DurabilityArg::Batch => Durability::SyncBatch {
        max_delay: Duration::from_millis(self.sync_interval_ms.max(1)),
      },
      DurabilityArg::None => Durability::NoSync,
    });
    if let Some(n) = self.memtable_max_docs {
      o = o.memtable_max_docs(n);
    }
    if self.lock_timeout.is_finite() && self.lock_timeout > 0.0 {
      o = o.lock_timeout(Duration::from_secs_f64(self.lock_timeout.min(1e9)));
    }
    self.models.apply(o.auto_compact(!self.no_auto_compact))
  }

  /// Opens the database.
  pub fn open(&self) -> Result<Database> {
    Database::open(&self.data, self.options())
  }
}

/// Log verbosity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum LogLevel {
  /// Errors only.
  Error,
  /// Errors and warnings.
  Warn,
  /// Startup, shutdown and errors.
  Info,
  /// Also every request.
  Debug,
}

/// Keeping the database in RAM (`muninn serve`).
#[derive(Clone, Debug, Default, Args)]
pub struct MemoryArgs {
  /// Read every collection into RAM before listening, so the first
  /// searches are as fast as later ones (progress is logged). Segments
  /// written later are read in too. The OS may still page them out under
  /// memory pressure; --lock-memory prevents that.
  #[arg(long)]
  pub preload: bool,
  /// Lock every collection in RAM so it is never paged out (implies
  /// --preload). The process must be allowed to lock that much memory:
  /// raise the limit with `ulimit -l unlimited`, LimitMEMLOCK=infinity
  /// (systemd) or --ulimit memlock=-1:-1 (Docker). Starting fails with
  /// the size needed if the limit is too small.
  #[arg(long)]
  pub lock_memory: bool,
}

impl MemoryArgs {
  /// Applies these flags to `o`, logging preload progress.
  pub fn apply(&self, o: Options) -> Options {
    if !(self.preload || self.lock_memory) {
      return o;
    }
    o.preload(self.preload)
      .lock_memory(self.lock_memory)
      .preload_progress(log_preload)
  }
}

/// `n` bytes in the largest unit that keeps it at least 1: `3.6 GiB`.
fn short_size(n: u64) -> String {
  const UNITS: [&str; 5] = ["KiB", "MiB", "GiB", "TiB", "PiB"];
  if n < 1024 {
    return format!("{n} bytes");
  }
  let mut v = n as f64 / 1024.0;
  let mut u = 0;
  while v >= 1024.0 && u + 1 < UNITS.len() {
    v /= 1024.0;
    u += 1;
  }
  format!("{v:.1} {}", UNITS[u])
}

/// Logs the progress of reading a collection into RAM.
fn log_preload(p: &muninn::PreloadProgress) {
  let secs = p.elapsed.as_secs_f64();
  let (name, total) = (&p.collection, short_size(p.total_bytes));
  if p.finished {
    tracing::info!("collection {name:?}: {total} read into RAM in {secs:.1} s");
  } else if p.done_bytes == 0 {
    tracing::info!("collection {name:?}: reading {total} into RAM");
  } else {
    let pct = p.done_bytes as f64 * 100.0 / p.total_bytes.max(1) as f64;
    tracing::info!(
      "collection {name:?}: {pct:.0}% read into RAM ({} of {total}, \
       {secs:.0} s)",
      short_size(p.done_bytes)
    );
  }
}

/// `muninn serve`.
#[derive(Clone, Debug, Args)]
pub struct ServeArgs {
  /// Data directory and engine settings.
  #[command(flatten)]
  pub data: DataArgs,
  /// Keeping the database in RAM.
  #[command(flatten)]
  pub memory: MemoryArgs,
  /// Address to listen on. Keep 127.0.0.1 unless the port is protected
  /// by a firewall. Any other address needs an API key, client
  /// certificates (--tls-client-ca) or --insecure-no-auth.
  #[arg(long, default_value = "127.0.0.1:7700")]
  pub addr: String,
  /// Listen on a non-loopback address without an API key. Anyone who can
  /// reach the port can then read and change all data.
  #[arg(
    long,
    env = "MUNINN_INSECURE_NO_AUTH",
    hide_env_values = true,
    value_parser = clap::builder::BoolishValueParser::new(),
    action = clap::ArgAction::SetTrue
  )]
  pub insecure_no_auth: bool,
  /// Require "Authorization: Bearer KEY" on every request except
  /// /v1/health; this key may do everything. Prefer the environment
  /// variable: command lines are visible to other users.
  #[arg(long, env = "MUNINN_API_KEY", hide_env_values = true)]
  pub api_key: Option<String>,
  /// Access file (TOML): API keys with roles and collections, single
  /// sign-on with an identity provider's tokens, trusted proxy headers,
  /// audit log. Read again when it changes. Works together with
  /// --api-key.
  #[arg(
    long,
    value_name = "FILE",
    env = "MUNINN_AUTH_CONFIG",
    hide_env_values = true
  )]
  pub auth_config: Option<PathBuf>,
  /// Also accept this host name in Host and Origin headers (repeatable
  /// or comma-separated; "*" accepts any). localhost, 127.0.0.1, ::1 and
  /// the --addr host are always accepted.
  #[arg(
    long,
    value_name = "HOST",
    env = "MUNINN_ALLOWED_HOSTS",
    hide_env_values = true,
    value_delimiter = ','
  )]
  pub allowed_host: Vec<String>,
  /// Largest request body, e.g. 1048576, 512KiB, 16MiB.
  #[arg(long, value_name = "SIZE", default_value = "16MiB",
        value_parser = parse_size)]
  pub body_limit: usize,
  /// Longest line of a bulk import body.
  #[arg(long, value_name = "SIZE", default_value = "1MiB",
        value_parser = parse_size)]
  pub bulk_line_limit: usize,
  /// Request bodies held in memory at once over all requests; requests
  /// beyond it are refused with 503.
  #[arg(long, value_name = "SIZE", default_value = "64MiB",
        value_parser = parse_size)]
  pub max_body_in_flight: usize,
  /// Documents per write batch of the bulk import endpoint.
  #[arg(long, value_name = "N", default_value_t = 1000,
        value_parser = clap::value_parser!(u64).range(1..=crate::MAX_BULK_BATCH as u64))]
  pub bulk_batch: u64,
  /// Open connections; further ones are closed at once.
  #[arg(long, value_name = "N", default_value_t = 512,
        value_parser = clap::value_parser!(u64).range(1..))]
  pub max_connections: u64,
  /// Requests in flight; further ones are refused with 503.
  #[arg(long, value_name = "N", default_value_t = 256,
        value_parser = clap::value_parser!(u64).range(1..))]
  pub max_requests: u64,
  /// Bulk imports in flight; further ones are refused with 503.
  #[arg(long, value_name = "N", default_value_t = 2,
        value_parser = clap::value_parser!(u64).range(1..))]
  pub max_bulk: u64,
  /// Seconds a client may take to send request headers; also the
  /// longest idle time of a keep-alive connection.
  #[arg(long, value_name = "S", default_value_t = 10,
        value_parser = clap::value_parser!(u64).range(1..))]
  pub header_timeout: u64,
  /// Seconds a client may take to send a request body.
  #[arg(long, value_name = "S", default_value_t = 60,
        value_parser = clap::value_parser!(u64).range(1..))]
  pub body_timeout: u64,
  /// Longest pause, in seconds, within a bulk import body.
  #[arg(long, value_name = "S", default_value_t = 30,
        value_parser = clap::value_parser!(u64).range(1..))]
  pub bulk_idle_timeout: u64,
  /// On shutdown, seconds open requests may take to finish. A second
  /// Ctrl-C or SIGTERM stops waiting; a third exits at once.
  #[arg(long, value_name = "S", default_value_t = 30)]
  pub shutdown_timeout: u64,
  /// Worker threads for network I/O (default: one per CPU).
  #[arg(long, value_name = "N")]
  pub threads: Option<usize>,
  /// Log verbosity (logs go to standard error).
  #[arg(long, value_enum, default_value_t = LogLevel::Info)]
  pub log_level: LogLevel,
  /// Allow backups through POST /v1/backup, written into this directory
  /// (created if missing). Without it the endpoint is turned off.
  #[arg(long, value_name = "DIR")]
  pub backup_dir: Option<PathBuf>,
  /// Serve the database read-only: change nothing in it (it may be on
  /// read-only storage, a backup or a snapshot) and answer every write
  /// with 403 read_only. The directory must exist. Writers (an indexer,
  /// another server) can keep writing the database meanwhile; each
  /// request sees what they wrote up to then.
  #[arg(long, conflicts_with = "backup_dir")]
  pub read_only: bool,
  /// With --read-only: keep writers out while this server runs, and
  /// serve the database as it was when the server started (how
  /// --read-only worked before 1.3).
  #[arg(long, requires = "read_only")]
  pub block_writers: bool,
  /// Serve HTTPS with the certificate in this PEM file (the server's
  /// certificate first, then its intermediates). Needs --tls-key. The
  /// files are reloaded when they change and on SIGHUP (Unix).
  #[arg(
    long,
    value_name = "PEM",
    env = "MUNINN_TLS_CERT",
    hide_env_values = true,
    requires = "tls_key"
  )]
  pub tls_cert: Option<PathBuf>,
  /// The private key of --tls-cert (PEM).
  #[arg(
    long,
    value_name = "PEM",
    env = "MUNINN_TLS_KEY",
    hide_env_values = true,
    requires = "tls_cert"
  )]
  pub tls_key: Option<PathBuf>,
  /// Require client certificates signed by a CA in this PEM file (mutual
  /// TLS); connections without one are refused.
  #[arg(
    long,
    value_name = "PEM",
    env = "MUNINN_TLS_CLIENT_CA",
    hide_env_values = true,
    requires = "tls_cert"
  )]
  pub tls_client_ca: Option<PathBuf>,
  /// Seconds between checks of the TLS files for changes (0: never; at
  /// most 86400; on Unix, SIGHUP still reloads). A TLS handshake must
  /// finish within --header-timeout.
  #[arg(long, value_name = "S", default_value_t = 5,
        value_parser = clap::value_parser!(u64).range(0..=86_400))]
  pub tls_reload_interval: u64,
  /// Let AI agents use the database through the Model Context Protocol
  /// at /mcp (Streamable HTTP), with the same credentials, roles, limits
  /// and audit log as /v1. Callers with the write role also get the
  /// tools that add and delete documents.
  #[arg(
    long,
    env = "MUNINN_MCP",
    hide_env_values = true,
    value_parser = clap::builder::BoolishValueParser::new(),
    action = clap::ArgAction::SetTrue
  )]
  pub mcp: bool,
  /// Offer only the MCP tools that read, whatever the caller's role.
  #[arg(
    long,
    env = "MUNINN_MCP_READ_ONLY",
    hide_env_values = true,
    value_parser = clap::builder::BoolishValueParser::new(),
    action = clap::ArgAction::SetTrue,
    requires = "mcp"
  )]
  pub mcp_read_only: bool,
  /// The URL MCP clients use for /mcp, when it differs from what this
  /// server sees (behind a reverse proxy that terminates TLS), e.g.
  /// https://search.example.com/mcp. Named as the resource in the OAuth
  /// metadata at /.well-known/oauth-protected-resource.
  #[arg(
    long,
    value_name = "URL",
    env = "MUNINN_MCP_PUBLIC_URL",
    hide_env_values = true,
    requires = "mcp"
  )]
  pub mcp_public_url: Option<String>,
}

impl ServeArgs {
  /// The server settings these flags describe.
  pub fn config(&self) -> ServerConfig {
    let secs = Duration::from_secs;
    let mut cfg = ServerConfig {
      body_limit: self.body_limit,
      bulk_line_limit: self.bulk_line_limit,
      bulk_batch: self.bulk_batch as usize,
      max_body_bytes_in_flight: self.max_body_in_flight,
      max_connections: self.max_connections as usize,
      max_requests: self.max_requests as usize,
      max_bulk: self.max_bulk as usize,
      header_timeout: secs(self.header_timeout),
      body_timeout: secs(self.body_timeout),
      bulk_idle_timeout: secs(self.bulk_idle_timeout),
      shutdown_timeout: secs(self.shutdown_timeout),
      api_key: self.api_key.clone().filter(|k| !k.is_empty()),
      backup_dir: self.backup_dir.clone(),
      tls: self
        .tls_cert
        .clone()
        .zip(self.tls_key.clone())
        .map(|(c, k)| {
          TlsConfig::new(c, k)
            .client_ca(self.tls_client_ca.clone())
            .reload_interval(secs(self.tls_reload_interval))
            .handshake_timeout(secs(self.header_timeout))
        }),
      mcp: match (self.mcp, self.mcp_read_only) {
        (false, _) => McpMode::Off,
        (true, true) => McpMode::ReadOnly,
        (true, false) => McpMode::ReadWrite,
      },
      mcp_public_url: self.mcp_public_url.clone().filter(|u| !u.is_empty()),
      ..ServerConfig::default()
    };
    let host = crate::guard::host_of(&self.addr);
    if !matches!(host.as_str(), "" | "0.0.0.0" | "::") {
      cfg = cfg.allow_host(&host);
    }
    for h in &self.allowed_host {
      cfg = cfg.allow_host(h);
    }
    cfg
  }
}

/// `muninn import`.
#[derive(Clone, Debug, Args)]
pub struct ImportArgs {
  /// Data directory and engine settings.
  #[command(flatten)]
  pub data: DataArgs,
  /// Collection to import into.
  #[arg(long)]
  pub collection: String,
  /// Create the collection with this schema (JSON file) if it does not
  /// exist. If it exists, its schema must be the same.
  #[arg(long, value_name = "FILE")]
  pub create_schema: Option<PathBuf>,
  /// Documents per write batch (each batch is stored all-or-nothing).
  #[arg(long, value_name = "N", default_value_t = 1000,
        value_parser = clap::value_parser!(u64).range(1..=1_000_000))]
  pub batch: u64,
  /// Do not write the imported documents to segments at the end.
  #[arg(long)]
  pub no_flush: bool,
  /// No progress output.
  #[arg(long, short)]
  pub quiet: bool,
  /// JSONL file, one document per line; `-` reads standard input.
  pub file: PathBuf,
}

/// `muninn search`.
#[derive(Clone, Debug, Args)]
pub struct SearchArgs {
  /// Data directory and engine settings.
  #[command(flatten)]
  pub data: DataArgs,
  /// Collection to search.
  #[arg(long)]
  pub collection: String,
  /// Query text.
  #[arg(long)]
  pub text: Option<String>,
  /// How --text is searched without --vector-file: keyword (BM25, the
  /// default), semantic (by meaning) or hybrid (both); the last two need
  /// a collection with an embedding model.
  #[arg(long, value_enum)]
  pub mode: Option<SearchMode>,
  /// JSON file holding the query vector: `[0.1, ...]` or
  /// `{"vector": [0.1, ...]}`.
  #[arg(long, value_name = "FILE")]
  pub vector_file: Option<PathBuf>,
  /// Payload filter in the JSON filter language, e.g.
  /// '{"eq":{"lang":"en"}}'.
  #[arg(long, value_name = "JSON")]
  pub filter: Option<String>,
  /// Number of results.
  #[arg(short, long, default_value_t = 10)]
  pub k: usize,
  /// HNSW candidate-list size.
  #[arg(long)]
  pub ef: Option<usize>,
  /// Text fields to search, comma separated (default: all).
  #[arg(long, value_delimiter = ',')]
  pub fields: Option<Vec<String>>,
  /// Hybrid fusion as JSON, e.g. '{"weighted":{"vector":0.7,"text":0.3}}'.
  #[arg(long, value_name = "JSON")]
  pub fusion: Option<String>,
  /// Include each hit's payload.
  #[arg(long)]
  pub with_payload: bool,
}

/// How `muninn search --text` searches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SearchMode {
  /// The words of the text (BM25).
  Keyword,
  /// The meaning of the text (its embedding).
  Semantic,
  /// Both, fused.
  Hybrid,
}

/// `muninn model`.
#[derive(Clone, Debug, Args)]
pub struct ModelArgs {
  /// What to do.
  #[command(subcommand)]
  pub command: ModelCommand,
}

/// `muninn model` subcommands.
#[derive(Clone, Debug, Subcommand)]
pub enum ModelCommand {
  /// List the models muninn knows by name, and whether each is in the
  /// models directory.
  List(ModelListArgs),
  /// Download a known model from Hugging Face into the models directory
  /// and check every file against its published SHA-256.
  Fetch(ModelFetchArgs),
}

/// `muninn model list`.
#[derive(Clone, Debug, Args)]
pub struct ModelListArgs {
  /// Models directory.
  #[command(flatten)]
  pub models: ModelsDirArgs,
  /// Print JSON instead of a table.
  #[arg(long)]
  pub json: bool,
}

/// `muninn model fetch`.
#[derive(Clone, Debug, Args)]
pub struct ModelFetchArgs {
  /// Models directory.
  #[command(flatten)]
  pub models: ModelsDirArgs,
  /// No progress output.
  #[arg(long, short)]
  pub quiet: bool,
  /// The model's name, as `muninn model list` shows it.
  pub name: String,
}

/// `muninn embed`.
#[derive(Clone, Debug, Args)]
pub struct EmbedArgs {
  /// Models directory and threads.
  #[command(flatten)]
  pub models: ModelsDirArgs,
  /// The model: a known model's name, or a directory under the models
  /// directory (then --pooling is needed).
  #[arg(long)]
  pub model: String,
  /// Embed the texts as search queries (with the model's query prefix);
  /// by default they are embedded as documents.
  #[arg(long)]
  pub query: bool,
  /// Pooling of a model muninn does not know: cls or mean.
  #[arg(long, value_name = "POOLING")]
  pub pooling: Option<String>,
  /// Tokens per text of a model muninn does not know (default 512).
  #[arg(long, value_name = "N")]
  pub max_tokens: Option<usize>,
  /// The texts; without any, one text per line of standard input.
  pub texts: Vec<String>,
}

/// `muninn compact`.
#[derive(Clone, Debug, Args)]
pub struct CompactArgs {
  /// Data directory and engine settings.
  #[command(flatten)]
  pub data: DataArgs,
  /// Collection to compact.
  #[arg(long)]
  pub collection: String,
}

/// `muninn backup`.
#[derive(Clone, Debug, Args)]
#[command(group(clap::ArgGroup::new("source").required(true).multiple(true)
  .args(["data", "server"])))]
pub struct BackupArgs {
  /// Data directory to back up. If a server is running on it, the backup
  /// is made by that server (see --server).
  #[arg(long, value_name = "DIR")]
  pub data: Option<PathBuf>,
  /// Address of the running server to ask for the backup, if --data is
  /// in use or not given. The server must run with --backup-dir, and
  /// --to must lie inside that directory.
  #[arg(long, value_name = "URL")]
  pub server: Option<String>,
  /// API key of the server. Prefer the environment variable.
  #[arg(long, env = "MUNINN_API_KEY", hide_env_values = true)]
  pub api_key: Option<String>,
  /// HTTPS settings for --server.
  #[command(flatten)]
  pub tls: TlsClientArgs,
  /// New directory for the backup (must not exist or be empty).
  #[arg(long, value_name = "DIR")]
  pub to: PathBuf,
  /// Back up only this collection (repeatable; default all).
  #[arg(long, value_name = "NAME")]
  pub collection: Vec<String>,
  /// Copy every file, even where hard links would do (a backup on the
  /// database's own disk otherwise shares its files and its failures).
  #[arg(long)]
  pub copy: bool,
}

/// How a command that talks to a server over https trusts it, and the
/// client certificate it presents.
#[derive(Clone, Debug, Args)]
pub struct TlsClientArgs {
  /// Also trust the CAs in this PEM file for an https:// server (the
  /// system's CA certificates are always trusted).
  #[arg(
    long,
    value_name = "PEM",
    env = "MUNINN_TLS_CA",
    hide_env_values = true
  )]
  pub tls_ca: Option<PathBuf>,
  /// Client certificate (PEM) for a server that requires one (mutual
  /// TLS). Needs --tls-client-key.
  #[arg(
    long,
    value_name = "PEM",
    env = "MUNINN_TLS_CLIENT_CERT",
    hide_env_values = true,
    requires = "tls_client_key"
  )]
  pub tls_client_cert: Option<PathBuf>,
  /// The private key of --tls-client-cert (PEM).
  #[arg(
    long,
    value_name = "PEM",
    env = "MUNINN_TLS_CLIENT_KEY",
    hide_env_values = true,
    requires = "tls_client_cert"
  )]
  pub tls_client_key: Option<PathBuf>,
}

impl TlsClientArgs {
  /// The client TLS settings these flags describe.
  pub(crate) fn config(&self) -> TlsClientConfig {
    TlsClientConfig {
      ca: self.tls_ca.clone(),
      client_cert: self.tls_client_cert.clone(),
      client_key: self.tls_client_key.clone(),
    }
  }
}

/// `muninn mcp`.
#[derive(Clone, Debug, Args)]
#[command(group(clap::ArgGroup::new("source").required(true)
  .args(["data", "url"])))]
pub struct McpArgs {
  /// Data directory to open directly; it must exist. Without --read-only
  /// it is opened for writing, so no other program may be writing it;
  /// with --read-only, writers and other readers may have it open too.
  #[arg(long, value_name = "DIR")]
  pub data: Option<PathBuf>,
  /// Address of a running server to forward to instead, e.g.
  /// http://127.0.0.1:7700 (its /mcp endpoint: start it with --mcp). The
  /// server's API key, roles, limits and audit log apply.
  #[arg(long, value_name = "URL")]
  pub url: Option<String>,
  /// Offer only the tools that read: list collections, search, fetch and
  /// page through documents. With --data the database is opened
  /// read-only: writers (an indexer, a server) can keep writing it
  /// meanwhile, and every request sees what they wrote up to then.
  #[arg(long)]
  pub read_only: bool,
  /// With --data --read-only: keep writers out while this process runs,
  /// and serve the database as it was when it started (how --read-only
  /// worked before 1.3).
  #[arg(long, requires = "read_only")]
  pub block_writers: bool,
  /// API key (or identity-provider token) for --url. Prefer the
  /// environment variable.
  #[arg(long, env = "MUNINN_API_KEY", hide_env_values = true)]
  pub api_key: Option<String>,
  /// HTTPS settings for --url.
  #[command(flatten)]
  pub tls: TlsClientArgs,
  /// When writes are acknowledged (with --data).
  #[arg(long, value_enum, default_value_t = DurabilityArg::Each)]
  pub durability: DurabilityArg,
  /// Longest delay before a write is on disk with --durability batch.
  #[arg(long, value_name = "MS", default_value_t = 10)]
  pub sync_interval_ms: u64,
  /// If another process has the database open, wait up to this many
  /// seconds for it to close it (with --data; default: fail at once).
  #[arg(long, value_name = "S", default_value_t = 0.0)]
  pub lock_timeout: f64,
  /// Log verbosity (logs go to standard error; standard output carries
  /// only protocol messages).
  #[arg(long, value_enum, default_value_t = LogLevel::Warn)]
  pub log_level: LogLevel,
  /// Embedding models (with --data), for collections that search by
  /// meaning.
  #[command(flatten)]
  pub models: ModelsDirArgs,
}

/// `muninn restore`.
#[derive(Clone, Debug, Args)]
pub struct RestoreArgs {
  /// The backup to restore (verified first).
  #[arg(long, value_name = "DIR")]
  pub from: PathBuf,
  /// New data directory (must not exist or be empty).
  #[arg(long, value_name = "DIR")]
  pub data: PathBuf,
}

/// `muninn check`.
#[derive(Clone, Debug, Args)]
pub struct CheckArgs {
  /// Data directory or backup to verify.
  #[arg(long, value_name = "DIR")]
  pub data: PathBuf,
  /// Print the report as JSON.
  #[arg(long)]
  pub json: bool,
  /// Also print notes (harmless findings) for collections without
  /// problems.
  #[arg(long, short)]
  pub verbose: bool,
}

/// `muninn auth`.
#[derive(Clone, Debug, Args)]
pub struct AuthArgs {
  /// What to do.
  #[command(subcommand)]
  pub command: AuthCommand,
}

/// `muninn auth` subcommands.
#[derive(Clone, Debug, Subcommand)]
pub enum AuthCommand {
  /// Make a new random API key. The key goes to standard error, shown
  /// only now; the entry for the access file (with the key's SHA-256, not
  /// the key) to standard output, e.g. `>> access.toml`.
  NewKey(KeyEntryArgs),
  /// Print the access-file entry of an existing key, read from standard
  /// input (for example the value of MUNINN_API_KEY).
  HashKey(KeyEntryArgs),
  /// Check an access file and print what it grants. Exit code 0: it
  /// loads; 1: it does not.
  Check(AuthCheckArgs),
}

/// A role of the access file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum RoleArg {
  /// Search, fetch and list documents, describe collections.
  Read,
  /// Also write and delete documents, flush.
  Write,
  /// Also create and drop collections, compact, backups, metrics.
  Admin,
}

/// The settings of a `[[key]]` entry.
#[derive(Clone, Debug, Args)]
pub struct KeyEntryArgs {
  /// Name of the key, shown in the audit log and metrics.
  #[arg(long)]
  pub name: String,
  /// What the key may do.
  #[arg(long, value_enum)]
  pub role: RoleArg,
  /// A collection the key may use (repeatable; default all).
  #[arg(long = "collection", value_name = "NAME")]
  pub collections: Vec<String>,
}

/// `muninn auth check`.
#[derive(Clone, Debug, Args)]
pub struct AuthCheckArgs {
  /// The access file.
  pub file: PathBuf,
}

/// Default address of a local server.
pub const DEFAULT_SERVER: &str = "http://127.0.0.1:7700";

/// Parses a byte size: a number with an optional unit (`B`, `K`/`KB`/
/// `KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`; all units are powers of 1024).
pub fn parse_size(s: &str) -> std::result::Result<usize, String> {
  let t = s.trim();
  let split = t.find(|c: char| !c.is_ascii_digit()).unwrap_or(t.len());
  let (num, unit) = t.split_at(split);
  let n: usize = num
    .parse()
    .map_err(|_| format!("{s:?} is not a size like 1048576 or 64MiB"))?;
  let mult: usize = match unit.trim().to_ascii_lowercase().as_str() {
    "" | "b" => 1,
    "k" | "kb" | "kib" => 1 << 10,
    "m" | "mb" | "mib" => 1 << 20,
    "g" | "gb" | "gib" => 1 << 30,
    u => return Err(format!("unknown size unit {u:?} in {s:?}")),
  };
  match n.checked_mul(mult) {
    Some(0) => Err("size must be positive".into()),
    Some(v) => Ok(v),
    None => Err(format!("size {s:?} is too large")),
  }
}

/// Runs the tool with the process's arguments.
pub fn main() -> ExitCode {
  let cli = Cli::parse();
  let r = match cli.command {
    Command::Serve(a) => serve(a),
    Command::Import(a) => import(a),
    Command::Search(a) => search(a),
    Command::Stats(a) => stats(a),
    Command::Compact(a) => compact(a),
    Command::Backup(a) => backup(a),
    Command::Restore(a) => restore(a),
    Command::Check(a) => return check(a),
    Command::Auth(a) => auth(a),
    Command::Mcp(a) => mcp(a),
    Command::Model(a) => match a.command {
      ModelCommand::List(a) => crate::models::list(&a),
      ModelCommand::Fetch(a) => crate::models::fetch(&a),
    },
    Command::Embed(a) => crate::models::embed(&a),
  };
  match r {
    Ok(()) => ExitCode::SUCCESS,
    Err(e) => {
      eprintln!("error: {e}");
      ExitCode::FAILURE
    }
  }
}

type CliResult = std::result::Result<(), Box<dyn std::error::Error>>;

/// Logs to standard error at `level`; the audit log (target
/// `muninn::audit`) is shown at every level (the access file turns it
/// off).
fn init_logging(level: LogLevel) {
  use tracing_subscriber::prelude::*;
  let level = match level {
    LogLevel::Error => tracing::Level::ERROR,
    LogLevel::Warn => tracing::Level::WARN,
    LogLevel::Info => tracing::Level::INFO,
    LogLevel::Debug => tracing::Level::DEBUG,
  };
  let filter = tracing_subscriber::filter::Targets::new()
    .with_default(level)
    .with_target(crate::auth::AUDIT_TARGET, tracing::Level::INFO);
  let out = tracing_subscriber::fmt::layer()
    .with_writer(std::io::stderr)
    .with_ansi(false)
    .with_target(false);
  let _ = tracing_subscriber::registry()
    .with(out)
    .with(filter)
    .try_init();
}

/// Whether `addr` (`host:port`) only reaches this machine: every address
/// it resolves to is a loopback address. An address that does not resolve
/// does not count as loopback (binding it would fail anyway).
fn is_loopback(addr: &str) -> bool {
  use std::net::ToSocketAddrs;
  match addr.to_socket_addrs() {
    Ok(mut addrs) => addrs.all(|a| a.ip().is_loopback()),
    Err(_) => false,
  }
}

/// `muninn serve`: runs until SIGINT/SIGTERM, then flushes and closes.
pub fn serve(a: ServeArgs) -> CliResult {
  init_logging(a.log_level);
  let mut cfg = a.config();
  // Checked before the database is opened, with a message naming the
  // file at fault.
  if let Some(t) = &cfg.tls {
    crate::tls::Tls::check(t)?;
  }
  if let Some(path) = &a.auth_config {
    let access = Access::load(path)?;
    tracing::info!(
      "access rules from {}: {}",
      path.display(),
      access.summary()
    );
    for w in access.warnings() {
      tracing::warn!("{}: {w}", path.display());
    }
    tracing::info!(
      "{} is checked for changes every 2 s; a version that does not load is \
       logged (again every minute) and the rules in force stay until it \
       is fixed (metric muninn_access_reload_failed)",
      path.display()
    );
    if cfg.api_key.is_some() {
      tracing::warn!(
        "--api-key (MUNINN_API_KEY) is set beside the access file: that key \
         may do everything, whatever the access file says; move it into \
         the file with `muninn auth hash-key` to give it a role"
      );
    }
    cfg.access = Some(access);
  }
  // Credentials a client sends (keys, tokens) and client certificates
  // both authenticate every request.
  let bearer = cfg.api_key.is_some() || cfg.access.is_some();
  let authenticated =
    bearer || cfg.tls.as_ref().is_some_and(|t| t.client_ca.is_some());
  let loopback = is_loopback(&a.addr);
  if !authenticated && !loopback {
    if !a.insecure_no_auth {
      return Err(
        format!(
          "refusing to listen on {} without an API key: anyone who can \
           reach it could read and change all data. Set MUNINN_API_KEY \
           (or --api-key) or --auth-config FILE, require client \
           certificates (--tls-client-ca), listen on 127.0.0.1, or pass \
           --insecure-no-auth (MUNINN_INSECURE_NO_AUTH=1) if the port is \
           protected otherwise",
          a.addr
        )
        .into(),
      );
    }
    tracing::warn!(
      "listening on {} without an API key (--insecure-no-auth): anyone \
       who can reach it can read and change all data",
      a.addr
    );
  }
  if bearer && !loopback && cfg.tls.is_none() {
    tracing::warn!(
      "API keys and tokens travel unencrypted: {} is not a loopback \
       address and this server speaks plain HTTP; anyone on the network \
       path can read them. Serve HTTPS (--tls-cert, --tls-key), put a TLS \
       proxy in front of it, or keep the network private",
      a.addr
    );
  }
  if cfg.allowed_hosts.iter().any(|h| h == "*") && !bearer {
    tracing::warn!(
      "any Host is accepted and no API key is set: web pages can reach this \
       server through DNS rebinding"
    );
  }
  if let Some(dir) = &cfg.backup_dir {
    std::fs::create_dir_all(dir)
      .map_err(|e| format!("backup directory {}: {e}", dir.display()))?;
    tracing::info!("backups allowed into {}", dir.display());
  }
  let mut rt = tokio::runtime::Builder::new_multi_thread();
  // Requests run their engine work in place, which needs a spare thread
  // each; bulk imports and closing need a few more.
  rt.enable_all()
    .thread_name("muninn-http")
    .max_blocking_threads(cfg.max_requests + cfg.max_bulk + 32);
  if let Some(n) = a.threads {
    rt.worker_threads(n.max(1));
  }
  let rt = rt.build()?;
  let opts = a.memory.apply(a.data.options());
  let db = if a.read_only {
    tracing::info!("opening {} read-only", a.data.data.display());
    Database::open_read_only(
      &a.data.data,
      opts.beside_writer(!a.block_writers),
    )?
  } else {
    tracing::info!("opening {}", a.data.data.display());
    Database::open(&a.data.data, opts)?
  };
  let db = Arc::new(db);
  for (name, reason) in db.open_failures() {
    tracing::error!("collection {name:?} is unavailable: {reason}");
  }
  let scheme = if cfg.tls.is_some() { "https" } else { "http" };
  if a.memory.lock_memory {
    let n = short_size(muninn::store::locked_bytes());
    tracing::info!("{n} locked in RAM");
  }
  let state = AppState::new(db.clone(), cfg);
  let r = rt.block_on(async {
    let listener = tokio::net::TcpListener::bind(&a.addr).await?;
    tracing::info!("listening on {scheme}://{}", listener.local_addr()?);
    let signals = crate::Signals::listen()?;
    crate::serve(listener, state, signals.nth(1), signals.nth(2)).await?;
    // Flush and close; one more signal exits without waiting (the
    // write-ahead log already holds every acknowledged write).
    let forced = signals.count() >= 2;
    let wait = Duration::from_secs(if forced { 2 } else { 30 });
    if db.is_read_only() {
      tracing::info!("closing the database");
    } else {
      tracing::info!("flushing and closing the database");
    }
    let mut closing = tokio::task::spawn_blocking(move || crate::close(db, wait));
    tokio::select! {
      r = &mut closing => r.map_err(std::io::Error::other)?.map_err(std::io::Error::other),
      () = signals.nth(signals.count() + 1) => {
        tracing::error!("exiting before the database finished closing");
        std::process::exit(130);
      }
    }
  });
  rt.shutdown_timeout(Duration::from_secs(1));
  r?;
  Ok(())
}

/// `muninn mcp`: answers MCP messages on standard input and output until
/// the input ends.
pub fn mcp(a: McpArgs) -> CliResult {
  init_logging(a.log_level);
  let stdin = std::io::stdin();
  let mut input = stdin.lock();
  let output = Box::new(std::io::stdout());
  if let Some(url) = &a.url {
    let key = a.api_key.clone();
    let remote = Remote::new(url, key, a.tls.config(), a.read_only)?;
    tracing::info!("forwarding MCP messages to {url}");
    crate::mcp::stdio::run(&remote, &mut input, output)?;
    return Ok(());
  }
  let Some(dir) = &a.data else {
    return Err("pass --data DIR or --url URL".into());
  };
  // An agent started in another working directory would otherwise get a
  // new, empty database (and it cannot create collections).
  if !dir.is_dir() {
    let abs = std::path::absolute(dir).unwrap_or_else(|_| dir.clone());
    return Err(
      format!(
        "{} is not a data directory (it does not exist); pass the path of \
         an existing database to --data, absolute if the client starts \
         muninn in another working directory",
        abs.display()
      )
      .into(),
    );
  }
  let data = DataArgs {
    data: dir.clone(),
    durability: a.durability,
    sync_interval_ms: a.sync_interval_ms,
    memtable_max_docs: None,
    no_auto_compact: false,
    lock_timeout: a.lock_timeout,
    models: a.models.clone(),
  };
  let opened = if a.read_only {
    Database::open_read_only(
      dir,
      data.options().beside_writer(!a.block_writers),
    )
  } else {
    data.open()
  };
  let db = Arc::new(opened.map_err(|e| {
    format!(
      "{}: {e} (to use a database a server has open, pass --url with the \
       server's address)",
      dir.display()
    )
  })?);
  for (name, reason) in db.open_failures() {
    tracing::error!("collection {name:?} is unavailable: {reason}");
  }
  let mode = if a.read_only {
    McpMode::ReadOnly
  } else {
    McpMode::ReadWrite
  };
  let state = AppState::new(db.clone(), ServerConfig::default().mcp(mode));
  let local = Local::new(state);
  tracing::info!("serving {} over MCP", dir.display());
  let r = crate::mcp::stdio::run(&local, &mut input, output);
  drop(local.into_state());
  let closed = crate::close(db, Duration::from_secs(30));
  r?;
  closed?;
  Ok(())
}

/// Counts and timings of an import.
#[derive(Clone, Copy, Debug)]
pub struct ImportReport {
  /// Documents stored.
  pub docs: u64,
  /// Time to read, parse and store them.
  pub elapsed: Duration,
}

/// A failed import: the error, and how many documents (whole batches
/// before the failing one) were stored before it.
#[derive(Debug)]
pub struct ImportFailure {
  /// What went wrong.
  pub error: Error,
  /// Documents stored before the error.
  pub stored: u64,
}

impl std::fmt::Display for ImportFailure {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "{}; {}", self.error, model::stored_before(self.stored))
  }
}

impl std::error::Error for ImportFailure {}

/// Bytes of complete lines read per chunk when a batch is not yet full.
const IMPORT_CHUNK_BYTES: usize = 16 << 20;

/// Imports newline-delimited JSON documents from `input` into `c`, in
/// atomic batches of `batch` documents, keeping the order of the input
/// (a later line with the same id wins). Reading, parsing (on all cores)
/// and writing overlap. `progress` is called after every batch with the
/// documents stored so far. On failure the batches before the failing
/// one stay stored, and the error says how many documents that is.
pub fn import_jsonl(
  c: &Collection,
  input: impl BufRead + Send,
  batch: usize,
  mut progress: impl FnMut(u64),
) -> std::result::Result<ImportReport, ImportFailure> {
  let batch = batch.max(1);
  let start = Instant::now();
  // (first line number, number of lines, complete lines / documents)
  let (raw_tx, raw_rx) = sync_channel::<(u64, u64, Vec<u8>)>(2);
  let (doc_tx, doc_rx) = sync_channel::<(u64, u64, Vec<Document>)>(2);
  let mut docs = 0u64;
  std::thread::scope(|s| {
    let reader = s.spawn(move || -> Result<()> {
      let mut input = input;
      let mut line = 1u64;
      loop {
        let first = line;
        let mut buf = Vec::new();
        // Lines read, and non-blank ones (documents).
        let mut n = 0u64;
        let mut docs = 0;
        while docs < batch && buf.len() < IMPORT_CHUNK_BYTES {
          let start = buf.len();
          let read = input.read_until(b'\n', &mut buf)?;
          if read == 0 {
            break;
          }
          if !buf.ends_with(b"\n") {
            buf.push(b'\n');
          }
          n += 1;
          if !buf[start..].iter().all(u8::is_ascii_whitespace) {
            docs += 1;
          }
        }
        if n == 0 {
          return Ok(());
        }
        line += n;
        if raw_tx.send((first, n, buf)).is_err() {
          return Ok(());
        }
      }
    });
    let parser = s.spawn(move || -> Result<()> {
      for (first, n, buf) in raw_rx {
        let docs = model::parse_ndjson(&buf, first)?;
        if doc_tx.send((first, n, docs)).is_err() {
          break;
        }
      }
      Ok(())
    });
    let mut write_err = None;
    for (first, n, batch) in doc_rx {
      if batch.is_empty() {
        continue;
      }
      if let Err(e) = c.upsert(&batch) {
        // Validation errors get the lines of the rejected batch.
        write_err = Some(match e {
          Error::InvalidArgument(m) => Error::InvalidArgument(format!(
            "lines {first}-{}: {m}",
            first + n - 1
          )),
          e @ Error::DimensionMismatch { .. } => Error::InvalidArgument(
            format!("lines {first}-{}: {e}", first + n - 1),
          ),
          e => e,
        });
        break;
      }
      docs += batch.len() as u64;
      progress(docs);
    }
    // Dropping the receiver (end of loop) stops the other stages.
    let join = |r: std::thread::Result<Result<()>>| {
      r.unwrap_or_else(|_| {
        Err(Error::Io(std::io::Error::other("import thread panicked")))
      })
    };
    let parse_r = join(parser.join());
    let read_r = join(reader.join());
    match write_err {
      Some(e) => Err(e),
      None => parse_r.and(read_r),
    }
  })
  .map_err(|error| ImportFailure {
    error,
    stored: docs,
  })?;
  Ok(ImportReport {
    docs,
    elapsed: start.elapsed(),
  })
}

fn read_json_file(path: &Path) -> std::result::Result<Value, String> {
  let text = std::fs::read(path)
    .map_err(|e| format!("reading {}: {e}", path.display()))?;
  serde_json::from_slice(&text)
    .map_err(|e| format!("{} is not valid JSON: {e}", path.display()))
}

/// `muninn import`.
pub fn import(a: ImportArgs) -> CliResult {
  let schema = match &a.create_schema {
    Some(p) => Some(model::schema_from_json(&read_json_file(p)?)?),
    None => None,
  };
  let db = a.data.open()?;
  let c = match (db.collection(&a.collection), schema) {
    (Ok(c), Some(s)) => {
      if *c.schema() != s {
        return Err(
          format!(
            "collection {:?} exists with a different schema: {}",
            a.collection,
            model::schema_to_json(c.schema())
          )
          .into(),
        );
      }
      c
    }
    (Ok(c), None) => c,
    (Err(Error::NotFound(_)), Some(s)) => {
      db.create_collection(&a.collection, s)?
    }
    (Err(Error::NotFound(_)), None) => {
      return Err(
        format!(
          "collection {:?} does not exist; pass --create-schema FILE to \
           create it",
          a.collection
        )
        .into(),
      );
    }
    (Err(e), _) => return Err(e.into()),
  };
  let input: Box<dyn BufRead + Send> = if a.file.as_os_str() == "-" {
    Box::new(BufReader::with_capacity(1 << 20, std::io::stdin()))
  } else {
    let f = std::fs::File::open(&a.file)
      .map_err(|e| format!("opening {}: {e}", a.file.display()))?;
    Box::new(BufReader::with_capacity(1 << 20, f))
  };
  let start = Instant::now();
  let mut last = Instant::now();
  let tty = std::io::stderr().is_terminal();
  let quiet = a.quiet;
  let report = import_jsonl(&c, input, a.batch as usize, |n| {
    if quiet || last.elapsed() < Duration::from_secs(1) {
      return;
    }
    last = Instant::now();
    let rate = n as f64 / start.elapsed().as_secs_f64();
    if tty {
      eprint!("\rimported {n} documents ({rate:.0} docs/s)   ");
    } else {
      eprintln!("imported {n} documents ({rate:.0} docs/s)");
    }
  })?;
  if tty && !quiet {
    eprintln!();
  }
  let secs = report.elapsed.as_secs_f64();
  let rate = if secs > 0.0 {
    report.docs as f64 / secs
  } else {
    0.0
  };
  let mut line = format!(
    "imported {} documents into {:?} in {secs:.2} s ({rate:.0} docs/s)",
    report.docs, a.collection
  );
  if !a.no_flush {
    let f = Instant::now();
    c.flush()?;
    line += &format!("; written to disk in {:.2} s", f.elapsed().as_secs_f64());
  }
  println!("{line}");
  Ok(())
}

/// `muninn search`.
pub fn search(a: SearchArgs) -> CliResult {
  let vector = match &a.vector_file {
    None => None,
    Some(p) => {
      let v = read_json_file(p)?;
      let v = match v {
        Value::Object(mut o) => o
          .remove("vector")
          .ok_or_else(|| format!("{} has no \"vector\" key", p.display()))?,
        v => v,
      };
      Some(serde_json::from_value::<Vec<f32>>(v).map_err(|e| {
        format!(
          "{}: the vector must be an array of numbers: {e}",
          p.display()
        )
      })?)
    }
  };
  let parse = |what: &str,
               s: &Option<String>|
   -> std::result::Result<Option<Value>, String> {
    s.as_deref()
      .map(|s| {
        serde_json::from_str(s)
          .map_err(|e| format!("--{what} is not valid JSON: {e}"))
      })
      .transpose()
  };
  let req = SearchRequest {
    vector,
    text: a.text.clone(),
    mode: a.mode.map(|m| {
      match m {
        SearchMode::Keyword => "keyword",
        SearchMode::Semantic => "semantic",
        SearchMode::Hybrid => "hybrid",
      }
      .to_string()
    }),
    k: Some(a.k),
    ef: a.ef,
    filter: parse("filter", &a.filter)?,
    fusion: parse("fusion", &a.fusion)?,
    with_payload: a.with_payload,
    fields: a.fields.clone(),
    ..SearchRequest::default()
  };
  let db = a.data.open()?;
  let c = db.collection(&a.collection)?;
  let start = Instant::now();
  let q = req.into_query()?;
  let hits = c.search(&q)?;
  let resp = SearchResponse {
    hits: &hits,
    took_us: crate::server::micros(start.elapsed()),
  };
  let mut out = std::io::stdout().lock();
  serde_json::to_writer_pretty(&mut out, &resp)?;
  writeln!(out)?;
  Ok(())
}

/// `muninn stats`.
pub fn stats(a: DataArgs) -> CliResult {
  let db = a.open()?;
  let mut out = serde_json::Map::new();
  let mut unavailable = match model::unavailable_json(&db) {
    Value::Object(m) => m,
    _ => serde_json::Map::new(),
  };
  // One failing collection is listed, not fatal.
  for name in db.list_collections()? {
    match db.collection(&name).and_then(|c| Ok((c.stats()?, c))) {
      Ok((s, c)) => {
        out.insert(
          name,
          json!({
            "schema": model::schema_to_json(c.schema()),
            "stats": model::stats_to_json(&s),
          }),
        );
      }
      Err(e) => {
        unavailable.insert(name, Value::String(e.to_string()));
      }
    }
  }
  let out = json!({ "collections": out, "unavailable": unavailable });
  let mut stdout = std::io::stdout().lock();
  serde_json::to_writer_pretty(&mut stdout, &out)?;
  writeln!(stdout)?;
  Ok(())
}

/// `muninn compact`.
pub fn compact(a: CompactArgs) -> CliResult {
  let db = a.data.open()?;
  let c = db.collection(&a.collection)?;
  let start = Instant::now();
  c.compact()?;
  let s = c.stats()?;
  println!(
    "compacted {:?} in {:.2} s: {} documents in {} segment(s)",
    a.collection,
    start.elapsed().as_secs_f64(),
    s.live_docs,
    s.segments.len()
  );
  Ok(())
}

/// Megabytes, for messages.
fn mib(bytes: u64) -> String {
  format!("{:.1} MiB", bytes as f64 / (1u64 << 20) as f64)
}

/// `muninn backup`: directly, or through the server running on --data.
pub fn backup(a: BackupArgs) -> CliResult {
  let opts = BackupOptions::default()
    .copy(a.copy)
    .collections((!a.collection.is_empty()).then(|| a.collection.clone()));
  if let Some(data) = &a.data {
    // Reads the directory only; see muninn::backup_offline.
    match muninn::backup_offline(data, &a.to, &opts) {
      Ok(r) => return print_backup(&crate::server::backup_json(&r)),
      Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => {
        eprintln!(
          "{} is in use by a running server; asking the server at {} to \
           make the backup",
          data.display(),
          a.server.as_deref().unwrap_or(DEFAULT_SERVER)
        );
      }
      Err(e) => return Err(e.into()),
    }
  }
  let server = a.server.as_deref().unwrap_or(DEFAULT_SERVER);
  // The server resolves the path on its own file system, which is this
  // machine's when the address is local.
  let to = std::path::absolute(&a.to)?;
  let mut body = json!({"path": to, "copy": a.copy});
  // The server refuses if it serves another directory than --data.
  if let Some(data) = &a.data {
    body["data_dir"] =
      json!(crate::paths::display(&std::fs::canonicalize(data)?));
  }
  if let Some(c) = &opts.collections {
    body["collections"] = json!(c);
  }
  let key = a.api_key.as_deref().filter(|k| !k.is_empty());
  let auth = key.map(|k| format!("Bearer {k}"));
  let headers: Vec<(&str, &str)> =
    auth.iter().map(|v| ("Authorization", v.as_str())).collect();
  let url = format!("{}/v1/backup", server.trim_end_matches('/'));
  // A large backup with --copy takes as long as copying the files.
  let client = HttpClient::new(a.tls.config()).timeout(None);
  let (status, v) =
    client
      .post_json(&url, &body, &headers)
      .map_err(|e| match e.kind {
        ClientErrorKind::Untrusted => format!(
          "{e}; pass the CA that signed it with --tls-ca (or MUNINN_TLS_CA)"
        ),
        ClientErrorKind::ClientCertRequired => format!(
          "{e}: pass one with --tls-client-cert and --tls-client-key (or \
           MUNINN_TLS_CLIENT_CERT and MUNINN_TLS_CLIENT_KEY)"
        ),
        _ => e.to_string(),
      })?;
  if status != 200 {
    let msg = v["error"]["message"].as_str().unwrap_or("no details");
    return Err(
      format!("the server refused the backup ({status}): {msg}").into(),
    );
  }
  print_backup(&v)
}

/// Prints a backup report (the JSON of `POST /v1/backup`); fails if some
/// collections were left out.
fn print_backup(v: &Value) -> CliResult {
  let empty = serde_json::Map::new();
  let cols = v["collections"].as_object().unwrap_or(&empty);
  let secs = v["took_us"].as_u64().unwrap_or(0) as f64 / 1e6;
  println!(
    "backed up {} collection(s) to {} in {secs:.2} s",
    cols.len(),
    v["path"].as_str().unwrap_or("?")
  );
  for (name, c) in cols {
    println!(
      "  {name}: up to write {}, {} segment(s), {} file(s) ({} linked), {}",
      c["last_lsn"],
      c["segments"],
      c["files"],
      c["linked"],
      mib(c["bytes"].as_u64().unwrap_or(0))
    );
  }
  let skipped = v["skipped"].as_object().unwrap_or(&empty);
  for (name, why) in skipped {
    eprintln!("  {name}: NOT backed up: {}", why.as_str().unwrap_or("?"));
  }
  if !skipped.is_empty() {
    return Err(
      format!(
        "{} collection(s) could not be backed up (listed above)",
        skipped.len()
      )
      .into(),
    );
  }
  Ok(())
}

/// `muninn restore`.
pub fn restore(a: RestoreArgs) -> CliResult {
  let r = muninn::restore(&a.from, &a.data)?;
  println!(
    "restored {} collection(s) from {} into {} in {:.2} s ({} file(s), {})",
    r.collections,
    a.from.display(),
    r.path.display(),
    r.elapsed.as_secs_f64(),
    r.files,
    mib(r.bytes)
  );
  Ok(())
}

/// The check report as JSON.
pub fn check_json(r: &CheckReport) -> Value {
  let cols: Vec<Value> = r
    .collections
    .iter()
    .map(|c| {
      json!({
        "name": c.name,
        "ok": c.problems.is_empty(),
        "problems": c.problems,
        "notes": c.notes,
        "segments": c.segments,
        "documents": c.documents,
        "files_verified": c.files_verified,
        "bytes_verified": c.bytes_verified,
        "checkpoint_lsn": c.checkpoint_lsn,
        "log_records": c.log_records,
        "last_lsn": c.last_lsn,
      })
    })
    .collect();
  json!({
    "path": r.path,
    "ok": r.is_ok(),
    "problems": r.problems,
    "notes": r.notes,
    "collections": cols,
  })
}

/// `muninn check`: exit code 0 without problems, 1 with, 2 on errors.
pub fn check(a: CheckArgs) -> ExitCode {
  let r = match muninn::check(&a.data) {
    Ok(r) => r,
    Err(e) => {
      eprintln!("error: {e}");
      return ExitCode::from(2);
    }
  };
  let mut out = std::io::stdout().lock();
  if a.json {
    let _ = serde_json::to_writer_pretty(&mut out, &check_json(&r));
    let _ = writeln!(out);
  } else {
    for p in &r.problems {
      let _ = writeln!(out, "PROBLEM: {p}");
    }
    for n in &r.notes {
      let _ = writeln!(out, "note: {n}");
    }
    for c in &r.collections {
      let state = if c.problems.is_empty() {
        "ok"
      } else {
        "DAMAGED"
      };
      let _ = writeln!(
        out,
        "{}: {state}: {} segment(s), {} document(s) in segments, {} \
         file(s) ({}) verified, {} log record(s) after write {}",
        c.name,
        c.segments,
        c.documents,
        c.files_verified,
        mib(c.bytes_verified),
        c.log_records,
        c.checkpoint_lsn
      );
      for p in &c.problems {
        let _ = writeln!(out, "  PROBLEM: {p}");
      }
      if a.verbose || !c.problems.is_empty() {
        for n in &c.notes {
          let _ = writeln!(out, "  note: {n}");
        }
      }
    }
    let n = r.problem_count();
    let _ = writeln!(
      out,
      "{}: {} collection(s), {}",
      r.path.display(),
      r.collections.len(),
      match n {
        0 => "no problems".to_string(),
        1 => "1 PROBLEM".to_string(),
        n => format!("{n} PROBLEMS"),
      }
    );
  }
  if r.is_ok() {
    ExitCode::SUCCESS
  } else {
    ExitCode::from(1)
  }
}

/// The `[[key]]` entry of a key with SHA-256 `digest`, validated by the
/// access-file parser.
fn key_entry(a: &KeyEntryArgs, digest: &[u8; 32]) -> Result<String, String> {
  let q = |s: &str| serde_json::to_string(s).unwrap_or_default();
  let role = match a.role {
    RoleArg::Read => "read",
    RoleArg::Write => "write",
    RoleArg::Admin => "admin",
  };
  let collections = if a.collections.is_empty() {
    "[\"*\"]".to_string()
  } else {
    let c: Vec<String> = a.collections.iter().map(|c| q(c)).collect();
    format!("[{}]", c.join(", "))
  };
  let entry = format!(
    "[[key]]\nname = {}\nrole = \"{role}\"\ncollections = {collections}\n\
     sha256 = \"{}\"\n",
    q(&a.name),
    crate::auth::hex(digest)
  );
  crate::auth::policy::parse(&entry)?;
  Ok(entry)
}

/// Refuses keys that could never be used: with spaces or control
/// characters (clients cannot send them in one header value as typed), or
/// in the form of a token (two dots), which the server checks as a token
/// when the access file has identity providers.
fn check_key_text(key: &str) -> std::result::Result<(), String> {
  if key.chars().any(|c| c.is_whitespace() || c.is_control()) {
    return Err(
      "the key contains spaces or control characters; such a key cannot \
       be sent as typed"
        .into(),
    );
  }
  if crate::auth::jwt::looks_like_jwt(key) {
    return Err(
      "the key has exactly two dots, the form of a token: the server would \
       check it as an identity-provider token; use a key without them"
        .into(),
    );
  }
  Ok(())
}

/// `muninn auth`.
pub fn auth(a: AuthArgs) -> CliResult {
  match a.command {
    AuthCommand::NewKey(k) => {
      let key = crate::auth::new_key()?;
      check_key_text(&key)?;
      let entry = key_entry(&k, &crate::auth::sha256(key.as_bytes()))?;
      eprintln!(
        "New API key {:?} (shown only now; the access file keeps only its \
         SHA-256):\n\n  {key}\n\nGive it to the client \
         (\"Authorization: Bearer <key>\") and add this entry to the access \
         file:\n",
        k.name
      );
      print!("{entry}");
      Ok(())
    }
    AuthCommand::HashKey(k) => {
      let mut key = String::new();
      std::io::stdin()
        .read_line(&mut key)
        .map_err(|e| format!("reading the key from standard input: {e}"))?;
      let key = key.trim_end_matches(['\r', '\n']);
      if key.is_empty() {
        return Err("no key on standard input".into());
      }
      check_key_text(key)?;
      if key.len() < 16 {
        eprintln!(
          "warning: a key of {} characters can be guessed; `muninn auth \
           new-key` makes one of 50",
          key.len()
        );
      }
      print!("{}", key_entry(&k, &crate::auth::sha256(key.as_bytes()))?);
      Ok(())
    }
    AuthCommand::Check(c) => {
      let access = Access::load(&c.file)?;
      println!("{}: {}", c.file.display(), access.summary());
      for w in access.warnings() {
        println!("warning: {w}");
      }
      Ok(())
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn sizes() {
    assert_eq!(parse_size("1048576"), Ok(1 << 20));
    assert_eq!(parse_size("64MiB"), Ok(64 << 20));
    assert_eq!(parse_size("512k"), Ok(512 << 10));
    assert_eq!(parse_size("1 GB"), Ok(1 << 30));
    assert!(parse_size("0").is_err());
    assert!(parse_size("12XB").is_err());
    assert!(parse_size("MiB").is_err());
  }

  #[test]
  fn cli_definition_is_consistent() {
    use clap::CommandFactory;
    Cli::command().debug_assert();
  }
}
