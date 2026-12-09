//! MCP stdio server tools.

use crate::embed::Embedder;
use crate::search::{Index, SearchFilter, SearchMode};
use crate::store::Db;
use rmcp::{
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerConfig},
    schemars, tool, tool_handler, tool_router, ServerHandler,
};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const MAX_SEARCH_RESULTS: usize = 20;
const MAX_LIST_RESULTS: usize = 200;

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SearchRequest {
    #[schemars(
        description = "Natural-language search query. Include names, teams, acronyms, or topic keywords (e.g. 'who manages the storage team', 'backport process')."
    )]
    pub query: String,
    #[schemars(description = "Max passages to return (default 5, maximum 20)")]
    pub limit: Option<usize>,
    #[schemars(
        description = "Only search chunks whose source_path starts with this prefix (e.g. 'teams/' or 'guides/')."
    )]
    pub path_prefix: Option<String>,
    #[schemars(
        description = "Only search chunks where a heading contains this substring (case-insensitive)."
    )]
    pub heading: Option<String>,
    #[schemars(
        description = "Only search chunks tagged with this value in metadata.tags (case-insensitive)."
    )]
    pub tag: Option<String>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct ListRequest {
    #[schemars(description = "Max chunks to list (default 50, maximum 200)")]
    pub limit: Option<usize>,
    #[schemars(description = "Only list chunks whose source_path starts with this prefix.")]
    pub path_prefix: Option<String>,
    #[schemars(description = "Zero-based chunk offset for pagination")]
    pub offset: Option<usize>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct GetDocumentRequest {
    #[schemars(
        description = "Indexed source path as returned in search hits (e.g. 'teams/storage.md')."
    )]
    pub source_path: String,
    #[schemars(
        description = "Chunk index within that file (the number after '#' in citations like path#3). Omit to return all chunks for the file."
    )]
    pub chunk_index: Option<usize>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct GetChunkByIdRequest {
    #[schemars(description = "Stable chunk ID returned in chunk metadata")]
    pub chunk_id: String,
}

pub struct ContextService {
    db: Mutex<Db>,
    index: Mutex<Index>,
    db_path: PathBuf,
    db_stamp: Mutex<Option<DbStamp>>,
    embedder: Mutex<Embedder>,
    instructions: Mutex<String>,
    source_url: Option<String>,
    tool_router: ToolRouter<Self>,
}

/// Detects when the on-disk DB (and its WAL) has been rewritten by a separate
/// `index` process, so `serve` can hot-reload the search index in place instead
/// of requiring a restart.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DbStamp {
    mtime: std::time::SystemTime,
    size: u64,
    wal_mtime: Option<std::time::SystemTime>,
    wal_size: u64,
    generation: Option<String>,
    file_id: u64,
}

fn generation_for(path: &Path) -> Option<String> {
    let conn =
        rusqlite::Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .ok()?;
    conn.query_row(
        "SELECT value FROM meta WHERE key = 'generation'",
        [],
        |row| row.get(0),
    )
    .ok()
}

fn db_stamp_for(path: &Path) -> Option<DbStamp> {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path).ok()?;
    let wal = std::fs::metadata(format!("{}-wal", path.display())).ok();
    Some(DbStamp {
        mtime: meta.modified().ok()?,
        size: meta.len(),
        wal_mtime: wal.as_ref().and_then(|m| m.modified().ok()),
        wal_size: wal.as_ref().map(|m| m.len()).unwrap_or(0),
        generation: generation_for(path),
        #[cfg(unix)]
        file_id: meta.ino(),
        #[cfg(not(unix))]
        file_id: 0,
    })
}

/// Default MCP instructions shown to the agent when the corpus was indexed
/// without an explicit `--instructions`. Kept measured so the agent only
/// searches when the question plausibly touches the knowledge base, instead of
/// over-firing on unrelated questions. Users who want the strongly-worded
/// "always search, never guess" guidance can set it explicitly via
/// `index --instructions` (stored in DB meta).
const DEFAULT_INSTRUCTIONS: &str =
    "This server searches an indexed markdown knowledge base (teams, people, \
ownership, processes, guides). If a question may be answerable from this \
corpus, call semantic_search rather than relying only on general knowledge. \
Use list_documents to browse what is indexed, and cite passages as \
source_path#chunk_index (fetch full text via get_document). For unrelated \
general questions, answer normally without forcing a search.";

impl ContextService {
    pub fn new(db: Db, index: Index, embedder: Embedder, db_path: PathBuf) -> Self {
        let instructions = db
            .get_meta("instructions")
            .ok()
            .flatten()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_INSTRUCTIONS.to_string());
        let db_stamp = db_stamp_for(&db_path);
        Self {
            db: Mutex::new(db),
            index: Mutex::new(index),
            db_path,
            db_stamp: Mutex::new(db_stamp),
            embedder: Mutex::new(embedder),
            instructions: Mutex::new(instructions),
            source_url: None,
            tool_router: Self::tool_router(),
        }
    }

    /// Base web address of the sources; chunks then carry a `URL:` line.
    pub fn with_source_url(mut self, base: Option<String>) -> Self {
        self.source_url = base.filter(|b| !b.trim().is_empty());
        self
    }

    /// If a separate `index` process rewrote the on-disk DB since we last
    /// loaded, reload the search index (and any MCP `instructions` meta) in
    /// place. Called at the top of every read tool so long-lived MCP sessions
    /// stay fresh after a re-index. Errors reloading leave the previous state
    /// intact (e.g. the DB is mid-write) and are retried next call.
    fn refresh(&self) {
        let Some((new_db, new_index, instructions)) =
            try_reload(&self.db_path, &mut self.db_stamp.lock().unwrap())
        else {
            return;
        };
        *self.db.lock().unwrap() = new_db;
        *self.index.lock().unwrap() = new_index;
        *self.instructions.lock().unwrap() = instructions;
        eprintln!(
            "context-server: reloaded index from {}",
            self.db_path.display()
        );
    }
}

/// Re-open and reload the search index from `path`, but only if the on-disk DB
/// changed since `last` (which is updated on success). Returns `None` when the
/// DB is unchanged or cannot be safely read yet (mid-write).
fn try_reload(path: &Path, last: &mut Option<DbStamp>) -> Option<(Db, Index, String)> {
    let current = db_stamp_for(path)?;
    if last.as_ref().is_some_and(|previous| {
        previous == &current
            || previous.file_id == current.file_id
                && previous.generation.is_some()
                && previous.generation == current.generation
    }) {
        return None;
    }
    let new_db = Db::open_read_only(path).ok()?;
    let new_index = Index::load(&new_db).ok()?;
    let instructions = new_db
        .get_meta("instructions")
        .ok()
        .flatten()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_INSTRUCTIONS.to_string());
    let after = db_stamp_for(path)?;
    if after.file_id != current.file_id || after.generation != current.generation {
        // The committed database changed while the snapshot was loading. Keep
        // serving the prior snapshot and retry on the next tool call. WAL
        // timestamps may move during a read, so identity is inode+generation.
        return None;
    }
    *last = Some(after);
    Some((new_db, new_index, instructions))
}

fn filter_from(
    path_prefix: Option<String>,
    heading: Option<String>,
    tag: Option<String>,
) -> SearchFilter {
    SearchFilter {
        path_prefix,
        heading,
        tag,
    }
}

#[tool_router]
impl ContextService {
    #[tool(
        description = "REQUIRED for org/knowledge questions: search the indexed markdown knowledge base (people, teams, ownership, processes, guides). Call this instead of guessing whenever the user asks who owns something, how a process works, or anything that may be in team/org docs. Returns ranked passages with scores and citations (source_path#chunk_index). Optional path_prefix/heading/tag narrow the corpus."
    )]
    fn semantic_search(
        &self,
        Parameters(SearchRequest {
            query,
            limit,
            path_prefix,
            heading,
            tag,
        }): Parameters<SearchRequest>,
    ) -> String {
        let limit = limit.unwrap_or(5).clamp(1, MAX_SEARCH_RESULTS);
        if query.trim().is_empty() {
            return "error: query is required".into();
        }
        self.refresh();
        let filter = filter_from(path_prefix, heading, tag);
        let mut emb = match self.embedder.lock() {
            Ok(e) => e,
            Err(_) => return "error: embedder lock poisoned; restart the server".into(),
        };
        let index = match self.index.lock() {
            Ok(i) => i,
            Err(_) => return "error: index lock poisoned; restart the server".into(),
        };
        match index.query_filtered(&mut emb, &query, limit, SearchMode::Hybrid, &filter) {
            Ok(hits) => format_hits(&query, &hits, self.source_url.as_deref()),
            Err(e) => format!("error: {e:#}"),
        }
    }

    #[tool(
        description = "List what is indexed in the knowledge base (paths, headings, previews). Use when the user asks what docs are available or to browse the corpus. Optional path_prefix scopes the listing."
    )]
    fn list_documents(
        &self,
        Parameters(ListRequest {
            limit,
            path_prefix,
            offset,
        }): Parameters<ListRequest>,
    ) -> String {
        let limit = limit.unwrap_or(50).clamp(1, MAX_LIST_RESULTS);
        self.refresh();
        let db = match self.db.lock() {
            Ok(d) => d,
            Err(_) => return "error: database lock poisoned; restart the server".into(),
        };
        match db.list_page(limit, offset.unwrap_or(0), path_prefix.as_deref()) {
            Ok(filtered) => {
                let mut out = format!("Showing {} document chunks:\n", filtered.len());
                for d in filtered {
                    let preview = crate::index::truncate_preview(&d.text, 157);
                    let heading = if d.headings.is_empty() {
                        "(root)".into()
                    } else {
                        d.headings.join(" > ")
                    };
                    out.push_str(&format!(
                        "- {}#{} [{}] {}\n",
                        d.source_path, d.chunk_index, heading, preview
                    ));
                }
                out
            }
            Err(e) => format!("error: {e:#}"),
        }
    }

    #[tool(description = "Fetch a full chunk by stable chunk ID.")]
    fn get_chunk_by_id(
        &self,
        Parameters(GetChunkByIdRequest { chunk_id }): Parameters<GetChunkByIdRequest>,
    ) -> String {
        self.refresh();
        let index = match self.index.lock() {
            Ok(index) => index,
            Err(_) => return "error: index lock poisoned; restart the server".into(),
        };
        match index.get_by_chunk_id(chunk_id.trim()) {
            Some(document) => format_document(document, self.source_url.as_deref()),
            None => format!("error: no chunk with id {}", chunk_id.trim()),
        }
    }

    #[tool(
        description = "Fetch a full indexed chunk by citation for quoting. Pass source_path and chunk_index from a search hit (path#N). Omit chunk_index to return every chunk in that file. Indexed .txt and .yaml files are one chunk and are returned verbatim after a Citation/Format/SHA-256 header and a --- line."
    )]
    fn get_document(
        &self,
        Parameters(GetDocumentRequest {
            source_path,
            chunk_index,
        }): Parameters<GetDocumentRequest>,
    ) -> String {
        let path = source_path.trim();
        if path.is_empty() {
            return "error: source_path is required".into();
        }
        self.refresh();
        let index = self.index.lock().unwrap();
        match chunk_index {
            Some(idx) => match index.get(path, idx) {
                Some(d) => format_document(d, self.source_url.as_deref()),
                None => format!("error: no chunk {path}#{idx}"),
            },
            None => format_path(path, &index.get_by_path(path), self.source_url.as_deref()),
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for ContextService {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions(self.instructions.lock().unwrap().clone())
    }
}

/// Every chunk of one source path, as returned when chunk_index is omitted.
fn format_path(path: &str, docs: &[&crate::store::Document], base: Option<&str>) -> String {
    if docs.is_empty() {
        return format!("error: no chunks for {path}");
    }
    // A raw file is a single verbatim chunk; the listing wrapper
    // would add text after it and break byte-for-byte parsing.
    if let [doc] = docs {
        if crate::index::is_raw(&doc.metadata) {
            return format_document(doc, base);
        }
    }
    // Bound the returned source to keep MCP responses within a hard
    // limit even when chunk_index is omitted (a large file would
    // otherwise produce an unbounded response).
    const MAX_CHUNKS: usize = 50;
    let shown = docs.len().min(MAX_CHUNKS);
    let mut out = format!("{shown} of {} chunk(s) in {path}:\n", docs.len());
    for d in &docs[..shown] {
        out.push('\n');
        out.push_str(&format_document(d, base));
        out.push('\n');
    }
    if docs.len() > shown {
        out.push_str(&format!(
            "\n… {} more chunk(s). Use chunk_index or get_chunk_by_id to fetch a specific one.\n",
            docs.len() - shown
        ));
    }
    out
}

/// Characters of a raw (whole-file) chunk shown in a search hit. The full file
/// is available through get_document.
const RAW_HIT_PREVIEW_CHARS: usize = 1800;

/// Web address of a chunk: `base` + source path + `#anchor` of its deepest
/// heading, using GitLab's and GitHub's anchor rule. Repeated headings in one
/// file get no `-1` suffix here.
pub fn source_url(base: &str, path: &str, headings: &[String]) -> String {
    let mut url = String::from(base);
    if !url.ends_with('/') {
        url.push('/');
    }
    url.push_str(&encode_path(path.trim_start_matches('/')));
    if let Some(last) = headings.last() {
        let anchor = heading_anchor(last);
        if !anchor.is_empty() {
            url.push('#');
            url.push_str(&anchor);
        }
    }
    url
}

/// Percent-encode a source path for a URL, keeping `/` separators, so names
/// such as `a#b.md` or `my notes.md` still address the file.
fn encode_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for b in path.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub fn heading_anchor(heading: &str) -> String {
    // GitLab and GitHub: drop punctuation, then each space becomes a hyphen
    // (no collapsing: "A — B" is "a--b").
    heading
        .trim()
        .to_lowercase()
        .chars()
        .filter_map(|c| {
            if c.is_alphanumeric() || c == '_' || c == '-' {
                Some(c)
            } else if c == ' ' {
                Some('-')
            } else {
                None
            }
        })
        .collect()
}

fn url_line(base: Option<&str>, path: &str, headings: &[String]) -> String {
    base.map(|b| format!("URL: {}\n", source_url(b, path, headings)))
        .unwrap_or_default()
}

fn format_document(d: &crate::store::Document, base: Option<&str>) -> String {
    if crate::index::is_raw(&d.metadata) {
        return format_raw_document(d, base);
    }
    let heading = if d.headings.is_empty() {
        String::new()
    } else {
        format!("Headings: {}\n", d.headings.join(" > "))
    };
    let provenance = d
        .metadata
        .get("_chunk_id")
        .and_then(|value| value.as_str())
        .map(|id| format!("Chunk ID: {id}\n"))
        .unwrap_or_default();
    format!(
        "Citation: {}#{}\n{}{}{}---\n{}\n",
        d.source_path,
        d.chunk_index,
        url_line(base, &d.source_path, &d.headings),
        provenance,
        heading,
        d.text
    )
}

/// A whole non-Markdown file: a fixed header, a `---` line, then the file
/// text byte-for-byte, so callers can strip the header, parse the body and
/// check it against the SHA-256 line.
fn format_raw_document(d: &crate::store::Document, base: Option<&str>) -> String {
    let field = |key: &str| {
        d.metadata
            .get(key)
            .and_then(|value| value.as_str())
            .unwrap_or("")
            .to_string()
    };
    format!(
        "Citation: {}#{}\n{}Format: {}\nSHA-256: {}\n---\n{}",
        d.source_path,
        d.chunk_index,
        url_line(base, &d.source_path, &[]),
        field(crate::index::RAW_FORMAT_KEY),
        field(crate::index::RAW_SHA256_KEY),
        d.text
    )
}

fn format_hits(query: &str, hits: &[crate::search::ResultHit], base: Option<&str>) -> String {
    let mut out = format!("Results for {query:?} (hybrid):\n");
    if hits.is_empty() {
        out.push_str("(no hits)\n");
        return out;
    }
    for (i, h) in hits.iter().enumerate() {
        let chunk_id = h
            .metadata
            .get("_chunk_id")
            .and_then(|value| value.as_str())
            .unwrap_or("");
        let heading = if h.headings.is_empty() {
            String::new()
        } else {
            format!(" [{}]", h.headings.join(" > "))
        };
        out.push_str(&format!(
            "\n{}. score={:.4} (dense={:.4} lexical={:.4})  {}#{}{} id={}\n{}{}\n",
            i + 1,
            h.score,
            h.dense_score,
            h.lexical_score,
            h.source_path,
            h.chunk_index,
            heading,
            chunk_id,
            url_line(base, &h.source_path, &h.headings),
            hit_text(h)
        ));
    }
    out.push_str("\nUse get_document with source_path and chunk_index to fetch a full citation.\n");
    out
}

fn hit_text(h: &crate::search::ResultHit) -> String {
    if !crate::index::is_raw(&h.metadata) || h.text.chars().count() <= RAW_HIT_PREVIEW_CHARS {
        return h.text.clone();
    }
    let preview: String = h.text.chars().take(RAW_HIT_PREVIEW_CHARS).collect();
    format!(
        "{preview}\n… (truncated; get_document {} returns the whole file)",
        h.source_path
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn source_urls_point_at_the_deepest_heading() {
        let h = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(heading_anchor("Stage: design"), "stage-design");
        assert_eq!(
            heading_anchor("Requirements → AC trickle-down"),
            "requirements--ac-trickle-down"
        );
        assert_eq!(
            heading_anchor("PM — groom-feature (assessment can run at any status)"),
            "pm--groom-feature-assessment-can-run-at-any-status"
        );
        assert_eq!(
            heading_anchor("What it MUST cover (v2)"),
            "what-it-must-cover-v2"
        );
        assert_eq!(
            source_url(
                "https://x/blob/main/content",
                "org/a.md",
                &h(&["Feature Lifecycle", "Stage: design"])
            ),
            "https://x/blob/main/content/org/a.md#stage-design"
        );
        assert_eq!(
            source_url("https://x/c/", "rules/f.yaml", &[]),
            "https://x/c/rules/f.yaml"
        );
        assert_eq!(url_line(None, "a.md", &[]), "");
        assert_eq!(
            source_url("https://x/c", "guides/a#b c.md", &h(&["Policy"])),
            "https://x/c/guides/a%23b%20c.md#policy"
        );
    }

    use super::*;
    use crate::embed;
    use crate::index::Chunk;
    use tempfile::tempdir;

    fn chunk(path: &str, text: &str) -> Chunk {
        Chunk {
            source_path: path.into(),
            chunk_index: 0,
            text: text.into(),
            headings: vec![],
            metadata: serde_json::Map::new(),
        }
    }

    /// Write the given docs into `path` via a fresh connection (simulates a
    /// separate `context-server index` process rewriting the on-disk DB).
    fn rewrite_db(path: &std::path::Path, docs: &[(&str, &str)]) {
        let mut db = Db::open(path).unwrap();
        let chunks: Vec<Chunk> = docs.iter().map(|(p, t)| chunk(p, t)).collect();
        let vectors: Vec<Vec<f32>> = chunks.iter().map(|_| vec![1.0f32; embed::dim()]).collect();
        db.replace_all(&chunks, &vectors, None).unwrap();
    }

    #[test]
    fn db_stamp_changes_when_db_rewritten() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("t.db");
        rewrite_db(&path, &[("a.md", "hello")]);

        let before = db_stamp_for(&path).expect("stamp after first write");
        rewrite_db(&path, &[("a.md", "hello"), ("b.md", "world")]);
        let after = db_stamp_for(&path).expect("stamp after rewrite");

        assert!(
            before != after,
            "db stamp must change when the DB is rewritten"
        );
    }

    #[test]
    fn try_reload_returns_none_when_unchanged_and_some_after_reindex() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("t.db");

        rewrite_db(&path, &[("a.md", "hello world")]);
        let mut last = db_stamp_for(&path);

        // Unchanged -> no reload.
        assert!(
            try_reload(&path, &mut last).is_none(),
            "no reload when the DB is unchanged"
        );

        // Re-index: add a second doc; the stamp now differs -> reload.
        rewrite_db(&path, &[("a.md", "hello world"), ("b.md", "second doc")]);
        let (new_db, new_index, _instructions) =
            try_reload(&path, &mut last).expect("reload after re-index");
        assert_eq!(new_index.len(), 2, "reloaded index has both docs");
        assert_eq!(
            new_index.get_by_path("b.md").len(),
            1,
            "new doc present after reload"
        );
        drop(new_db);

        // After a successful reload the stamp is recorded -> next call is None.
        assert!(
            try_reload(&path, &mut last).is_none(),
            "subsequent reload skipped once stamp is recorded"
        );
    }

    #[test]
    fn raw_documents_are_returned_verbatim_after_a_header() {
        let yaml = "---\nrules:\n  - id: a\n";
        let c = crate::index::raw_document("teams/a.yaml", yaml, crate::index::SourceFormat::Yaml)
            .unwrap();
        let doc = crate::store::Document {
            id: 1,
            source_path: c.source_path.clone(),
            chunk_index: 0,
            text: c.text.clone(),
            headings: vec![],
            metadata: c.metadata.clone(),
            vector: vec![],
        };
        let out = format_document(&doc, None);
        assert_eq!(format_path("teams/a.yaml", &[&doc], None), out);
        let sha = c.metadata[crate::index::RAW_SHA256_KEY].as_str().unwrap();
        assert_eq!(
            out,
            format!("Citation: teams/a.yaml#0\nFormat: yaml\nSHA-256: {sha}\n---\n{yaml}")
        );
        let (_, body) = out.split_once("\n---\n").unwrap();
        assert_eq!(body, yaml);
    }

    #[test]
    fn search_hits_truncate_raw_files_only() {
        let long = "word ".repeat(RAW_HIT_PREVIEW_CHARS);
        let raw =
            crate::index::raw_document("big.txt", &long, crate::index::SourceFormat::Text).unwrap();
        let hit = |metadata| crate::search::ResultHit {
            score: 1.0,
            dense_score: 1.0,
            lexical_score: 1.0,
            source_path: "big.txt".into(),
            chunk_index: 0,
            headings: vec![],
            metadata,
            text: long.clone(),
        };
        let shown = hit_text(&hit(raw.metadata.clone()));
        assert!(shown.len() < long.len());
        assert!(shown.ends_with("get_document big.txt returns the whole file)"));
        assert_eq!(hit_text(&hit(serde_json::Map::new())), long);
    }
}
