//! Markdown chunking and directory collection.

use anyhow::{bail, Context, Result};
use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use regex::Regex;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use walkdir::WalkDir;

/// Soft cap on embedded text length. BGE-small truncates around ~512 tokens;
/// ~4 chars/token ⇒ keep chunks under this so the tail is not dropped.
pub const MAX_CHUNK_CHARS: usize = 1800;
pub const MAX_CHUNK_TOKENS: usize = 450;
/// Overlap between consecutive splits of an oversized section.
pub const CHUNK_OVERLAP_CHARS: usize = 200;
/// Stored in DB meta; bump when chunking rules change so incremental index
/// re-embeds even if file bytes look the same.
pub const CHUNKER_VERSION: &str = "4";
/// Largest non-Markdown file indexed. Such files are stored whole as a single
/// chunk, so this bounds both the database row and a `get_document` response.
pub const MAX_RAW_FILE_BYTES: usize = 256 * 1024;
/// Metadata key naming a raw chunk's format. Index-owned: it is stripped from
/// Markdown front matter so a document cannot pass itself off as a raw file.
pub const RAW_FORMAT_KEY: &str = "_format";
/// Metadata key holding the SHA-256 of a raw file's bytes. Also index-owned.
pub const RAW_SHA256_KEY: &str = "_sha256";

#[derive(Debug, Clone)]
pub struct Chunk {
    pub source_path: String,
    pub chunk_index: usize,
    pub text: String,
    pub headings: Vec<String>,
    pub metadata: serde_json::Map<String, serde_json::Value>,
}

/// SHA-256 of a file's chunks (index, text, headings, metadata). Used to skip
/// re-embedding unchanged files. Hash post-chunk text so a chunker change
/// invalidates without relying only on [`CHUNKER_VERSION`].
pub fn hash_chunks<'a, I>(chunks: I) -> String
where
    I: IntoIterator<Item = &'a Chunk>,
{
    let mut hasher = Sha256::new();
    hasher.update(b"context-server-file-v1\0");
    for c in chunks {
        hasher.update((c.chunk_index as u64).to_le_bytes());
        hasher.update((c.text.len() as u64).to_le_bytes());
        hasher.update(c.text.as_bytes());
        let headings = serde_json::to_string(&c.headings).unwrap_or_else(|_| "[]".into());
        hasher.update((headings.len() as u64).to_le_bytes());
        hasher.update(headings.as_bytes());
        let metadata = serde_json::to_string(&c.metadata).unwrap_or_else(|_| "{}".into());
        hasher.update((metadata.len() as u64).to_le_bytes());
        hasher.update(metadata.as_bytes());
    }
    hex::encode(hasher.finalize())
}

/// Group chunks by `source_path`, sorted by path then `chunk_index`.
pub fn group_chunks_by_path(mut chunks: Vec<Chunk>) -> Vec<(String, Vec<Chunk>)> {
    chunks.sort_by(|a, b| {
        a.source_path
            .cmp(&b.source_path)
            .then(a.chunk_index.cmp(&b.chunk_index))
    });
    let mut out: Vec<(String, Vec<Chunk>)> = Vec::new();
    for c in chunks {
        if let Some((path, group)) = out.last_mut() {
            if *path == c.source_path {
                group.push(c);
                continue;
            }
        }
        let path = c.source_path.clone();
        out.push((path, vec![c]));
    }
    out
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexPlan {
    /// Unchanged files; leave existing rows alone.
    pub skip: Vec<String>,
    /// New or changed files (or everything when `full`).
    pub embed: Vec<String>,
    /// Paths in the DB that are no longer in the input (only when pruning).
    pub prune: Vec<String>,
}

/// Decide which files to re-embed, skip, or delete.
///
/// `incoming` is `(source_path, content_hash)` for files in this index run.
/// `existing` is hashes currently stored (and any document paths with an empty
/// hash if the `files` table is missing a row).
///
/// When `prune` is true, paths in `existing` but not in `incoming` are removed.
/// When `full` is true, every incoming file is re-embedded even if the hash matches.
pub fn plan_index(
    incoming: &[(String, String)],
    existing: &HashMap<String, String>,
    prune: bool,
    full: bool,
) -> IndexPlan {
    let incoming_map: HashMap<&str, &str> = incoming
        .iter()
        .map(|(p, h)| (p.as_str(), h.as_str()))
        .collect();

    let mut plan = IndexPlan::default();
    for (path, hash) in incoming {
        if !full && existing.get(path).is_some_and(|old| old == hash) {
            plan.skip.push(path.clone());
        } else {
            plan.embed.push(path.clone());
        }
    }
    if prune {
        for path in existing.keys() {
            if !incoming_map.contains_key(path.as_str()) {
                plan.prune.push(path.clone());
            }
        }
    }
    plan.skip.sort();
    plan.embed.sort();
    plan.prune.sort();
    plan
}

/// Split Markdown at structural heading boundaries. The CommonMark event parser
/// ensures heading-looking lines inside fenced code blocks remain body content.
pub fn split_markdown(source_path: &str, content: &str) -> Vec<Chunk> {
    let (metadata, content, front_matter_lines) = parse_front_matter(content);
    let mut headings_found: Vec<(usize, usize, usize, String)> = Vec::new();
    let mut active: Option<(usize, usize, String)> = None;

    // Heading extraction parser: use explicit options that enable the structural
    // parsing features needed to find headings and their text while excluding
    // smart punctuation (which would rewrite heading text) and math (whose
    // InlineMath/DisplayMath events aren't heading text and would distort ranges).
    let heading_options =
        Options::all().difference(Options::ENABLE_SMART_PUNCTUATION | Options::ENABLE_MATH);
    for (event, range) in Parser::new_ext(&content, heading_options).into_offset_iter() {
        match event {
            Event::Start(Tag::Heading { level, .. }) => {
                active = Some((heading_level(level), range.start, String::new()));
            }
            Event::Text(text) | Event::Code(text) if active.is_some() => {
                if let Some((_, _, title)) = active.as_mut() {
                    title.push_str(&text);
                }
            }
            Event::End(TagEnd::Heading(_)) => {
                if let Some((level, start, title)) = active.take() {
                    headings_found.push((level, start, range.end, title.trim().to_string()));
                }
            }
            _ => {}
        }
    }

    let mut chunks = Vec::new();
    let mut hierarchy: Vec<String> = Vec::new();
    let mut body_start = 0usize;
    let mut section_start = 0usize;
    for (level, heading_start, heading_end, title) in headings_found {
        emit_section(
            &content,
            &content[body_start..heading_start],
            section_start,
            heading_start,
            &hierarchy,
            source_path,
            &metadata,
            front_matter_lines,
            &mut chunks,
        );
        hierarchy.truncate(level.saturating_sub(1));
        while hierarchy.len() < level.saturating_sub(1) {
            hierarchy.push(String::new());
        }
        hierarchy.push(title);
        body_start = heading_end;
        section_start = heading_start;
    }
    emit_section(
        &content,
        &content[body_start..],
        section_start,
        content.len(),
        &hierarchy,
        source_path,
        &metadata,
        front_matter_lines,
        &mut chunks,
    );
    let mut seen = std::collections::HashMap::<String, usize>::new();
    for chunk in &mut chunks {
        let base = chunk
            .metadata
            .get("_chunk_id")
            .and_then(|value| value.as_str())
            .unwrap_or("chunk")
            .to_string();
        let occurrence = seen.entry(base.clone()).or_default();
        if *occurrence > 0 {
            chunk.metadata.insert(
                "_chunk_id".into(),
                serde_json::Value::String(format!("{base}-occ{occurrence}")),
            );
        }
        *occurrence += 1;
    }
    split_oversized(chunks)
}

fn heading_level(level: HeadingLevel) -> usize {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_section(
    full_content: &str,
    body: &str,
    section_start: usize,
    section_end: usize,
    hierarchy: &[String],
    source_path: &str,
    metadata: &serde_json::Map<String, serde_json::Value>,
    front_matter_lines: usize,
    chunks: &mut Vec<Chunk>,
) {
    let body = body.trim();
    if body.is_empty() {
        return;
    }
    let headings: Vec<String> = hierarchy
        .iter()
        .filter(|h| !h.is_empty())
        .cloned()
        .collect();
    let text = if headings.is_empty() {
        body.to_string()
    } else {
        format!("{}\n\n{}", headings.join(" > "), body)
    };
    let mut metadata = metadata.clone();
    metadata.insert(
        "_chunk_id".into(),
        serde_json::Value::String(stable_chunk_id(source_path, &headings, body)),
    );
    // front matter is stripped before chunking, so offset the reported source
    // line numbers by the number of lines the front matter consumed.
    metadata.insert(
        "_start_line".into(),
        serde_json::json!(line_at(full_content, section_start) + front_matter_lines),
    );
    metadata.insert(
        "_end_line".into(),
        serde_json::json!(
            line_at(
                full_content,
                section_start + full_content[section_start..section_end].trim_end().len()
            ) + front_matter_lines
        ),
    );
    chunks.push(Chunk {
        source_path: source_path.to_string(),
        chunk_index: chunks.len(),
        text,
        headings,
        metadata,
    });
}

fn stable_chunk_id(source_path: &str, headings: &[String], body: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"context-server-chunk-v1\0");
    hasher.update(source_path.as_bytes());
    hasher.update(b"\0");
    hasher.update(headings.join("\0").as_bytes());
    hasher.update(b"\0");
    hasher.update(body.trim().as_bytes());
    hex::encode(hasher.finalize())[..16].to_string()
}

fn line_at(content: &str, byte_offset: usize) -> usize {
    content.as_bytes()[..byte_offset.min(content.len())]
        .iter()
        .filter(|&&byte| byte == b'\n')
        .count()
        + 1
}

/// Split any chunk whose embedded text exceeds [`MAX_CHUNK_CHARS`], keeping the
/// heading prefix on each piece and overlapping body windows.
fn split_oversized(chunks: Vec<Chunk>) -> Vec<Chunk> {
    let mut out = Vec::new();
    for chunk in chunks {
        let over_chars = chunk.text.chars().count() > MAX_CHUNK_CHARS;
        let over_tokens = crate::embed::estimated_tokens(&chunk.text) > MAX_CHUNK_TOKENS;
        if !over_chars && !over_tokens {
            out.push(chunk);
            continue;
        }
        let prefix = if chunk.headings.is_empty() {
            String::new()
        } else {
            format!("{}\n\n", chunk.headings.join(" > "))
        };
        let body = chunk
            .text
            .strip_prefix(&prefix)
            .unwrap_or(chunk.text.as_str());
        let prefix_len = prefix.chars().count();
        // The emitted piece is `prefix + body_piece`, so both the character
        // budget and the token budget must fit the heading prefix too.
        let prefix_tokens = crate::embed::estimated_tokens(&prefix);
        let body_budget = MAX_CHUNK_CHARS.saturating_sub(prefix_len).max(200);
        let overlap = CHUNK_OVERLAP_CHARS.min(body_budget / 3);

        let body_chars: Vec<char> = body.chars().collect();
        if body_chars.is_empty() {
            out.push(chunk);
            continue;
        }

        let mut start = 0usize;
        let mut split_index = 0usize;
        while start < body_chars.len() {
            let mut end = (start + body_budget).min(body_chars.len());
            while end > start + 1 {
                let candidate: String = body_chars[start..end].iter().collect();
                if crate::embed::estimated_tokens(&candidate) + prefix_tokens <= MAX_CHUNK_TOKENS {
                    break;
                }
                end = start + ((end - start) * 9 / 10).max(1);
            }
            // Prefer breaking on whitespace when not at the end.
            if end < body_chars.len() {
                if let Some(rel) = body_chars[start..end]
                    .iter()
                    .rposition(|c| c.is_whitespace())
                {
                    if rel > body_budget / 4 {
                        end = start + rel;
                    }
                }
            }
            let piece: String = body_chars[start..end].iter().collect();
            let piece = piece.trim();
            if !piece.is_empty() {
                let mut metadata = chunk.metadata.clone();
                let parent_id = metadata
                    .get("_chunk_id")
                    .and_then(|value| value.as_str())
                    .unwrap_or("chunk")
                    .to_string();
                metadata.insert(
                    "_chunk_id".into(),
                    serde_json::Value::String(format!("{parent_id}-{split_index}")),
                );
                let text = if prefix.is_empty() {
                    piece.to_string()
                } else {
                    format!("{prefix}{piece}")
                };
                out.push(Chunk {
                    source_path: chunk.source_path.clone(),
                    chunk_index: 0, // renumbered below
                    text,
                    headings: chunk.headings.clone(),
                    metadata,
                });
                split_index += 1;
            }
            if end >= body_chars.len() {
                break;
            }
            let next = end.saturating_sub(overlap);
            start = if next <= start { end } else { next };
        }
    }
    for (i, c) in out.iter_mut().enumerate() {
        c.chunk_index = i;
    }
    out
}
const MAX_FRONT_MATTER_BYTES: usize = 64 * 1024;

fn parse_front_matter(
    content: &str,
) -> (serde_json::Map<String, serde_json::Value>, String, usize) {
    let no_meta = (serde_json::Map::new(), content.to_string(), 0);
    if !content.starts_with("---\n") && !content.starts_with("---\r\n") {
        return no_meta;
    }
    let re = Regex::new(r"(?s)^---\r?\n(.*?)\r?\n---\r?\n?").unwrap();
    let Some(caps) = re.captures(content) else {
        return no_meta;
    };
    let raw_yaml = &caps[1];
    if raw_yaml.len() > MAX_FRONT_MATTER_BYTES {
        return no_meta;
    }
    let Ok(value) = serde_yaml_ng::from_str::<serde_json::Value>(raw_yaml) else {
        return no_meta;
    };
    let Some(mut metadata) = value.as_object().cloned() else {
        return no_meta;
    };
    for key in [RAW_FORMAT_KEY, RAW_SHA256_KEY] {
        metadata.remove(key);
    }
    // Number of newlines consumed by the front matter block (the `---` fences
    // plus the YAML body). Source line metadata must be offset by this amount.
    let lines = caps[0].matches('\n').count();
    let remaining = &content[caps[0].len()..];
    (metadata, remaining.to_string(), lines)
}

pub fn heading_path(c: &Chunk) -> String {
    if c.headings.is_empty() {
        "(root)".into()
    } else {
        c.headings.join(" > ")
    }
}

/// Truncate for display without panicking on multi-byte UTF-8 (emoji, etc.).
pub fn truncate_preview(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let mut out: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        out.push_str("...");
    }
    out.replace('\n', " ")
}

pub fn format_chunk_debug(c: &Chunk) -> String {
    let preview = truncate_preview(&c.text, 117);
    format!("[{}] {} | {}", c.chunk_index, heading_path(c), preview)
}

/// How a source file is turned into chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceFormat {
    /// Split by heading into embedded, searchable chunks.
    Markdown,
    /// Plain text, stored whole as one chunk.
    Text,
    /// YAML, validated and stored whole as one chunk.
    Yaml,
}

impl SourceFormat {
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "md" | "markdown" => Some(Self::Markdown),
            "txt" => Some(Self::Text),
            "yaml" | "yml" => Some(Self::Yaml),
            _ => None,
        }
    }

    /// Value of the [`RAW_FORMAT_KEY`] metadata key on raw (non-Markdown) chunks.
    pub fn name(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Text => "text",
            Self::Yaml => "yaml",
        }
    }
}

/// Chunks for one source file, according to its format.
pub fn split_source(source_path: &str, content: &str, format: SourceFormat) -> Result<Vec<Chunk>> {
    match format {
        SourceFormat::Markdown => Ok(split_markdown(source_path, content)),
        SourceFormat::Text | SourceFormat::Yaml => {
            Ok(vec![raw_document(source_path, content, format)?])
        }
    }
}

/// A non-Markdown file as a single verbatim chunk. The text is never altered,
/// so a caller can parse it and verify it against the [`RAW_SHA256_KEY`] metadata.
/// YAML is parsed here so a broken file fails the index, not its consumer.
pub fn raw_document(source_path: &str, content: &str, format: SourceFormat) -> Result<Chunk> {
    if content.len() > MAX_RAW_FILE_BYTES {
        bail!(
            "{source_path}: {} bytes exceeds the {} byte limit for {} files",
            content.len(),
            MAX_RAW_FILE_BYTES,
            format.name()
        );
    }
    if format == SourceFormat::Yaml {
        // A file may hold several `---`-separated documents; check each one.
        use serde::Deserialize;
        for document in serde_yaml_ng::Deserializer::from_str(content) {
            serde_yaml_ng::Value::deserialize(document)
                .with_context(|| format!("{source_path}: invalid YAML"))?;
        }
    }
    let mut metadata = serde_json::Map::new();
    metadata.insert(RAW_FORMAT_KEY.into(), format.name().into());
    metadata.insert(
        RAW_SHA256_KEY.into(),
        format!("sha256:{}", hex::encode(Sha256::digest(content.as_bytes()))).into(),
    );
    metadata.insert(
        "_chunk_id".into(),
        stable_chunk_id(source_path, &[], content).into(),
    );
    Ok(Chunk {
        source_path: source_path.to_string(),
        chunk_index: 0,
        text: content.to_string(),
        headings: vec![],
        metadata,
    })
}

/// Whether a chunk holds a whole non-Markdown file verbatim.
pub fn is_raw(metadata: &serde_json::Map<String, serde_json::Value>) -> bool {
    matches!(
        metadata.get(RAW_FORMAT_KEY).and_then(|v| v.as_str()),
        Some(f) if f != SourceFormat::Markdown.name()
    )
}

/// Walk root and return chunks for every supported file (.md, .markdown,
/// .txt, .yaml, .yml).
pub fn collect(root: &Path) -> Result<Vec<Chunk>> {
    let meta = fs::metadata(root).with_context(|| format!("stat {}", root.display()))?;
    let mut chunks = Vec::new();

    let mut add_file = |path: &Path, rel: &str, format: SourceFormat| -> Result<()> {
        let data = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        chunks.extend(split_source(rel, &data, format)?);
        Ok(())
    };

    if meta.is_file() {
        let Some(format) = SourceFormat::from_path(root) else {
            bail!(
                "{}: only .md, .markdown, .txt, .yaml and .yml files are supported",
                root.display()
            );
        };
        let name = root
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| root.display().to_string());
        add_file(root, &name, format)?;
        return Ok(chunks);
    }

    let walker = WalkDir::new(root).into_iter().filter_entry(|entry| {
        if entry.file_type().is_dir() {
            let name = entry.file_name().to_string_lossy();
            !matches!(
                name.as_ref(),
                ".git" | "node_modules" | "vendor" | "target" | ".target" | ".venv"
            )
        } else {
            true
        }
    });

    for entry in walker {
        let entry = entry.with_context(|| format!("walk directory {}", root.display()))?;
        if entry.file_type().is_dir() {
            continue;
        }
        let path = entry.path();
        let Some(format) = SourceFormat::from_path(path) else {
            continue;
        };
        let rel = path
            .strip_prefix(root)
            .unwrap_or(path)
            .to_string_lossy()
            .into_owned();
        add_file(path, &rel, format)?;
    }
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headings_and_hierarchy() {
        let md = r#"---
name: example
---

# Backport Process

Intro paragraph about backports.

## Overview

When a bug fix targets the current release.

## Requirements by Bug Status

### NEW

No PR requirements.

### ASSIGNED

Required:
- Fix version set

## Branch Naming

Upstream repos use stable branches.
"#;
        let chunks = split_markdown("backport-process.md", md);
        assert_eq!(
            chunks.len(),
            5,
            "{:?}",
            chunks.iter().map(format_chunk_debug).collect::<Vec<_>>()
        );
        assert_eq!(chunks[0].headings, ["Backport Process"]);
        assert!(chunks[0].text.contains("Intro paragraph"));
        assert_eq!(
            chunks[2].headings,
            ["Backport Process", "Requirements by Bug Status", "NEW"]
        );
    }

    #[test]
    fn front_matter_tags_extracted_to_metadata() {
        let md = r#"---
title: Test Document
tags:
  - backend
  - "storage"
category: guides
---

# Guide

Body content here.
"#;
        let chunks = split_markdown("test.md", md);
        assert_eq!(chunks.len(), 1);
        let tags = chunks[0].metadata.get("tags").expect("tags present");
        assert_eq!(tags, &serde_json::json!(["backend", "storage"]));
        assert_eq!(
            chunks[0].metadata.get("category"),
            Some(&serde_json::json!("guides"))
        );
    }

    #[test]
    fn front_matter_inline_array_tags() {
        let md = r#"---
tags: [devops, infra, kubevirt]
---

# Title
Text.
"#;
        let chunks = split_markdown("x.md", md);
        assert_eq!(chunks.len(), 1);
        let tags = chunks[0].metadata.get("tags").unwrap();
        assert_eq!(tags, &serde_json::json!(["devops", "infra", "kubevirt"]));
    }

    #[test]
    fn headings_inside_fenced_code_are_not_structural() {
        let md = "# Real Title\n\nBefore.\n\n```bash\n# shell comment\necho hi\n## another comment\n```\n\nAfter.\n";
        let chunks = split_markdown("fenced.md", md);
        assert_eq!(chunks.len(), 1, "{chunks:#?}");
        assert_eq!(chunks[0].headings, ["Real Title"]);
        assert!(chunks[0].text.contains("# shell comment"));
        assert!(chunks[0].text.contains("After."));
    }

    #[test]
    fn front_matter_preserves_comma_scalars() {
        let md = "---\ntitle: \"Hello, world\"\ndescription: A doc about a, b, and c\ntags: [one, two]\n---\n# Doc\nBody.\n";
        let chunks = split_markdown("meta.md", md);
        assert_eq!(
            chunks[0].metadata["title"],
            serde_json::json!("Hello, world")
        );
        assert_eq!(
            chunks[0].metadata["description"],
            serde_json::json!("A doc about a, b, and c")
        );
        assert_eq!(
            chunks[0].metadata["tags"],
            serde_json::json!(["one", "two"])
        );
    }

    #[test]
    fn malformed_front_matter_is_preserved_as_body() {
        let md = "---\ntags: [unterminated\n---\n# Doc\nBody.\n";
        let chunks = split_markdown("bad.md", md);
        assert!(!chunks[0].metadata.contains_key("tags"));
        assert!(chunks[0].text.contains("tags: [unterminated"));
    }

    #[test]
    fn oversized_front_matter_is_preserved_as_body() {
        let raw = "x".repeat(MAX_FRONT_MATTER_BYTES + 1);
        let md = format!("---\ndescription: {raw}\n---\n# Doc\nBody.\n");
        let chunks = split_markdown("large.md", &md);
        assert!(!chunks[0].metadata.contains_key("description"));
        assert!(chunks
            .iter()
            .any(|chunk| chunk.text.contains("description:")));
    }

    #[test]
    fn chunk_identity_and_line_ranges_are_stable_when_earlier_sections_change() {
        let original = "# Doc\n\n## First\n\nAlpha.\n\n## Target\n\nStable body.\n";
        let edited =
            "# Doc\n\nIntro added.\n\n## First\n\nAlpha changed.\n\n## Target\n\nStable body.\n";
        let before = split_markdown("doc.md", original);
        let after = split_markdown("doc.md", edited);
        let target_before = before
            .iter()
            .find(|c| c.headings.last().is_some_and(|h| h == "Target"))
            .unwrap();
        let target_after = after
            .iter()
            .find(|c| c.headings.last().is_some_and(|h| h == "Target"))
            .unwrap();
        assert_eq!(
            target_before.metadata["_chunk_id"],
            target_after.metadata["_chunk_id"]
        );
        assert_eq!(
            (
                target_before.metadata["_start_line"].as_u64(),
                target_before.metadata["_end_line"].as_u64()
            ),
            (Some(7), Some(9))
        );
        assert_eq!(
            (
                target_after.metadata["_start_line"].as_u64(),
                target_after.metadata["_end_line"].as_u64()
            ),
            (Some(9), Some(11))
        );
    }

    #[test]
    fn identical_sections_receive_unique_stable_ids() {
        let md = "# Doc\n\n## Same\n\nBody.\n\n## Same\n\nBody.\n";
        let chunks = split_markdown("duplicates.md", md);
        assert_eq!(chunks.len(), 2);
        assert_ne!(
            chunks[0].metadata["_chunk_id"],
            chunks[1].metadata["_chunk_id"]
        );
        assert_eq!(
            chunks[0].metadata["_chunk_id"],
            split_markdown("duplicates.md", md)[0].metadata["_chunk_id"]
        );
    }

    #[test]
    fn multibyte_heading_offsets_produce_valid_ranges() {
        let chunks = split_markdown("unicode.md", "# Café ✅\n\nBody.\n\n###### 深い\n\nText.\n");
        assert_eq!(chunks[0].headings, ["Café ✅"]);
        assert_eq!(chunks[1].headings, ["Café ✅", "深い"]);
        assert_eq!(chunks[0].metadata["_start_line"].as_u64(), Some(1));
        assert_eq!(chunks[0].metadata["_end_line"].as_u64(), Some(3));
    }

    #[test]
    fn source_line_ranges_account_for_stripped_front_matter() {
        // 3 front-matter lines (two fences + the title) are stripped before
        // chunking, so the reported source line numbers must be offset by 3.
        let md = "---\ntitle: Doc\n---\n# Doc\n\nBody.\n";
        let chunks = split_markdown("fm.md", md);
        assert_eq!(chunks[0].metadata["_start_line"].as_u64(), Some(4));
        assert_eq!(chunks[0].metadata["_end_line"].as_u64(), Some(6));
    }

    #[test]
    fn empty_sections_skipped() {
        let md = "# Title\n\n## Empty\n\n## Has Content\n\nHello.\n";
        let chunks = split_markdown("x.md", md);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].headings, ["Title", "Has Content"]);
    }

    #[test]
    fn truncate_preview_handles_multibyte_at_cut() {
        // ✅ is 3 bytes; cutting at a byte index inside it used to panic.
        let s = format!("{}{}", "a".repeat(155), "✅ more text after emoji");
        let preview = truncate_preview(&s, 157);
        assert!(preview.ends_with("..."));
        assert!(!preview.contains('\u{FFFD}'));
        assert!(preview.chars().count() <= 160);
    }

    #[test]
    fn oversized_section_is_split() {
        let long = "word ".repeat(400); // well over MAX_CHUNK_CHARS
        let md = format!("# Doc\n\n## Big\n\n{long}");
        let chunks = split_markdown("big.md", &md);
        assert!(chunks.len() > 1, "expected split, got {}", chunks.len());
        for c in &chunks {
            assert!(
                c.text.chars().count() <= MAX_CHUNK_CHARS + 50,
                "chunk too long: {}",
                c.text.chars().count()
            );
            assert!(c.text.contains("Doc > Big") || c.headings.contains(&"Big".into()));
        }
    }

    #[test]
    fn short_tokens_over_token_cap_are_split_even_below_char_cap() {
        // Many one-character tokens: well under MAX_CHUNK_CHARS but over
        // MAX_CHUNK_TOKENS, which previously slipped through unsplit.
        let long = "a ".repeat(900); // 1800 chars, 900 tokens
        let md = format!("# Doc\n\n{long}");
        let chunks = split_markdown("tokens.md", &md);
        assert!(chunks.len() > 1, "expected split, got {}", chunks.len());
        for c in &chunks {
            assert!(
                crate::embed::estimated_tokens(&c.text) <= MAX_CHUNK_TOKENS + 20,
                "chunk too many tokens: {}",
                crate::embed::estimated_tokens(&c.text)
            );
        }
    }

    fn chunk(path: &str, index: usize, text: &str) -> Chunk {
        Chunk {
            source_path: path.into(),
            chunk_index: index,
            text: text.into(),
            headings: vec![],
            metadata: serde_json::Map::new(),
        }
    }

    #[test]
    fn content_hash_is_stable_and_changes_with_text() {
        let a = [chunk("a.md", 0, "hello")];
        let b = [chunk("a.md", 0, "hello")];
        let c = [chunk("a.md", 0, "hello!")];
        assert_eq!(hash_chunks(a.iter()), hash_chunks(b.iter()));
        assert_ne!(hash_chunks(a.iter()), hash_chunks(c.iter()));
    }

    #[test]
    fn group_chunks_by_path_sorts() {
        let grouped = group_chunks_by_path(vec![
            chunk("b.md", 0, "b"),
            chunk("a.md", 1, "a1"),
            chunk("a.md", 0, "a0"),
        ]);
        assert_eq!(grouped.len(), 2);
        assert_eq!(grouped[0].0, "a.md");
        assert_eq!(grouped[0].1[0].chunk_index, 0);
        assert_eq!(grouped[0].1[1].chunk_index, 1);
        assert_eq!(grouped[1].0, "b.md");
    }

    #[test]
    fn plan_skips_unchanged_embeds_changed_prunes_missing() {
        let incoming = vec![
            ("keep.md".into(), "hash-keep".into()),
            ("edit.md".into(), "hash-new".into()),
            ("new.md".into(), "hash-new-file".into()),
        ];
        let existing = HashMap::from([
            ("keep.md".into(), "hash-keep".into()),
            ("edit.md".into(), "hash-old".into()),
            ("gone.md".into(), "hash-gone".into()),
        ]);
        let plan = plan_index(&incoming, &existing, true, false);
        assert_eq!(plan.skip, ["keep.md"]);
        assert_eq!(plan.embed, ["edit.md", "new.md"]);
        assert_eq!(plan.prune, ["gone.md"]);
    }

    #[test]
    fn plan_update_does_not_prune() {
        let incoming = vec![("a.md".into(), "h".into())];
        let existing = HashMap::from([("a.md".into(), "h".into()), ("b.md".into(), "x".into())]);
        let plan = plan_index(&incoming, &existing, false, false);
        assert_eq!(plan.skip, ["a.md"]);
        assert!(plan.embed.is_empty());
        assert!(plan.prune.is_empty());
    }

    #[test]
    fn plan_full_reembeds_even_when_hash_matches() {
        let incoming = vec![("a.md".into(), "h".into())];
        let existing = HashMap::from([("a.md".into(), "h".into())]);
        let plan = plan_index(&incoming, &existing, true, true);
        assert!(plan.skip.is_empty());
        assert_eq!(plan.embed, ["a.md"]);
    }

    #[test]
    fn collect_stores_txt_and_yaml_whole_and_skips_other_files() {
        let dir = tempfile::tempdir().unwrap();
        let yaml = "---\n# rotation\nteams:\n  - name: storage\n    lead: \"Alice\"\n";
        std::fs::create_dir(dir.path().join("teams")).unwrap();
        std::fs::write(dir.path().join("teams/oncall.yaml"), yaml).unwrap();
        std::fs::write(dir.path().join("notes.txt"), "# not a heading\n\nplain").unwrap();
        std::fs::write(dir.path().join("guide.md"), "# Guide\n\nBody").unwrap();
        std::fs::write(dir.path().join("data.json"), "{}").unwrap();

        let mut chunks = collect(dir.path()).unwrap();
        chunks.sort_by(|a, b| a.source_path.cmp(&b.source_path));
        let paths: Vec<&str> = chunks.iter().map(|c| c.source_path.as_str()).collect();
        assert_eq!(paths, ["guide.md", "notes.txt", "teams/oncall.yaml"]);

        let oncall = &chunks[2];
        assert_eq!(oncall.text, yaml, "raw files must be stored byte-for-byte");
        assert_eq!(oncall.chunk_index, 0);
        assert!(oncall.headings.is_empty());
        assert_eq!(oncall.metadata[RAW_FORMAT_KEY], "yaml");
        assert_eq!(
            oncall.metadata[RAW_SHA256_KEY],
            format!("sha256:{}", hex::encode(Sha256::digest(yaml.as_bytes())))
        );
        assert!(is_raw(&oncall.metadata));
        assert_eq!(chunks[1].metadata[RAW_FORMAT_KEY], "text");
        assert_eq!(chunks[1].headings, Vec::<String>::new());
        assert!(!is_raw(&chunks[0].metadata));
    }

    #[test]
    fn invalid_yaml_fails_the_index() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("bad.yml"), "rules: [unterminated").unwrap();
        let err = collect(dir.path()).unwrap_err();
        assert!(
            format!("{err:#}").contains("bad.yml: invalid YAML"),
            "{err:#}"
        );
    }

    #[test]
    fn oversized_raw_file_is_rejected() {
        let big = "a".repeat(MAX_RAW_FILE_BYTES + 1);
        assert!(raw_document("big.txt", &big, SourceFormat::Text).is_err());
        let fits = "a".repeat(MAX_RAW_FILE_BYTES);
        assert!(raw_document("fits.txt", &fits, SourceFormat::Text).is_ok());
    }

    #[test]
    fn single_file_input_accepts_supported_formats_only() {
        let dir = tempfile::tempdir().unwrap();
        let yaml = dir.path().join("one.yaml");
        std::fs::write(&yaml, "a: 1\n").unwrap();
        assert_eq!(collect(&yaml).unwrap()[0].source_path, "one.yaml");
        let json = dir.path().join("one.json");
        std::fs::write(&json, "{}").unwrap();
        assert!(collect(&json).is_err());
    }

    #[test]
    fn front_matter_cannot_mark_markdown_as_raw() {
        let md = "---\n_format: text\n_sha256: forged\nformat: text\n---\n# Title\n\nBody\n";
        let chunks = split_markdown("doc.md", md);
        assert!(!chunks.is_empty());
        for c in &chunks {
            assert!(!is_raw(&c.metadata));
            assert!(!c.metadata.contains_key(RAW_SHA256_KEY));
            assert_eq!(
                c.metadata["format"], "text",
                "ordinary front matter is kept"
            );
        }
    }

    #[test]
    fn multi_document_yaml_is_validated_per_document_and_kept_whole() {
        let stream = "a: 1\n---\nb: 2\n";
        let c = raw_document("multi.yaml", stream, SourceFormat::Yaml).unwrap();
        assert_eq!(c.text, stream);
        let broken = "a: 1\n---\nb: [unterminated\n";
        let err = raw_document("multi.yaml", broken, SourceFormat::Yaml).unwrap_err();
        assert!(
            format!("{err:#}").contains("multi.yaml: invalid YAML"),
            "{err:#}"
        );
    }
}
