---
name: prose
description: Use when you write a comment, a document, or a commit message.
---

# Prose

Write for a reader who has only the current repository. Lead with the main point. Explain the reasoning readers would struggle to reconstruct. Cut familiar background first.

State the principle explicitly. Choose examples that make different boundaries of the principle obvious.

Use short, plain sentences with one idea each.

- Never join clauses with a semicolon. Write two sentences.
- Use `-` lists for parallel items and numbered lists for ordered steps.
- Only a commit message describes a change.
- Define new terms on first use. Give each concept one term, as [naming](../naming/SKILL.md) says.
- Say what you checked and what remains unchecked. Avoid hedging.
- Use the repository's language.

## Check

1. Remove the examples. If readers cannot apply the principle to a new case, rewrite it.
2. List each new term and its definition in your reasoning. Supply missing definitions.
3. Cut digressions and references to discussions the reader cannot see.

## Bad prose

- "Bound the value; warn." A semicolon.
- "As decided in D3, the cache never evicts." The reader has no D3.
- Three paragraphs explain caching. One word, "stale", explains the bug.
- "The parser no longer stores the path." A change, outside a commit message.
- "Supports no compressed file yet." A temporary state.
- "This should be fast enough for most inputs." A hedge.
- "Job", "task" and "request" for one concept. The reader looks for three.
- Results, errors and blocking packed into one paragraph. Use a list.
