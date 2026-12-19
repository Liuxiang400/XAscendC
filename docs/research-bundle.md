# Export selected experimental evidence for review

`scripts/export_research_bundle.py` builds a **local review copy** from a stopped run or a captured run snapshot. Use it when someone needs the exact candidate and score behind a table row, without sending your writable experiment workspace. It never starts a run or publishes a file. This is not a backup of a whole run; keep every generated source, original trace and their associations privately, including failed attempts. A shared selection is not evidence that unlisted runs or candidates succeeded.

1. From `sessions/candidate-*.json` identify the session, node, source digest and trace. Cross-check the node and digest against the checkpoint and the formal report. List all relevant attempts (including incomplete ones) when making a cohort claim. An omitted attempt must remain in the denominator. For each file to share, compute its SHA-256 **on the original bytes**. The exporter verifies copied bytes, not the scientific truth of manually supplied associations.
2. Prepare a selection file like the example below; replace each placeholder with a lowercase 64-character hex digest. Paths are relative to `--root`. A report must be a reviewed JSON result, not a config or full `run.json`. Source archives are plain controller tar files (`sources/<sha256>`); every source member is checked. Loose UTF-8 source files can be selected individually using `kind: "source"`. For a partial attempt with no formal report, do not invent one.

```json
{
  "schema_version": 1,
  "run_id": "example-run",
  "files": [
    {"kind":"source_archive","candidate_id":"node-000001","session_id":"candidate-0001","path":"sources/<archive-digest>","sha256":"<archive-digest>"},
    {"kind":"report","candidate_id":"node-000001","session_id":"candidate-0001","path":"evaluations/reports/<digest-prefix>/adapter_result.json","sha256":"<report-digest>"},
    {"kind":"trace","candidate_id":"node-000001","session_id":"candidate-0001","path":"workspaces/candidate-0001/traces/programmer.jsonl","sha256":"<trace-digest>"}
  ]
}
```

3. Validate the selection first. Use a new output directory **outside** the evidence root; the default command writes nothing. Add `--apply` only to create the local copy.

```sh
python3 scripts/export_research_bundle.py --root /path/to/stopped-run \
  --selection /path/to/selection.json --output /path/to/new-bundle
```

`manifest.json` lists source and exported hashes, relative paths, candidate/session IDs and archive members/tree hash. The archive hash is different from the source-tree hash. The `evidence/` files are copied byte for byte. Reports may contain absolute machine paths or narrative text: inspect before distribution.

Raw traces are **excluded by default** and recorded as omitted (expected hash from selection; no byte validation for excluded files). `--include-traces` opts in only to the explicitly listed JSONL streams. Source or report labels cannot select `.jsonl` files. Symlinks, session homes, credential paths and common credential patterns are refused, not automatically redacted. Generic pattern checks cannot detect all personal data, internal source, encoded credentials or provider-specific secrets. Inspect every proposed public copy; if redaction is needed, prepare a separate reviewed derivative, preserve the private original and its hash, and clearly label the transformation before sharing. Never list any `.codex`/`codex_home` subtree, environment, config, credential file or arbitrary data archive. Do not use a snapshot that is being modified concurrently. `--root`/output parent paths must have no symlink ancestors; use their physical paths.

Size limits: 32 MiB per loose file, 4 MiB per uncompressed source archive and 128 MiB per selection. A limit or identity mismatch rejects the export without a partial bundle. The tool cannot make a deterministic claim about undisclosed cloud usage or re-create a missing original trace. A historical hash with no retained payload is a pointer, not a copy.
