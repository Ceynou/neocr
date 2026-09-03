# Specification: Pipeline Management

Status: draft (v2.1 target)
Scope: definition, discovery, loading, switching and inspection of OCR
pipelines. Replaces the 2.0 engine-selection model (checkbox list of
unified engines + detector/recognizer dropdowns).

## 1. Concepts

- **Pipeline**: a runnable OCR configuration. Either a *pair* (line
  `detector` + `recognizer`, optionally preceded by a `region_detector`,
  see `detector-cascades.md`), a *unified engine* (single-pass), or a
  *recognizer-only* pipeline (whole image as one crop, no coordinates).
- **Known pipeline**: any pipeline that can be *described* from the
  registry without loading model weights: every unified engine, every
  detector×recognizer combination, every named `[pipeline.*]` section.
- **Loaded pipeline**: a pipeline whose engines (weights included) are
  resident in memory and ready to run.
- **Preloaded**: loaded at launch. **Lazy**: loaded on first use.

Named `[pipeline.<name>]` sections exist to (a) pin a specific
combination with per-pipeline settings and (b) make a combination
selectable by name. They are **not** required: any bare combination can
still be requested on demand by its auto-generated name
(`<detector>+<recognizer>`, `<unified>`, or `<recognizer>` alone).

## 2. Configuration schema

```ini
[general]
; preload list: named pipelines, bare unified names, or bare pairs
engines = manga, ndlocrlite, lordtrilink+hayai
; optional cap on lazily-loaded pipelines resident in memory.
; 0 (default) = keep everything loaded forever
pipeline_cache_max = 0

[pipeline.manga]
detector = ctd
recognizer = manga_ocr
language = ja            ; per-pipeline overrides (see settings-layering.md)
crop_padding_mode = contact
preload = true

[pipeline.fast_games]
region_detector = animetext   ; optional, see detector-cascades.md
detector = meiki
recognizer = meiki
[meiki_detect]                 ; per-MODEL settings live in engine sections
variant = 960x544

[pipeline.lens]
unified = glens
```

Rules:

1. `unified` is mutually exclusive with `detector`/`recognizer`/
   `region_detector` in the same section. If both are present, `unified`
   wins and a warning is logged (this replaces the old "dropdown lock":
   validation happens at parse time).
2. `preload` (bool, default `false`) marks a named pipeline for launch
   loading **when `engines` is absent or empty**. When `engines` is set,
   it is the authoritative preload list; entries not in it are never
   preloaded regardless of flags.
3. Empty `engines` + no `preload = true` sections → default set:
   `ctd+manga_ocr` + all unified engines whose dependencies are already
   importable (no network downloads triggered at launch; engines that
   would download report unavailable and are skipped).
4. Names referenced in `engines` resolve in order: `[pipeline.<name>]`
   section → unified registry name → `<det>+<rec>` pair split →
   recognizer registry name (recognizer-only). Unknown names log a
   warning and are dropped.
5. Section names must be unique; `pipeline.<name>` names are lowercased,
   match `[a-z0-9_]+`.

## 3. Loading paths

| Path | Trigger | Behavior |
|---|---|---|
| Preload | launch | build every entry of `engines` (or flagged sections / default set) sequentially; failures log and skip |
| WebSocket | JSON request `{"type":"ocr","pipeline":"manga"}` or raw `detector`/`recognizer`/`unified`/`region_detector` fields | resolve → reuse if loaded → else build → run request (see settings-layering.md for per-request settings precedence) |
| CLI | `neocr --pipeline manga` for one-shot runs; `--preload a,b,c` overrides the preload list | build at launch, implies preload |
| Tray | menu lists **all known** pipelines (submenu: Loaded / Not loaded) | selecting a not-loaded entry starts an async build; menu item shows a spinner/"loading" state and the activation happens on completion; failures raise a notification |
| Terminal | any keypress opens the interactive picker (below) | arrow keys + Enter; Enter on a not-loaded pipeline loads it (blocking, with progress log) then switches |

### 3.1 Terminal interactive picker

Replaces single-letter engine switching (letters no longer switch;
`p`/`t`/`q` remain pause/terminate shortcuts).

- Opened by pressing any key in the terminal while neocr is running.
- Full-screen list over **all known pipelines**: named sections first
  (marked `*`), then loaded (marked `●`), then remaining bare
  combinations (unified engines, then pairs sorted by name).
- Each row shows: display name, effective capabilities summary
  (`lines+boxes, paragraphs` …), languages, local/remote, resident state.
- Keys: `↑/↓` move, `Enter` load+switch, `Esc/q` cancel, typing filters
  by substring.
- While open, image processing continues (picker runs in the existing
  stdin thread; OCR calls block only during the actual build).

## 4. Memory policy

- Loaded pipelines stay resident (fast re-switching).
- If `pipeline_cache_max = N > 0`, a lazy load that would exceed `N`
  resident **lazy** pipelines evicts the least-recently-used lazy one
  (preload-list pipelines are never evicted). Eviction calls an optional
  engine `unload()` hook (default: drop references; ONNX/torch sessions
  are GC'd).
- Eviction is refused (with a warning) for a pipeline currently running.

## 5. Pipeline identity & capability computation

Each pipeline instance exposes:

- `name`: section name, `unified` name, `<det>+<rec>`, or recognizer name.
- `readable_name`: engine readable names joined, or the section name.
- `capabilities`: **effective** capabilities:
  - pair: per `OcrPipeline._merged_capabilities` (recognizer text-level
    caps ANDed with detector box availability; box-dependent caps are
    only reported when the detector supplies boxes);
  - cascade: region detector contributes `classes`/`masks`/region boxes;
    the line detector contributes line boxes; recognizer contributes
    text-level caps;
  - recognizer-only: recognizer caps, all box caps false, and
    `whole_image_texts` semantics.
- `languages`: intersection of member engine languages
  (`*` absorbs anything; empty result → `*`).
- `local`, `threading_support`: logical AND across members.

## 6. Capability display surfaces

1. **Load-time log** (exists): one INFO line per pipeline build:
   `Pipeline ready: <name> | <caps> | languages: <langs> | <local/remote>`.
2. **CLI** `neocr --list-engines` / `--list-pipelines`: extended with a
   "Pipelines" section listing every *known* pipeline (named sections,
   unified, pairs) and its computed capabilities — for pairs, the table
   shows the merged caps without loading weights.
3. **Config editor**: the Engines tab is replaced by a pipeline pane
   (see §7).
4. **WebSocket**: the `config` payload gains a `pipelines` object keyed
   by pipeline name with `{readable_name, capabilities, languages, local,
   resident, engines: {detector, recognizer, region_detector, unified},
   params: <per-engine param schema>, settings: <effective layered
   settings>}`. `active` names the currently selected pipeline.

## 7. Config editor changes

Remove: the `engines` multicheckbox and the `engine`/`detector`/
`recognizer`/`engine_secondary` dropdown row.

Add a **Pipelines pane**:

- List of configured named pipelines with columns: name, composition,
  capabilities summary, languages, preloaded (yes/no), resident (yes/no).
- Add/Edit dialog: `unified` dropdown **or** `region_detector` +
  `detector` + `recognizer` dropdowns (the unified choice disables and
  clears the other three, enforcing mutual exclusion in the UI);
  per-pipeline setting overrides (language, padding, normalization …);
  `preload` checkbox.
- A read-only **capabilities panel** for the currently selected row
  showing the full effective `EngineCapabilities` breakdown
  (symbols/words/lines/paragraphs × boxes, masks, classes, confidences)
  and per-engine parameter tables rendered from the engine `PARAMS`
  schema (`model-parameters.md`).
- `engines` (preload list) is edited as the ordering of the pipeline
  list (drag) plus the `preload` flags; the editor writes both keys.

## 8. Migration (2.0 → 2.1)

| 2.0 | 2.1 |
|---|---|
| `engines = glens,ctd+manga_ocr` | unchanged (same resolution rules) |
| `engine = glens` | `engines` first entry, or `[pipeline.default] unified = glens` + preload |
| `detector` + `recognizer` keys | `[pipeline.<name>]` section (editor migrates automatically) |
| `engine_secondary` | `[pipeline.secondary]` + `engine_secondary = secondary` (must reference a local pipeline with box support) |
| terminal key letters | interactive picker |
| tray engine submenu | full known-pipeline menu with lazy loading |

## 9. Acceptance criteria

- A named section with `preload = true` loads at launch without being
  listed in `engines`.
- Requesting an unknown-but-describable pair (e.g. `animetext+hayai`) via
  websocket, tray, or picker builds it on demand; a second request reuses
  the resident instance.
- `pipeline_cache_max = 2` evicts the LRU lazy pipeline on the third lazy
  load; preloaded pipelines survive.
- `--list-engines` lists all known pipelines with correct merged caps
  without network access and without loading weights.
- The config editor can create, edit, reorder and delete named
  pipelines, and displays capabilities for any known pipeline.
