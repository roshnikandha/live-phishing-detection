# Data Ingestion Module

> Technical documentation for the threat intelligence ingestion layer of the Live Phishing URL Detection System.

## 1. Introduction

The ingestion layer is the first major component of the Live Phishing URL Detection System.

Its responsibility is to collect threat intelligence from external sources, validate incoming data at a basic structural level, preserve original source records, and maintain information about ingestion activity.

The system is designed around independent source-specific modules coordinated by a central orchestrator.

The initial implementation focuses on PhishTank.

This document records the architecture, implementation details, design decisions, testing strategy, and limitations of the current ingestion workflow.

## 2. Objectives of the Ingestion Layer

The ingestion layer is designed to:

1. Retrieve data from external threat intelligence sources.
2. Check whether source feeds have changed.
3. Avoid unnecessary downloads when a feed is unchanged.
4. Perform basic structural validation.
5. Preserve original downloaded responses.
6. Save timestamped raw snapshots.
7. Maintain source-specific ingestion metadata.
8. Provide a consistent interface for the central orchestrator.

### Scope boundaries

The ingestion layer does not perform:

- URL normalization.
- URL-level cleaning.
- Duplicate removal.
- Feature extraction.
- Feature selection.
- Machine learning preprocessing.
- Model training.
- Model inference.

These operations are reserved for later stages.

**Core principle: Ingestion collects and preserves data. Processing interprets and transforms it.**

## 3. Intended Architecture

The intended ingestion architecture consists of independent source modules and shared metadata management.

<img src="../../images/ingestion_architecture.png" alt="Phishtank Ingestion Flow" width="600">


### Responsibilities

**Source-specific modules**

Each module handles its own source's:

- Feed URL or endpoint.
- HTTP communication.
- Update-checking mechanism.
- Data retrieval.
- Source-specific validation.
- Raw snapshot creation.
- Structured result generation.

**Central orchestrator**

The central orchestrator:

- Loads ingestion metadata.
- Supplies saved source state to the appropriate module.
- Invokes ingestion workflows.
- Interprets their results.
- Updates metadata.
- Saves the resulting state.

**Metadata manager**

The metadata manager provides a shared interface for storing and retrieving ingestion state.

### Current status

- PhishTank: Implemented.
- OpenPhish: Placeholder.
- Tranco: Placeholder.
- Central orchestration: Implemented for PhishTank only.
- Multi-source orchestration: Planned.

## 4. Directory Structure

```text
src/
│
├── config.py
│
└── ingestion/
    ├── __init__.py
    ├── main.py
    ├── metadata.py
    ├── phishtank.py
    ├── openphish.py
    ├── tranco.py
    ├── validate_snapshot.py
    └── README.md

data/
│
├── raw/
│   └── phishtank/
│       └── phishtank_<timestamp>.json
│
├── master/
│
└── metadata/
    └── ingestion_state.json
```

### File responsibilities

| File | Responsibility |
|---|---|
| `config.py` | Shared paths, URLs, request settings, and configuration |
| `main.py` | Central ingestion orchestration |
| `metadata.py` | Metadata loading, retrieval, updating, and persistence |
| `phishtank.py` | PhishTank-specific ingestion |
| `openphish.py` | Reserved for OpenPhish ingestion |
| `tranco.py` | Reserved for Tranco ingestion |
| `validate_snapshot.py` | Reserved for future snapshot validation utilities |

The last three source/utility files are currently placeholders and do not yet implement their intended workflows.

---

# 5. PhishTank Ingestion

## 5.1 Source Overview

PhishTank is a collaborative threat intelligence platform that collects and verifies reported phishing URLs.

The project uses PhishTank data as its first source for developing and testing the ingestion architecture.

### Current feed URL

```text
https://raw.githubusercontent.com/ProKn1fe/phishtank-database/master/online-valid.json
```

### Important source qualification

The URL currently used by the implementation is a **third-party GitHub mirror**, not the authenticated official PhishTank bulk-feed endpoint.

During development:

- Official PhishTank registration was temporarily unavailable.
- Access to the normal bulk-feed workflow required an application key.
- An unauthenticated public CSV request encountered HTTP 429 rate limiting.

A third-party mirror was therefore used temporarily to develop the ingestion pipeline.

### Limitations of the mirror

The following have not been independently established:

- Whether the mirror is updated at the same time as official PhishTank.
- Whether it contains every record from the official feed.
- Whether its update frequency is consistent.
- Whether its data is always current.

The mirror is suitable as a temporary development source, but its freshness and completeness should not be assumed.

The feed URL is centralized in `src/config.py` so that it can be changed without rewriting the source ingestion logic.

## 5.2 PhishTank Ingestion Workflow

<img src="../../images/phishtank_ingestion.png" alt="Phishtank Ingestion Flow" width="600">



## 5.3 Why use a HEAD request before downloading?

A HEAD request retrieves HTTP response headers without downloading the response body.

The PhishTank feed can be relatively large. Downloading it repeatedly when no changes have occurred would waste bandwidth and processing time.

The implementation therefore checks for updates before retrieving the complete feed.

### ETag-based conditional requests

An ETag is an HTTP entity tag used as a validator for a resource.

The application stores the ETag returned by the server and sends it in the next conditional request.

Example:

```http
If-None-Match: W/"previous-etag-value"
```

The server can respond with:

| Status | Meaning | Action |
|---|---|---|
| HTTP 304 | Resource has not changed according to the supplied validator | Skip downloading |
| HTTP 200 | Resource is available and not returned as unchanged | Download the feed |

An ETag is treated as an HTTP validator. It is not assumed to be a cryptographic checksum of the feed.

### Why not download and compare the complete feed every time?

That approach would require transferring the full response on every check.

Conditional requests allow the server to indicate that the resource is unchanged without sending the body.

## 5.4 Function: `check_phishtank_update(saved_etag=None)`

**Purpose:** Check whether the PhishTank feed has changed.

### Implementation steps

1. Create the request headers.
2. Include the configured User-Agent.
3. Add `If-None-Match` if a previously saved ETag exists.
4. Send an HTTP HEAD request.
5. Apply the configured request timeout.
6. Check for unsuccessful HTTP responses.
7. Return the response object.

### Why is the ETag optional?

During the first ingestion run, no previous ETag exists.

The application must still be able to check the feed and download its initial snapshot.

Therefore, the function supports both initial and subsequent ingestion runs.

### Why return the response object?

The caller needs access to:

- HTTP status code.
- Response headers.
- ETag information.

Returning the full response preserves this information for the orchestration function.

## 5.5 Function: `fetch_phishtank_feed()`

**Purpose:** Retrieve the full PhishTank feed.

### Implementation steps

1. Create the configured User-Agent header.
2. Send an HTTP GET request.
3. Apply the configured request timeout.
4. Raise an exception for unsuccessful HTTP responses.
5. Return the complete response.

The GET request is performed only after the preceding HEAD request indicates that the feed should be downloaded.

The current implementation uses an unconditional GET after the HEAD check.

The ETag from the GET response is used as the latest stored validator.

## 5.6 Function: `validate_phishtank_feed(response)`

**Purpose:** Validate the basic structure of the downloaded JSON response.

The function performs two checks:

1. The response must contain valid JSON.
2. The top-level JSON structure must be a list.

### Expected structure

```json
[
    {
        "phish_id": 9553149,
        "url": "https://example.invalid",
        "phish_detail_url": "https://example.invalid/detail",
        "verified": "yes",
        "online": "yes"
    }
]
```

This is an illustrative example, not a complete representation of every field in the feed.

### Why validate only the JSON structure?

The current stage is responsible for ingestion, not data cleaning.

Individual records may contain different fields or values. Applying record-level filtering during ingestion could discard information that may be useful later.

Therefore, the current validation boundary is intentionally limited.

The function:

- Parses the response as JSON.
- Rejects invalid JSON.
- Checks that the top-level object is a list.
- Returns the parsed records without modifying them.

If parsing fails or the top-level structure is incorrect, a `ValueError` is raised.

### Why not validate every URL at this stage?

URL validation and data quality checks belong to later processing stages.

The ingestion layer should preserve the source data so that downstream processing decisions remain explicit and reproducible.

## 5.7 Function: `save_raw_snapshot(response)`

**Purpose:** Save the original downloaded response as a timestamped raw snapshot.

### Implementation steps

1. Create the PhishTank raw directory if it does not exist.
2. Generate a UTC timestamp.
3. Construct a unique filename.
4. Write the original response bytes.
5. Return the saved file path.

### Snapshot filename format

```text
phishtank_YYYY-MM-DD_HH-MM-SS-microseconds.json
```

Example:

```text
phishtank_2026-11-02_06-59-00-041867.json
```

### Why use timestamped snapshots?

Timestamped snapshots:

- Preserve historical feed versions.
- Prevent earlier snapshots from being overwritten.
- Help identify which data was downloaded during a particular run.
- Support later comparison and debugging.
- Provide a basis for source provenance.

### Why use UTC?

UTC avoids ambiguity caused by local timezone differences.

It provides a consistent reference when comparing timestamps across multiple sources.

### Why save `response.content`?

The function uses:

```python
file_path.write_bytes(response.content)
```

Instead of parsing the records and serializing them again, the implementation saves the original response body bytes exposed by Requests.

This avoids rewriting the source response into a newly formatted JSON representation.

The parsed records are used for validation, but the raw snapshot is kept separate from that parsed representation.

## 5.8 Function: `run_phishtank_ingestion(saved_etag=None)`

**Purpose:** Execute the complete PhishTank ingestion workflow.

This function coordinates the preceding functions and returns a structured result to the orchestrator.

### Scenario A — HTTP 304: Feed unchanged

When the HEAD request returns HTTP 304:

- The feed is treated as unchanged.
- No GET request is made.
- No JSON validation is performed.
- No new snapshot is saved.
- The previous ETag is retained in the result.

Example result:

```python
{
    "source": "phishtank",
    "status": "unchanged",
    "etag": saved_etag,
    "records": None,
    "snapshot_path": None
}
```

### Scenario B — HTTP 200: Feed updated

When the HEAD request returns HTTP 200:

1. The complete feed is downloaded.
2. The response is parsed and validated.
3. The original response is saved as a timestamped snapshot.
4. The ETag from the GET response is retrieved.
5. A structured result is returned.

Example result:

```python
{
    "source": "phishtank",
    "status": "updated",
    "etag": response.headers.get("ETag"),
    "records": records,
    "snapshot_path": snapshot_path
}
```

### Why return a structured result?

The orchestrator should not need to understand the internal HTTP operations of each source module.

Returning a consistent result makes it easier to integrate additional sources later.

---

# 6. Metadata Management

## 6.1 Purpose

Raw snapshots preserve downloaded feed data.

However, the ingestion system also needs to maintain information about the state of each source.

For example:

- When was the source last checked?
- When was the last successful download?
- What ETag was previously received?
- Which snapshot was saved most recently?

This information is stored separately from the raw feed.

Current file:

```text
data/metadata/ingestion_state.json
```

## 6.2 Metadata Structure

The metadata manager uses a shared structure for all planned sources.

```json
{
    "sources": {
        "phishtank": {
            "etag": null,
            "last_checked_at": null,
            "last_successful_fetch_at": null,
            "last_snapshot": null
        },
        "openphish": {
            "etag": null,
            "last_checked_at": null,
            "last_successful_fetch_at": null,
            "last_snapshot": null
        },
        "tranco": {
            "etag": null,
            "last_checked_at": null,
            "last_successful_fetch_at": null,
            "last_snapshot": null
        }
    }
}
```

The initial values are `null` because no successful ingestion has yet been recorded for those sources.

### Metadata fields

| Field | Description |
|---|---|
| `etag` | Most recently stored ETag for the source |
| `last_checked_at` | Time of the most recent completed source check |
| `last_successful_fetch_at` | Time of the most recent successful feed download |
| `last_snapshot` | Filename of the latest saved snapshot |

Timestamps are stored in ISO 8601 UTC format.

## 6.3 Function: `load_metadata()`

Loads metadata from the JSON file.

If the file does not exist, the function returns a deep copy of `DEFAULT_METADATA`.

### Why use `deepcopy()`?

The metadata structure contains nested dictionaries.

A shallow copy could leave nested dictionaries shared between objects.

Using `deepcopy()` ensures that a newly initialized metadata structure can be modified independently without unintentionally changing the default template.

The function does not create a metadata file just by loading defaults.

## 6.4 Function: `save_metadata(metadata)`

Saves the supplied metadata to disk.

It:

1. Creates the parent directory if necessary.
2. Opens the metadata file.
3. Serializes the metadata as JSON.
4. Uses indentation for readability.

## 6.5 Function: `get_source_metadata(metadata, source)`

Retrieves the metadata dictionary for a particular source.

If the source does not exist, the function raises a `ValueError`.

This prevents silent access to an invalid source name.

## 6.6 Function: `update_source_metadata(metadata, source, updates)`

Updates selected fields for a particular source.

Before applying the updates, the function checks:

1. Whether the source exists.
2. Whether all requested fields are valid metadata fields.

Unknown fields raise a `ValueError`.

### Why restrict metadata updates?

This prevents accidental introduction of arbitrary fields and helps catch spelling mistakes.

It also makes the metadata structure more predictable as additional sources are introduced.

---

# 7. Central Orchestration

File:

```text
src/ingestion/main.py
```

The central entry point coordinates the current PhishTank workflow.

### Why separate orchestration from source logic?

The source module should understand how to communicate with its feed.

The orchestrator should understand how to manage the application's overall ingestion workflow.

Separating these responsibilities makes it easier to introduce additional sources without putting all their HTTP and parsing logic inside `main.py`.

## 7.1 Current execution sequence

1. Load existing metadata.
2. Retrieve PhishTank metadata.
3. Extract the saved ETag.
4. Call `run_phishtank_ingestion()`.
5. Generate the current UTC timestamp.
6. Inspect the returned ingestion status.
7. Prepare the metadata updates.
8. Update the PhishTank metadata.
9. Save the metadata file.

## 7.2 Metadata behaviour

The metadata update rules differ depending on the result.

| Metadata field | HTTP 304 — unchanged | HTTP 200 — updated |
|---|---|---|
| `etag` | Preserved | Updated from GET response |
| `last_checked_at` | Updated | Updated |
| `last_successful_fetch_at` | Preserved | Updated |
| `last_snapshot` | Preserved | Updated |

### Why preserve `last_successful_fetch_at` on HTTP 304?

An HTTP 304 indicates that the resource has not changed.

The source was checked successfully, but no new feed was downloaded.

Therefore, the last successful fetch timestamp should not be changed.

This keeps the distinction between checking a source and downloading new data.

---

# 8. Error Handling

The current implementation handles the following conditions:

| Condition | Behaviour |
|---|---|
| HTTP 304 | Treat feed as unchanged |
| HTTP 200 | Proceed to feed download |
| Other unsuccessful HTTP responses | Raise an HTTP error |
| Invalid JSON | Raise `ValueError` |
| Top-level JSON is not a list | Raise `ValueError` |
| Request timeout | Requests raises a timeout exception |
| Unknown ingestion status | Main raises `ValueError` |
| Unknown metadata source | Metadata manager raises `ValueError` |
| Invalid metadata field | Metadata manager raises `ValueError` |

### Current limitations

The implementation does not yet include:

- Automatic HTTP retries.
- Exponential backoff.
- Dedicated structured logging.
- Atomic snapshot writes.
- A fallback source.
- An official authenticated PhishTank feed integration.
- A policy for retaining the previous ETag when a successful GET response does not supply a new one.

These are potential improvements, not existing features.

---

# 9. Testing Strategy

Testing is performed at multiple levels.

HTTP requests are mocked during testing so that the tests can run with predictable responses without downloading the full feed repeatedly.

## 9.1 Metadata tests

File:

```text
tests/test_metadata.py
```

Tests cover:

- Default metadata loading.
- Metadata saving and loading.
- Retrieving source metadata.
- Updating selected metadata fields.
- Preserving fields that were not updated.

## 9.2 Main pipeline tests

File:

```text
tests/test_main.py
```

Tests cover:

- HTTP 304 scenario.
- HTTP 200 scenario.
- Correct metadata updates.
- Preservation of previous metadata values.

## 9.3 PhishTank unit tests

File:

```text
tests/test_phishtank.py
```

### Test 1 — Unchanged feed

Checks that:

- The function returns an unchanged status.
- GET is not called.
- Snapshot creation is not called.

### Test 2 — Updated feed

Checks that:

- The feed is retrieved.
- Records are retained.
- The raw snapshot is saved.
- The returned result contains the expected data.

### Test 3 — Invalid JSON

Checks that:

- Invalid JSON is rejected.
- A `ValueError` is raised.
- Snapshot creation is not performed.

## 9.4 Integration tests

File:

```text
tests/test_integration.py
```

The integration tests use the actual application components:

- Main orchestration.
- Metadata management.
- PhishTank ingestion.

Only HTTP responses are mocked.

The tests cover:

1. Complete unchanged-feed workflow.
2. Complete updated-feed workflow.

This verifies that the individual components operate correctly together.

## 9.5 Running the tests

From the repository root:

```bash
python tests/test_metadata.py
python tests/test_main.py
python tests/test_phishtank.py
python tests/test_integration.py
```

---

# 10. Data Organisation

The ingestion workflow stores raw source data separately from metadata.

```text
data/
│
├── raw/
│   └── phishtank/
│       ├── phishtank_<timestamp>.json
│       └── phishtank_<timestamp>.json
│
├── master/
│
└── metadata/
    └── ingestion_state.json
```

### Raw directory

Stores original source snapshots.

Each downloaded version is preserved separately.

### Metadata directory

Stores the local ingestion state.

This includes ETags, timestamps, and snapshot references.

### Master directory

Reserved for future consolidated datasets.

Master dataset processing will begin after the three source ingestion modules have been implemented.

---

# 11. Design Decisions and Rationale

This section records the major engineering decisions made during the development of the ingestion layer.

| Design decision | Reasoning |
|---|---|
| Independent source modules | Each intelligence source may have a different API, feed format, and update mechanism. |
| Central orchestrator | Keeps application-level workflow separate from source-specific implementation. |
| Shared metadata manager | Provides a common interface for maintaining source-level state. |
| Conditional HEAD request | Avoids unnecessary full feed downloads. |
| ETag-based update checking | Uses HTTP validators to determine whether a resource has changed. |
| Separate GET request | Retrieves the response body only when an update is indicated. |
| Narrow JSON validation | Confirms basic structure without making record-level assumptions. |
| Preserve original response bytes | Avoids rewriting or transforming raw source data. |
| Timestamped snapshots | Preserves historical versions instead of overwriting previous data. |
| UTC timestamps | Provides consistent timestamps across sources and systems. |
| Separate raw and master storage | Keeps source data independent of downstream transformations. |
| Source-specific metadata | Allows each feed to maintain its own ingestion state. |
| Mocked HTTP tests | Enables repeatable testing without repeated large downloads. |
| No cleaning during ingestion | Maintains separation between data acquisition and downstream processing. |

## 11.1 Why was `last_successful_processing_at` not included?

The initial metadata design considered tracking successful processing timestamps.

However, the current implementation does not perform master dataset processing.

Maintaining a processing timestamp before that stage exists would introduce metadata for an operation that is not yet implemented.

Therefore, the current metadata structure tracks ingestion activity only.

A processing timestamp can be introduced when the corresponding processing stage is developed.

## 11.2 Why are raw snapshots and metadata excluded from Git?

Raw threat intelligence feeds can be large and may change frequently.

Local metadata also contains machine-specific ingestion state, including ETags and timestamps.

Committing these files would create unnecessary repository growth and make the repository depend on one developer's local execution state.

The `.gitignore` file therefore excludes:

- Raw snapshots.
- Generated master datasets.
- Local metadata.
- Virtual environments.
- Secrets and environment files.
- Python cache files.
- Local editor settings.

---

# 12. Next Steps

The ingestion layer will be developed in the following order.

### Step 1 — Complete PhishTank documentation and implementation review

- [x] Implement feed checking.
- [x] Implement feed downloading.
- [x] Implement JSON validation.
- [x] Implement timestamped raw snapshots.
- [x] Implement metadata management.
- [x] Integrate with the main entry point.
- [x] Add unit tests.
- [x] Add integration tests.
- [ ] Review remaining edge cases and improve error handling.

### Step 2 — OpenPhish ingestion

- [ ] Understand the source feed format.
- [ ] Identify its update mechanism.
- [ ] Implement feed retrieval.
- [ ] Implement source-specific validation.
- [ ] Save raw snapshots.
- [ ] Integrate metadata updates.
- [ ] Add unit and integration tests.

### Step 3 — Tranco ingestion

- [ ] Understand the source dataset format.
- [ ] Identify the update mechanism.
- [ ] Implement data retrieval.
- [ ] Implement source-specific validation.
- [ ] Save raw snapshots.
- [ ] Integrate metadata updates.
- [ ] Add unit and integration tests.

### Step 4 — Multi-source orchestration

- [ ] Integrate all three source modules.
- [ ] Maintain independent source metadata.
- [ ] Handle individual source failures.
- [ ] Test the complete ingestion workflow.

### Step 5 — Master dataset processing

Only after all three source ingestion modules are implemented:

- [ ] Inspect source schemas.
- [ ] Design a common representation.
- [ ] Combine source data.
- [ ] Handle duplicates and overlapping records.
- [ ] Preserve source provenance.
- [ ] Generate and validate the master dataset.

---

**Final design principle:** Every source should be independently ingestible, every raw snapshot should remain traceable to its source, and all downstream transformations should be performed in separate, explicitly documented stages.