# Live Phishing URL Detection System

> A modular phishing URL detection pipeline integrating threat intelligence, machine learning, and continuous monitoring.

## 1. Project Overview

Phishing is a cybersecurity threat in which attackers use deceptive URLs and websites to trick users into revealing sensitive information, sharing credentials, or performing unsafe actions.

The objective of this project is to develop a **Live Phishing URL Detection System** that combines threat intelligence from multiple sources with machine learning techniques to identify potentially malicious URLs.

Instead of treating phishing detection as a standalone classification problem, this project approaches it as an end-to-end pipeline involving data collection, ingestion, validation, preprocessing, feature engineering, model development, live inference, and continuous evaluation.

The system is being developed incrementally, with a modular architecture that keeps individual stages independent and maintainable.

The current implementation focuses on the first stage: **threat intelligence data ingestion and raw data storage**.

## 2. Research Inspiration

This project is inspired by the research paper:

**A Dynamic Phishing URL Detection System Integrating Advanced Machine Learning and Crowdsourced Threat Intelligence** — IEEE Access, 2026.

The broader direction is to integrate machine learning with dynamically updated threat intelligence rather than relying exclusively on static phishing datasets.

The implementation in this repository is an independent development effort inspired by this research direction. The complete system is being built incrementally, and not all proposed capabilities have been implemented yet.

## 3. Project Objectives

The primary objectives are:

1. Collect phishing and domain intelligence from multiple sources.
2. Build independent ingestion workflows for each source.
3. Validate incoming data while preserving original source records.
4. Maintain timestamped raw data snapshots.
5. Track ingestion activity and source updates through metadata.
6. Develop a consolidated dataset from multiple intelligence sources.
7. Perform data cleaning and preprocessing.
8. Extract meaningful URL-based features.
9. Train and evaluate machine learning models.
10. Integrate the trained model into a live prediction workflow.
11. Monitor system performance and support continuous evaluation and adaptation.

## 4. Overall Project Pipeline

The complete project is envisioned as the following end-to-end workflow:

<img src="images/overall_project_pipeline.png" alt="Phishtank Ingestion Flow" width="600">


### Explanation of the stages

| Stage | Description |
|---|---|
| Data Collection | Collect information from phishing and domain intelligence sources. |
| Raw Storage | Preserve the original downloaded datasets and source snapshots. |
| Data Cleaning | Identify and handle inconsistent, duplicate, or unsuitable records. |
| Preprocessing | Prepare the cleaned data for subsequent analysis and model development. |
| Feature Extraction | Extract meaningful characteristics from URLs and related data. |
| Model Training | Train machine learning models using prepared datasets. |
| Live Prediction | Use the trained model to classify incoming URLs. |
| Evaluation | Measure model performance using appropriate evaluation metrics. |
| Output Report | Present predictions, evaluation results, and relevant system information. |

This represents the overall development pipeline, not the current implementation status.

## 5. System Lifecycle

In addition to the end-to-end development pipeline, the system is intended to follow an operational lifecycle.

<img src="images/operational_system_lifecycle.png" alt="Phishtank Ingestion Flow" width="600">

### Explanation of the lifecycle

| Stage | Description |
|---|---|
| Data Ingestion | Retrieve data from external intelligence sources. |
| Data Validation | Verify that incoming data has the expected structure and format. |
| Cleaning | Handle data quality issues and inconsistencies. |
| Preprocessing | Transform data into a suitable representation. |
| Feature Engineering | Generate and select features required by the detection model. |
| Model Inference | Apply the trained model to incoming URLs. |
| Monitoring | Observe system behaviour and prediction performance. |
| Analysis | Examine data, predictions, errors, and system behaviour. |
| Evaluation | Assess model and system performance. |
| Adaptation | Use evaluation and monitoring results to guide improvements and updates. |

The lifecycle is intended to support continuous improvement as new threat intelligence becomes available and the system evolves.

## 6. High-Level System Architecture

The intended architecture separates source-specific ingestion, shared data management, dataset processing, and machine learning.

<img src="images/high_level_system_architecture.png" alt="Phishtank Ingestion Flow" width="600">

**Note:** This is the intended system architecture. At present, only the PhishTank ingestion workflow and its supporting metadata and orchestration components are implemented.

Separate, detailed diagrams for the individual pipeline stages will be added as those components are developed.

## 7. Current Implementation Status

| Component | Status |
|---|---|
| Project configuration | Implemented |
| PhishTank ingestion | Implemented |
| Conditional HTTP feed checking using ETags | Implemented |
| JSON structure validation | Implemented |
| Timestamped raw snapshots | Implemented |
| Shared metadata manager | Implemented |
| Central orchestration for PhishTank | Implemented |
| PhishTank unit tests | Implemented |
| Metadata unit tests | Implemented |
| Main pipeline tests | Implemented |
| PhishTank integration tests | Implemented |
| OpenPhish ingestion | Pending |
| Tranco ingestion | Pending |
| Multi-source orchestration | Pending |
| Master dataset processing | Pending |
| Data cleaning and preprocessing | Pending |
| Feature engineering | Pending |
| Model training | Pending |
| Live model inference | Pending |
| Monitoring and adaptation | Pending |
| Evaluation and output reporting | Pending |

## 8. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Requests | HTTP communication with external feeds |
| JSON | Feed parsing and metadata storage |
| pathlib | Filesystem path management |
| python-dotenv | Environment variable support |
| Pandas | Planned dataset processing |
| Git | Version control |
| GitHub | Source code management and collaboration |

Dependencies are maintained in `requirements.txt`.

## 9. Repository Structure

```text
live-phishing-detection/
│
├── .vscode/
│
├── data/
│   ├── raw/
│   │   └── phishtank/
│   ├── master/
│   └── metadata/
│
├── src/
│   ├── config.py
│   │
│   └── ingestion/
│       ├── __init__.py
│       ├── main.py
│       ├── metadata.py
│       ├── phishtank.py
│       ├── openphish.py
│       ├── tranco.py
│       ├── validate_snapshot.py
│       └── README.md
│
├── tests/
│   ├── test_metadata.py
│   ├── test_main.py
│   ├── test_phishtank.py
│   └── test_integration.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

Some directories and files are created locally during execution. Generated data, local metadata, virtual environments, and editor settings are intentionally excluded from version control.

### Important directories

**`src/`**

Contains the application source code.

**`src/ingestion/`**

Contains source-specific ingestion logic, metadata management, and orchestration.

**`tests/`**

Contains unit and integration tests.

**`data/raw/`**

Stores original downloaded source snapshots.

**`data/master/`**

Reserved for consolidated datasets created during later processing stages.

**`data/metadata/`**

Stores local ingestion state, including ETags and references to the latest snapshots.

## 10. Installation and Setup

### Prerequisites

- Python 3
- Git
- pip

### Clone the repository

```bash
git clone https://github.com/saanviupadhyay2708/live-phishing-detection.git

cd live-phishing-detection
```

### Create a virtual environment

```bash
python3 -m venv .venv
```

Activate on macOS/Linux:

```bash
source .venv/bin/activate
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## 11. Running the Current Implementation

The current executable workflow is the PhishTank ingestion pipeline.

Run the following command from the repository root:

```bash
python -m src.ingestion.main
```

The workflow:

1. Loads the existing ingestion metadata.
2. Retrieves the previously saved PhishTank ETag.
3. Checks whether the feed has changed.
4. Downloads the feed if required.
5. Validates the JSON response.
6. Saves the original response as a timestamped raw snapshot.
7. Updates the local ingestion metadata.

If the feed is unchanged, the system avoids downloading and storing another copy.

For implementation details, refer to [`src/ingestion/README.md`](src/ingestion/README.md).

## 12. Testing

The current test suite covers:

- Metadata initialization and persistence.
- Metadata retrieval and updates.
- Conditional feed checking.
- HTTP 304 handling.
- HTTP 200 handling.
- JSON validation.
- Raw snapshot preservation.
- Integration between the PhishTank module, metadata manager, and orchestrator.

Tests use mocked HTTP responses so they can be executed without repeatedly downloading the full feed.

Run the test scripts from the project root:

```bash
python tests/test_metadata.py
python tests/test_main.py
python tests/test_phishtank.py
python tests/test_integration.py
```

## 13. Data Management Principles

The project follows several data management principles.

### Preserve raw source data

Original downloaded responses are stored as timestamped snapshots.

### Separate ingestion and processing

The ingestion layer collects and preserves source data. Data cleaning, transformation, and feature engineering are responsibilities of later stages.

### Maintain source provenance

Each source has its own metadata and ingestion workflow.

### Avoid unnecessary downloads

Conditional HTTP requests are used where supported by the source.

### Keep generated data out of version control

Large downloaded datasets, local metadata, secrets, and virtual environments are excluded from Git.

## 14. Development Roadmap

### Phase 1 — Threat Intelligence Ingestion

- [x] Establish project structure.
- [x] Configure the Python environment.
- [x] Implement PhishTank ingestion.
- [x] Implement ETag-based conditional checking.
- [x] Implement JSON structure validation.
- [x] Save timestamped raw snapshots.
- [x] Implement shared metadata management.
- [x] Implement central orchestration for PhishTank.
- [x] Add unit and integration tests.
- [ ] Implement OpenPhish ingestion.
- [ ] Implement Tranco ingestion.
- [ ] Integrate all three sources into the orchestrator.

### Phase 2 — Master Dataset Development

- [ ] Inspect the schemas of all source datasets.
- [ ] Design a common dataset representation.
- [ ] Read and combine raw snapshots.
- [ ] Handle duplicate records and source overlap.
- [ ] Preserve source provenance.
- [ ] Create the master dataset.
- [ ] Validate the consolidated dataset.

### Phase 3 — Data Cleaning and Feature Engineering

- [ ] Identify data quality issues.
- [ ] Define cleaning and preprocessing rules.
- [ ] Extract URL-based features.
- [ ] Explore relevant statistical and lexical characteristics.
- [ ] Prepare training and evaluation datasets.

### Phase 4 — Machine Learning Development

- [ ] Establish baseline models.
- [ ] Train candidate machine learning models.
- [ ] Compare model performance.
- [ ] Tune model parameters.
- [ ] Evaluate generalization on unseen data.
- [ ] Select a suitable model.

### Phase 5 — Live Detection and Inference

- [ ] Design the live prediction workflow.
- [ ] Integrate the trained model.
- [ ] Develop an interface or API.
- [ ] Handle incoming URL predictions.
- [ ] Produce prediction results.

### Phase 6 — Monitoring, Evaluation and Adaptation

- [ ] Monitor system behaviour.
- [ ] Analyse prediction results.
- [ ] Evaluate model performance.
- [ ] Identify performance degradation.
- [ ] Explore model and dataset updates.
- [ ] Generate evaluation reports.

## 15. Collaboration Guidelines

This project is being developed as a modular codebase.

Contributors should:

1. Understand the existing architecture before modifying shared components.
2. Keep source-specific logic inside its corresponding module.
3. Avoid mixing ingestion with downstream dataset processing.
4. Preserve original source records.
5. Add or update tests when changing implementation behaviour.
6. Document significant design decisions.
7. Avoid committing generated datasets, local state, or secrets.

## 16. Limitations

The current repository represents the initial ingestion stage, not a complete phishing detection product.

Current limitations include:

- Only PhishTank ingestion has been implemented.
- The current PhishTank feed is accessed through a third-party mirror.
- The mirror's freshness and completeness have not been independently established.
- OpenPhish and Tranco are not yet implemented.
- No consolidated master dataset exists yet.
- No machine learning model has been trained or deployed.
- Live inference and monitoring are future development stages.

A successful ingestion does not, by itself, establish whether a URL is malicious or safe.

---

**Repository:** https://github.com/saanviupadhyay2708/live-phishing-detection

**Development principle:** Build each stage independently, document its design decisions, test its behaviour, and integrate it into the larger system.