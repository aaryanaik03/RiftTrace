---
sessionId: session-261221-153409-wklv
---

# Repository Assessment

### Current structure
```text
rifttrace/
└── README.md
```
`README.md` describes a League of Legends opponent scouting, macro analysis, and draft intelligence platform. Git reports no other tracked, untracked, or ignored files.

### Code and configuration
- No application code, tests, dependency manifests, technology stack, or runtime configuration are present.
- Git is initialized on `main`; the working tree is clean.
- No installation, build, launch, deployment, or contribution instructions are documented.

### Issues and setup considerations
- The intended users, initial features, data sources, technology choices, and hosting are not yet defined.
- Investigate Riot Games API access, developer registration, rate limits, permitted use, and data availability before depending on live game data. Do not assume every desired scouting or macro metric is available.
- Future setup will need documented runtime versions, dependency installation, local startup, tests, and secure handling of API credentials.
- Semantic code search could not run because its separate user agreement has not been accepted; the available repository files were inspected directly.

# Roadmap

### Goal
Build RiftTrace incrementally, starting with a small useful scouting experience and adding macro analysis and draft intelligence only after data availability and basic workflows are validated.

### Milestones
1. Define the target users, initial scouting workflow, success criteria, and a small first release; validate Riot data access and policy constraints.
2. Select an appropriate stack and establish a runnable project skeleton, documented local setup, basic tests, and safe secret management.
3. Deliver a basic opponent scouting flow using permitted data, with clear loading, empty, and error states.
4. Add selected macro-analysis insights supported by available match data, explaining limitations and calculations.
5. Add draft intelligence grounded in available data; validate recommendations and document their limitations.
6. Harden and prepare for release with broader tests, accessibility checks, operational documentation, and deployment configuration.

Scope, stack, architecture, data sources, and hosting remain decisions for a later approved implementation plan. No files or packages will be changed as part of this assessment.

# Delivery Steps

###   Step 1: Define the first release and validate data access
The initial product scope and feasibility constraints are documented.
- Identify target users and one end-to-end scouting workflow.
- Verify Riot API registration, applicable policies, available data, and rate limits.
- Define success criteria and defer unsupported insights.

###   Step 2: Establish a runnable foundation
A minimal project can be started and checked locally.
- Choose the stack and project layout after scope is agreed.
- Add dependency and runtime configuration, basic automated checks, and secure configuration for secrets.
- Document prerequisites and startup instructions.

###   Step 3: Deliver opponent scouting
Users can view a basic scouting report from permitted data.
- Implement the agreed data retrieval and report workflow.
- Handle loading, missing data, rate limits, and service errors.
- Add tests covering the workflow and key failure cases.

###   Step 4: Add macro analysis
Users can view a small set of explainable match insights.
- Select metrics supported by the validated data source.
- Implement calculations and explain their limitations.
- Test representative and incomplete match data.

###   Step 5: Add draft intelligence and release readiness
Users can access validated draft insights in a release-ready application.
- Implement a focused draft workflow using available data and clearly state its limitations.
- Add relevant tests and accessibility checks.
- Document deployment, configuration, and operational requirements.