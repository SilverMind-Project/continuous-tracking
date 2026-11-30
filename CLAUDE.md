# CLAUDE.md

Guidance for Claude Code agents working in this repository.

## Skills to load

| Skill | Use when |
| --- | --- |
| `.claude/skills/engineering-standards/SKILL.md` | CTS architecture, repositories, configuration, tests, wire formats, units, caches, security boundaries, logging, and naming |
| `.claude/skills/cts-pipeline/SKILL.md` | Frame stages, execution paths, tracker-round side effects, batching, StageRunner/FrameContext, and replay fixture formats |
| `.claude/skills/cts-signals/SKILL.md` | Dementia signals, detectors, baselines, robust z-scores, hysteresis, severity, protobuf/CC kind plumbing, and signal tests |
| `.claude/skills/cts-spatial-fusion/SKILL.md` | Floor-plane localization, homography Jacobian, measurement covariance, cross-camera fusion, Kalman/ZUPT, primary camera selection, and posture geometry weighting |
| `.claude/skills/cts-identity-governance/SKILL.md` | PH identity evidence, the identity resolver, authority order, ReID gallery lifecycle, revisions, operator corrections, external identity evidence, and identity provenance |
| `.claude/skills/rf-ingress/SKILL.md` | `rf-ingress/` adapters (`simulator`, `device_ranging_mqtt`, `ble_scanner_mqtt`, `anchor_ranging_mqtt`), conformance kit, multilateration solver, clock offset tracking, replay/bench CLI, and wearable stream publishing |
| `.claude/skills/wear-companion/SKILL.md` | `wear-companion/` Wear OS companion app (`:core` pure Kotlin FSMs/batcher, `:app` `bleOnly`/`dualMode` flavors, zero-network manifest invariant) |
| `/home/sriram/code/nanai/.claude/skills/nanai-workspace/SKILL.md` | Any change spanning more than one repository: repo map, gates, proto two-repo rule, milestone workflow |

`engineering-standards` lists its rules as one-liners and keeps the detail in `reference/` beside
it (approved libraries, SQL rules, migrations, Go, domain principles). Cross-cutting rules
(markdown, comments, time, the Python environment, migrations, SQL) are in `.claude/rules/` and
load for matching files.

## What This System Does

The **Continuous Tracking System (CTS)** monitors seniors with early dementia via RTSP cameras. It:

- Pulls camera streams via a go2rtc sidecar and uploads JPEG keyframes to MinIO
- Tracks individuals using a single floor-plane Kalman world tracker (PersonHypothesis entities, Hungarian association over calibrated floor positions)
- Re-identifies people across cameras using a Bayesian posterior over identity candidates (ArcFace face recognition + SOLIDER-REID body appearance)
- Detects dementia-relevant behavioural patterns: pacing, sundowning, bathroom anomaly, prolonged stillness, nighttime movement, unexplained absence
- Streams results via Redis Streams (protobuf wire format) to `cognitive-companion`, a BFF gateway that serves the Vue admin UI

**Infrastructure**: TimescaleDB + pgvectorscale (StreamingDiskANN) · Redis Streams (AOF) · MinIO · Triton Inference Server. **GPU support**: NVIDIA only (TensorRT/CUDA execution provider via ONNX Runtime). **Shared libraries**: `triton-shared/` (sibling) provides the Triton gRPC client (`TritonClientProtocol`, `TritonGrpcClient`) and inference pre/post-processing used by both CTS and `scene-analysis-service`.

## Design Documents

The canonical reference for architecture decisions is this file, `.claude/skills/`, and the code.
See [`docs/README.md`](docs/README.md) for the three-tier documentation delineation standard
(`.claude/skills/` for normative agent rules, `docs/` for repo-scoped engineering architecture,
runbooks, wire contracts, and ADRs, and `../silvermind-project.github.io/docs/` for public guides
and deep-dive series). The architecture reference is
[docs/systems-architecture.md](docs/systems-architecture.md): the service diagram,
the PersonHypothesis world-tracker model and its 10-step loop, the frame pipeline, the identity
resolver and how priors update, home-camera nuances, rtsp-ingress and camera configuration, the
settings coupling rule, and the CTS-to-CC wire contract. The CC-side companion doc is
[`../cognitive-companion/docs/systems-architecture.md`](../cognitive-companion/docs/systems-architecture.md).

## Repository Layout

```text
.
├── rtsp-ingress/                  Go RTSP ingest service (cmd/server, internal/{config,go2rtc,imageops,
│                                  media,metrics,motion,poll,reconciler,supervisor})
├── rf-ingress/                    Python hardware-neutral RF ingress (rf_ingress/{adapters,solver,clock,site_config,publish,pipeline,health,replay,proto}, config/scenarios/, tests/conformance/)
├── wear-companion/                Kotlin Wear OS companion (:core pure JVM FSMs/batcher, :app bleOnly + dualMode flavors)
├── wear-uwb-probe/                Standalone Wear OS UWB bench probe (:core JVM, :app APK, scripts/analyze_probe_jsonl.py)
├── tracking-orchestrator/         Python ML orchestration service
│   ├── app/domain/                Frozen dataclasses (Detection, WorldObservation, PersonHypothesis, …)
│   ├── app/inference/             Triton gRPC client (delegates to triton_shared) + ReID/Pose wrappers
│   ├── app/tracking/              world tracker (world/: Kalman, association, cost matrix, dedup), identity resolver
│   ├── app/trajectory/            Trajectory writer, dementia signal detectors, posture classifier, motion energy, robust stats
│   ├── app/transport/             Redis Streams codec (protobuf), publishers
│   ├── app/services/              Coordinating services (config sync, identity rewriter, ...)
│   ├── app/storage/               Repository protocols, InMemory impls, Postgres impls, MigrationRunner
│   ├── app/routers/               Internal FastAPI endpoints (dashboard, live, calibration, gallery, corrections, trajectory)
│   ├── app/pipeline/              Frame processing pipeline (detection, tracking, pose, ReID, privacy enforcement)
│   ├── app/calibration/, app/sampling/, app/observability/, app/config/
│   ├── app/cli.py                 `cts-db` migration CLI (migrate / rollback / status)
│   ├── app/proto/                 Generated protobuf Python bindings (committed)
│   └── migrations/                SQL migrations (0001_init baseline; numbered .up.sql/.down.sql pairs)
├── triton-models/                 Triton model configs + export/download scripts (triton-models-jetson/ for Jetson)
│                                  one directory per model (person-detector YOLO26L, reid-solider, pose-rtmpose,
│                                  face-*, depth-anything-v2, clip-vision, florence-2*); see its README.md
├── proto/                         Protobuf contracts (frame, tracking, signals, scene)
├── calibration-data/, scripts/, tools/
└── docs/                          Architecture, runbook, wire-format spec
```

Siblings: `../cognitive-companion/` (BFF, its own CLAUDE.md), `../triton-shared/`,
`../kubernetes/continuous-tracking/` (K8s manifests).

## Non-negotiable invariants

- Layering `core → domain → storage → tracking.world → services → transport → routers`, enforced by import-linter.
  Nothing above `storage` imports a concrete `Postgres*` class; services depend on `Protocol`s.
- Every persistent resource is a `Protocol` + `InMemory*` + `Postgres*` triplet with identical
  filters, wired explicitly in `app/main.py`.
- Domain objects are frozen dataclasses; change them with `dataclasses.replace`.
- SQL uses asyncpg `$N` params and schema-qualifies every table (`continuous_tracking.<table>`).
- Schema changes are new numbered migration pairs on top of `0001_init`; never edit an applied
  migration or drop and recreate the database.
- Redis Streams carry raw protobuf bytes through `app/transport/codec.py`; clients set
  `decode_responses=False`. Proto changes are two-repo changes (see Proto Codegen).
- Timestamps are timezone-aware (`datetime.now(UTC)`, Go `time.Now().UTC()`).
- An identity commit needs sensory (face or ReID) evidence; the temporal prior alone never
  commits. Overturned identities publish an `IdentityRevision` on `tracking.revisions`.
- Use the project venv at `tracking-orchestrator/.venv/`, never system Python. Markdown has no
  em-dashes.
- Never commit machine IP addresses, MAC addresses, PC names/hostnames, SSH host aliases, build
  account names, or local Windows paths into git (use RFC 5737 `192.0.2.x` and placeholders in
  docs/tests).

## Cross-repository contracts

- **Proto:** editing `proto/` is a two-repo change; `make proto` writes the CTS and CC bindings,
  and every producer and consumer in both repositories changes in the same change set.
- **Settings coupling:** `resolver.revision_horizon_s` is mirrored by CC `cts.revision_horizon_s`;
  change both together.
- **Face wire contract:** `tracking-orchestrator/app/inference/face_id_client.py` consumes
  person-identification-service `POST /api/v1/identify`; a `FaceDetection` field change lands in
  both repositories together.
- **Configuration:** CC owns cameras, rooms, the floor plan, privacy zones, wearable devices,
  bindings, RF nodes, and position sensors; CTS reads them only through `app/services/cc_config_sync.py` (privacy
  zones arrive as each camera's `privacy_zones` in `GET /api/v1/cts/cameras` and are restored
  before the pipeline starts; wearables and `position_sensors` arrive via `GET /api/v1/wearables/site-config`).
- **Wearable and position-sensor streams:** `wearable.fixes` (`TagFix`, field `"fix"`, 72-hour `MINID` trim),
  `wearable.capabilities` (`AdapterCapability`, field `"capability"`), and `position.tracks`
  (`AnonymousPositionTrack`, field `"track"`, 1-hour `MINID` trim from `position_track_mqtt` or
  `position_track_simulator` to `PositionTrackSubscriber`, gated by `position_sensor.mode`) carry raw protobuf.
- **Household presence stream:** CC publishes `HouseholdPresence` (field `"presence"`, using shared
  `cts_contracts.household.PresenceStatus`) on `cc.household_presence`; CTS consumes it via
  `HouseholdPresenceSubscriber` for `ClosedWorldChannel` (fails closed when `roster_complete` is
  false; treats member statuses as unknown after 180 s).

## Claude Code guardrails

Start sessions in this directory (or `/cd` here): `.claude/settings.json` applies only from the
session's working directory. It sets `UV_FROZEN=1`, skips the vendored `CLAUDE.md` files under
`tools/go-mod-cache/`, and runs four hooks from `.claude/hooks/`:

- **Guard:** blocks `pytest` outside `tracking-orchestrator/.venv` or `rf-ingress/.venv`.
- **Post-edit:** an em-dash in an edited `.md` file, a `ruff check` failure in
  `tracking-orchestrator/` or `rf-ingress/`, or a `gofmt` finding in `rtsp-ingress/` comes back as feedback.
- **Stop:** flags added em-dashes and `uv.lock` churn. It blocks once and never loops.
- **Session start:** branch, changed files, gates.

Machine-wide guards live in `~/.claude/`. Run any blocked command yourself with `!` if it is
intended. `make hooks-test` (part of `make check` and CI) runs the hook test table.

## Quality Gate

Run before every PR. CI runs the same checks.

```bash
make check        # Python: ruff check + ruff format --check + mypy + import-linter + pytest (fast local gate)
make check-all    # Python + Go (golangci-lint + go test -race + go build) + buf lint + wear-check + wear-probe-check
make ci           # Authoritative gate: check-all + every integration-marked test (requires Docker)
make install-hooks  # Install the git pre-commit hooks (once per clone; includes the em-dash check)
make check-md       # Markdown has no em-dashes (also in make check and CI)
make docs-check     # Instruction files name only files that exist (also in make check)
```

For Wear OS Android APKs (`wear-companion`, `wear-uwb-probe`), pure-Kotlin `:core` checks run on Linux via `make wear-check` and `make wear-probe-check`, while Android APK builds run on the Windows build host via `../cognitive-companion/scripts/ccwin wear-build [--allow-dirty] [--probe]` (see `.claude/skills/wear-companion/SKILL.md` and the machine-wide `windows-build-pc` skill; use `--wake`/`--shutdown-if-woke` only when explicitly authorized by the owner).

**`make ci` is the authoritative gate.** `make check` is the fast local gate; `make check-all` adds Go and proto validation. `make ci` additionally runs `make test-integration` (`pytest -m integration tests`), which proves C1/C2 (WorldTracker end-to-end) and T5 (PH repository parity) against a testcontainer Postgres. These proofs must pass before merging any change to the tracker or storage layer. CI's `python-test` job runs the same two targets, `make test` and `make test-integration`, and `tests/contracts/test_ci_workflow_paths.py` fails if the workflow names a file that does not exist.

The pre-commit hooks (`make install-hooks`: a pinned `uv tool install pre-commit`, then `pre-commit install`) run ruff, ruff format, import-linter, and mypy from the project venv, golangci-lint through `make go-lint`, and buf through the pinned toolchain, so every hook uses the same tool versions as `make check` and CI. No test reads `DATABASE_URL`; integration tests use the session testcontainer.

**Always use the project venv** at `tracking-orchestrator/.venv/`. The Makefile uses it automatically. Sync dependencies with:

```bash
cd tracking-orchestrator && uv sync --frozen --extra dev
```

## Proto Codegen

Generated bindings are **committed to the repo** -- do not gitignore them. Regenerate after changing `.proto` files:

```bash
make proto          # Go (buf generate) + Python (protoc --python_out --pyi_out)
make proto-lint     # buf lint only
```

Requires `protoc >= 25` (`apt install protobuf-compiler`) and the project Go toolchain (`make go-install`). The `proto-py` target writes to `tracking-orchestrator/app/proto/`, `rf-ingress/rf_ingress/proto/`, and `../cognitive-companion/backend/integrations/proto/`.

## Known Tech Debt

| ID | Severity | Description |
| --- | --- | --- |
| TD-003 | Medium | Revision stream consumer group pre-created by publisher instead of admin tooling |
| TD-007 | Low | Validated by [`docs/identity-path-validation-2026-06.md`](docs/identity-path-validation-2026-06.md): Wave 4 deleted `PersonLocationState`, `old_location_history`, `old_sightings_record`, and `LocationWriter` in CC, consolidating all location truth in `PersonLocationService` (`presence_segments` and `location_observations`) and forwarding reCamera sightings on `cc.identity_assertions`. `PersonTrackingService` remains in CC for non-CTS workflow detection outputs and activity helpers. |
| TD-008 | Medium | DepthEstimator (`app/inference/depth.py`) is implemented and importable but not wired into the live frame pipeline. It is used only during homography auto-calibration. M7 (Occluded Posture Detection) will wire it into the posture slow-path. Do not connect it to `FrameProcessingPipeline` before M7 is complete. |
| TD-009 | Low | ReID crop invariant: `_crop_detection()` in `frame_pipeline.py` must always be called before `ReidEmbedder.embed_batch()`. Any refactor that moves or merges these calls must preserve this ordering or the gallery distances become meaningless. |
| TD-010 | Low | Floor-region visibility fix (Track G, implemented): `FloorPlaneFitter` inlier harvesting returns `floor_region_polygon` on `/internal/calibration/auto`, and CC `compute_visibility_from_homography` projects that boundary (not the image border) for the visibility polygon. Plan: `/home/sriram/code/nanai/notes/cc/guided-companion/guided-companion-trackG-floor-geometry.md`. |

The resolved 2026-07 hardening findings (F1 to F14) and their evidence live in
`/home/sriram/code/nanai/notes/guided-companion-and-identity-hardening/`.

## Working in This Repository

- **cognitive-companion** is a dependent system in a sibling directory (`../cognitive-companion`). Its own CLAUDE.md is required reading before touching anything under `cognitive-companion/`.
- **scene-analysis-service** shares the Triton instance and the `triton-shared/` client library. Changes to `triton-shared/` affect both CTS and SAS.
- **Model binaries are not in git.** Run the export/download scripts and place outputs in `triton-models/<model>/1/`. See `triton-models/README.md`. Models run as FP32 ONNX; no quantization.
- **Triton inference code** in `app/inference/` delegates to `triton_shared.client` and `triton_shared.inference`. CTS-specific wrappers (`PersonDetector`, `ReidEmbedder`, `PoseEstimator`) remain in `app/inference/`; shared logic lives in `triton-shared/`.
- **Never implement a feature that depends on another in-flight PR.** The layering is load-bearing.
- **Validation gates** (section 0.31, "Validation Matrix", of `/home/sriram/code/nanai/notes/continuous-tracking/phase-0-design-review.md`) define binary pass/fail criteria for each subsystem. Any PR touching a subsystem must satisfy the relevant gates.
