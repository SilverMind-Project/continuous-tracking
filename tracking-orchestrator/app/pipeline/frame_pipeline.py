"""Frame processing pipeline orchestrator.

Wires together transport, inference, tracking, identity resolution,
trajectory writer, keyframe sampler, persistence, and event emission.
Per-frame business logic lives in ``app/pipeline/stages/``; this module
owns lifecycle, concurrency, and stage runner invocation.

The pipeline runs as a background task in the FastAPI lifespan.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from cts_contracts import is_device_free_source, source_id_for_sensor
from structlog import get_logger

from app.calibration.state import calibration_state
from app.domain import (
    FACE_EVIDENCE_POLICIES,
    AppearanceFeatureExtractor,
    CameraConfig,
    ExternalIdentityEvidenceSource,
    FaceEvidencePolicy,
    HouseholdPresenceSource,
    Identity,
    OverlapGroup,
    PositionTrackSource,
    WearableFixSource,
)
from app.inference.detector import PersonDetector
from app.inference.face_id_client import FaceIdentificationClient
from app.inference.pose import PoseEstimator
from app.observability import metrics as _metrics
from app.observability.metrics import DeviceFreeRoundOutcome
from app.pipeline.batcher import FrameBatcher
from app.pipeline.crops import FaceCropPadding
from app.pipeline.face_attribution import HeadRegionPolicy
from app.pipeline.frame_context import FrameContext
from app.pipeline.gallery_cache import GalleryCache
from app.pipeline.reid_policy import AdaptiveReidConfig, ReidNeedPolicy
from app.pipeline.stages import (
    AppearanceSampleRecorderStage,
    ClosePHStage,
    DetectionBackfillStage,
    DetectStage,
    DeviceFreePublishStage,
    FaceIdentityStage,
    FallDetectionConfig,
    FallDetectionStage,
    FetchStage,
    HeightEstimationConfig,
    HeightEstimationStage,
    ImageOnlyEvaluationStage,
    InferenceStage,
    KeyframeStage,
    PostureStage,
    PrivacyStage,
    ProvenancePersistStage,
    PublishStage,
    ReIDCandidateStage,
    RevisionsStage,
    SpatialProjectionStage,
    StageRunner,
    TrailsStage,
    TrajectoryStage,
    WearableAssociationPersistStage,
    WearableFaceAttestationStage,
    WorldTrackingStage,
    timed_phase,
)
from app.pipeline.stages._room_maps import (
    all_camera_room_ids,
    camera_room_name,
    room_polygon_snapshot,
)
from app.pipeline.types import (
    FaceIdCameraConfig,
    FrameImageFetcher,
    LiveConfigHolder,
    ReidEmbedderProtocol,
    RoomTransitionPublisherProtocol,
    TransitDetectorProtocol,
)
from app.sampling.keyframe_sampler import KeyframeSampler, SamplerConfig
from app.services.appearance_sample_recorder import (
    AppearanceSampleRecorder,
    AppearanceSampleRecorderConfig,
)
from app.services.camera_profile_map import CameraProfileMap
from app.services.camera_room_map import CameraRoomMap, RoomPolygonMap
from app.services.face_templates import FaceTemplateService
from app.services.identity_correction_service import IdentityCorrectionService
from app.services.identity_rewriter import IdentityRewriter, InMemoryIdentityRewriter
from app.services.image_only_evaluator import ImageOnlyEvaluationSink
from app.services.transit_zone_map import TransitZoneMap
from app.services.unknown_backfill import BackfillConfig, UnknownBackfillService
from app.services.wearable_face_attestation import WearableFaceAttestationService
from app.services.wearable_revocation import WearableTeachingRevocationService
from app.services.wearable_site_config_map import WearableSiteConfigMap
from app.storage.appearance import DailyAppearanceRepo, InMemoryDailyAppearanceRepo
from app.storage.appearance_samples import (
    AppearanceSampleRepository,
    InMemoryAppearanceSampleRepository,
)
from app.storage.base import (
    BboxAnnotationRepository,
    BehaviorBaselineRepository,
    CameraTopologyRepository,
    CoPresenceRepository,
    DementiaSignalRepository,
    GaitBoutRepository,
    GaitDailyRepository,
    GalleryRepository,
    IdentityDecisionRepositoryProtocol,
    InMemoryBboxAnnotationRepository,
    InMemoryBehaviorBaselineRepository,
    InMemoryDementiaSignalRepository,
    InMemoryGaitBoutRepository,
    InMemoryGaitDailyRepository,
    InMemoryGalleryRepository,
    InMemoryKeyframeRepository,
    InMemoryPHRepository,
    InMemorySettingsRepository,
    InMemoryTrajectoryRepository,
    InMemoryWorldObservationRepository,
    KeyframeRepository,
    PHRepositoryProtocol,
    SettingsRepository,
    TrajectoryRepository,
    WorldObservationRepositoryProtocol,
)
from app.storage.face_stats import (
    FaceObservationStatsRepository,
    InMemoryFaceObservationStatsRepository,
)
from app.storage.height_profiles import (
    IdentityHeightProfileRepository,
    InMemoryIdentityHeightProfileRepository,
    InMemoryPHHeightSampleRepository,
    PHHeightSampleRepository,
)
from app.storage.wearable_associations import (
    InMemoryWearableAssociationRepository,
    WearableAssociationRepository,
)
from app.storage.wearable_teaching_holds import WearableTeachingHoldRepository
from app.tracking.floor_projector import FloorProjector
from app.tracking.identity.candidate_eligibility import CandidatePolicy
from app.tracking.identity.closed_world_channel import ClosedWorldConfig
from app.tracking.identity.face_template_buffer import FaceTemplatePolicy
from app.tracking.identity.household_classifier import (
    HouseholdClassifierConfig,
    HouseholdClassifierEvaluator,
    SoliderFeatureExtractor,
)
from app.tracking.identity_resolver import IdentityResolver, ResolverConfig
from app.tracking.spatial_projection import SpatialProjectionService
from app.tracking.world.config import WorldTrackerConfig
from app.tracking.world.device_free import (
    anonymous_track_to_world_observation,
    evaluate_device_free_shadow,
)
from app.tracking.world.position_sensor_config import PositionSensorConfig
from app.tracking.world.tracker import WorldTracker
from app.tracking.world.wearable_config import WearableConfig
from app.trajectory.appearance_profile import AppearanceEvaluator, AppearanceSettings
from app.trajectory.dementia_signals import DementiaSignalWorker, SignalConfig
from app.trajectory.gait import GaitAggregator, GaitConfig, WalkingBoutSegmenter
from app.trajectory.motion_energy import MotionEnergyTracker
from app.trajectory.posture import GlobalPostureTracker
from app.trajectory.posture_strategy import PostureStrategy
from app.trajectory.trajectory_writer import TrajectoryWriter
from app.transport.ph_continuation_publisher import PHContinuationPublisher
from app.transport.redis_streams import FrameReady, RedisStreamsTransport, TransportConfig
from app.transport.revision_publisher import RevisionPublisher
from app.transport.scene_publisher import SceneSamplesPublisher
from app.transport.signal_publisher import SignalPublisher

# Frames older than this are replayed backlog, not live feeds.  They are
# XACK'd normally so the pending-entry list stays clean, but pipeline work
# (inference, tracking, DB writes) is skipped entirely.
_MAX_FRAME_AGE_S: float = 30.0

logger = get_logger(__name__)


def _group_frames_by_camera(frames: list[FrameReady]) -> dict[str, list[FrameReady]]:
    """Group frames by camera and sort each camera stream by frame_index."""
    grouped: dict[str, list[FrameReady]] = {}
    for frame in frames:
        grouped.setdefault(frame.camera_id, []).append(frame)
    for camera_frames in grouped.values():
        camera_frames.sort(key=lambda f: f.frame_index)
    return grouped


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FaceIdConfig:
    """Face identification client configuration."""

    url: str = ""
    cooldown_s: float = 5.0
    identification_point_cooldown_s: float = 1.0
    timeout_s: float = 2.0
    min_raw_similarity: float = 0.6
    enabled: bool = True
    camera_configs: dict[str, FaceIdCameraConfig] = field(default_factory=dict)
    # Expected versions for calibration compatibility gating on the CTS side.
    expected_recognizer_version: str = ""
    expected_preprocessing_version: str = ""
    expected_quality_version: str = "heuristic-v1"
    head_region: HeadRegionPolicy = field(default_factory=HeadRegionPolicy)
    crop_padding: FaceCropPadding = field(default_factory=FaceCropPadding)
    crop_jpeg_quality: int = 95
    # Which recognized faces become evidence; ``app/main.py`` passes the same value to the
    # resolver so emission and weighting cannot disagree.
    evidence_policy: FaceEvidencePolicy = "legacy"

    def __post_init__(self) -> None:
        if self.evidence_policy not in FACE_EVIDENCE_POLICIES:
            raise ValueError(
                f"face_id.evidence_policy must be one of {FACE_EVIDENCE_POLICIES}, "
                f"got {self.evidence_policy!r}"
            )


@dataclass
class PipelineDependencies:
    """All external dependencies for FrameProcessingPipeline.

    Every field is Optional. None means "use the InMemory default".
    In production, main.py passes Postgres implementations.
    In unit tests, fields are left None (InMemory) or replaced with controlled fakes.
    """

    detector: PersonDetector | None = None
    gallery_repo: GalleryRepository | None = None
    trajectory_repo: TrajectoryRepository | None = None
    keyframe_repo: KeyframeRepository | None = None
    signal_repo: DementiaSignalRepository | None = None
    settings_repo: SettingsRepository | None = None
    frame_fetcher: FrameImageFetcher | None = None
    reid_embedder: ReidEmbedderProtocol | None = None
    pose_estimator: PoseEstimator | None = None
    posture_strategy: PostureStrategy | None = None
    identity_rewriter: IdentityRewriter | None = None
    bbox_repo: BboxAnnotationRepository | None = None
    # World tracker repositories
    ph_repo: PHRepositoryProtocol | None = None
    obs_repo: WorldObservationRepositoryProtocol | None = None
    topology_repo: CameraTopologyRepository | None = None
    copresence_repo: CoPresenceRepository | None = None
    overlap_groups: list[OverlapGroup] | None = None
    baseline_repo: BehaviorBaselineRepository | None = None
    gait_bout_repo: GaitBoutRepository | None = None
    gait_daily_repo: GaitDailyRepository | None = None
    daily_appearance_repo: DailyAppearanceRepo | None = None
    face_stats_repo: FaceObservationStatsRepository | None = None
    identity_provenance_repo: IdentityDecisionRepositoryProtocol | None = None
    # Constructed early in main.py (publisher wired post-init via
    # IdentityCorrectionService.set_publisher) so UnknownBackfillService can
    # depend on it through ordinary constructor injection rather than a
    # post-init reach-in into an already-built stage.
    identity_correction_service: IdentityCorrectionService | None = None
    external_evidence: ExternalIdentityEvidenceSource | None = None
    wearable_fix_source: WearableFixSource | None = None
    wearable_association_repo: WearableAssociationRepository | None = None
    wearable_teaching_hold_repo: WearableTeachingHoldRepository | None = None
    wearable_revocation_service: WearableTeachingRevocationService | None = None
    # Wired only while the wearable channel runs (shadow or enabled); measurement only.
    image_only_evaluation: ImageOnlyEvaluationSink | None = None
    height_profile_repo: IdentityHeightProfileRepository | None = None
    height_sample_repo: PHHeightSampleRepository | None = None
    household_presence_source: HouseholdPresenceSource | None = None
    appearance_sample_repo: AppearanceSampleRepository | None = None
    household_classifier_evaluator: HouseholdClassifierEvaluator | None = None
    appearance_feature_extractor: AppearanceFeatureExtractor | None = None
    position_track_source: PositionTrackSource | None = None


# NOTE: Every field in PipelineConfig has a default value. These defaults are
# ONLY used in unit tests. In production, main.py explicitly sets every field
# from settings.yaml. The YAML file is the single source of truth for
# production values; dataclass defaults are a testing convenience.
@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the frame processing pipeline."""

    # --- Infrastructure ---
    transport: TransportConfig = field(default_factory=TransportConfig)
    max_concurrent_frames: int = 4
    shutdown_timeout: float = 5.0
    batch_window_s: float = 0.0
    max_batch_size: int = 4
    cross_camera_detector_batching: bool = True
    allow_skeleton: bool = False
    pose_enabled: bool = True

    # --- Tracking ---
    world_tracker: WorldTrackerConfig = field(default_factory=WorldTrackerConfig)
    wearable: WearableConfig = field(default_factory=WearableConfig)
    position_sensor: PositionSensorConfig = field(default_factory=PositionSensorConfig)
    closed_world: ClosedWorldConfig = field(default_factory=ClosedWorldConfig)
    household_classifier: HouseholdClassifierConfig = field(
        default_factory=HouseholdClassifierConfig
    )
    height_estimation: HeightEstimationConfig = field(default_factory=HeightEstimationConfig)

    # --- Identity resolution ---
    resolver: ResolverConfig = field(default_factory=ResolverConfig)
    known_identities: list[Identity] = field(default_factory=list)
    # Retroactive cross-table rewrite on identity revisions.
    # When True, the IdentityRewriter updates trajectory, dwell, and signal
    # rows so that history reflects the newly committed identity.
    identity_rewrite_on_face_commit: bool = True

    # --- Detection ---
    # Post-decode IoU suppression threshold. Detections whose bboxes overlap
    # an already-kept detection by more than this IoU are dropped before
    # the tracker sees them. Belt-and-braces since the ONNX model bakes NMS.
    detection_iou_dedup_threshold: float = 0.55

    # --- Face ID ---
    face_id: FaceIdConfig = field(default_factory=FaceIdConfig)
    # Per-PH face templates (settings face_templates.*); mode "off" builds nothing.
    face_templates: FaceTemplatePolicy = field(default_factory=FaceTemplatePolicy)

    # --- Keyframe sampling ---
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    min_keyframe_detection_confidence: float = 0.5
    # Maximum per-camera publish rate for tracking.events (UI live feed).
    # Inference runs every frame regardless.
    live_publish_max_hz: float = 3.0

    # --- Signals ---
    signals: SignalConfig = field(default_factory=SignalConfig)
    signals_enabled: bool = True
    signal_interval_s: int = 60

    # --- Fall detection fast path ---
    fall_detection: FallDetectionConfig = field(default_factory=FallDetectionConfig)

    # --- Adaptive ReID cadence ---
    adaptive_reid: AdaptiveReidConfig = field(default_factory=AdaptiveReidConfig)

    # --- Governed ReID gallery candidate creation  ---
    reid_candidates: CandidatePolicy = field(default_factory=CandidatePolicy)

    # --- Gait daily aggregation ---
    gait_aggregate_interval_s: int = 3600
    gait_min_daily_bouts: int = 3
    gait_min_daily_walking_s: float = 60.0

    # --- Daily appearance profile / same_clothes_suspected evaluator ---
    appearance: AppearanceSettings = field(default_factory=AppearanceSettings)


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------


class FrameProcessingPipeline:
    """End-to-end frame processing pipeline.

    Usage::

        config = PipelineConfig()
        pipeline = FrameProcessingPipeline(config)
        await pipeline.initialize(detector)
        await pipeline.start()
        # ... run until shutdown ...
        await pipeline.stop()
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        self._transport: RedisStreamsTransport | None = None
        self._detector: PersonDetector | None = None
        self._gallery_repo: GalleryRepository | None = None
        self._gallery_cache: GalleryCache | None = None
        self._settings_repo: SettingsRepository | None = None
        # Cameras whose FK row we've already ensured this process lifetime.
        self._seen_cameras: set[str] = set()
        self._identity_resolver: IdentityResolver | None = None
        self._revision_publisher: RevisionPublisher | None = None
        self._ph_continuation_publisher: PHContinuationPublisher | None = None
        self._identity_provenance_repo: IdentityDecisionRepositoryProtocol | None = None
        self._identity_correction_service: IdentityCorrectionService | None = None
        self._backfill_service: UnknownBackfillService | None = None
        # World tracker
        self._world_tracker: WorldTracker | None = None
        self._reid_policy: ReidNeedPolicy | None = None
        self._ph_repo: PHRepositoryProtocol | None = None
        self._obs_repo: WorldObservationRepositoryProtocol | None = None
        self._frame_fetcher: FrameImageFetcher | None = None
        self._reid_embedder: ReidEmbedderProtocol | None = None
        self._trajectory_writer: TrajectoryWriter | None = None
        self._keyframe_sampler: KeyframeSampler | None = None
        self._scene_publisher: SceneSamplesPublisher | None = None
        self._running = False
        self._tasks: list[asyncio.Task[None]] = []
        self._frame_tasks: set[asyncio.Task[None]] = set()
        self._frame_semaphore: asyncio.Semaphore | None = None
        self._camera_locks: dict[str, asyncio.Lock] = {}
        self._world_round_lock = asyncio.Lock()
        self._position_track_source: PositionTrackSource | None = None
        self._device_free_frame_seq = 0
        self._active_device_free_sources: set[str] = set()
        self._shadow_evaluated_through: dict[tuple[str, str], datetime] = {}
        # Track previously active PH ids for ClosePHStage.
        self._prev_active_ph_ids: set[str] = set()
        # Dementia signal worker
        self._signal_publisher: SignalPublisher | None = None
        self._signal_worker: DementiaSignalWorker | None = None
        self._signal_repo: DementiaSignalRepository | None = None
        self._stop_event = asyncio.Event()
        # Face identification (via person-identification-service)
        self._face_id_client: FaceIdentificationClient | None = None
        # Offers faces of wearable-attested PHs to person-id; built with the face client.
        self._face_attestation: WearableFaceAttestationService | None = None
        self._face_templates: FaceTemplateService | None = None
        # Per-tracklet face ID cooldown.  Each tracklet independently throttled
        # so a newly-appeared person gets an immediate call even when another
        # person in the same camera was recently identified.
        self._last_face_id_by_tracklet: dict[str, datetime] = {}
        # Floor projection (homography-based, hot-reloaded from calibration state).
        self._floor_projector: FloorProjector | None = None
        # Pose estimation (RTMPose) + motion energy tracking.
        self._pose_estimator: PoseEstimator | None = None
        self._motion_energy_tracker: MotionEnergyTracker | None = None
        self._posture_tracker: GlobalPostureTracker | None = None
        self._posture_strategy: PostureStrategy | None = None
        self._spatial_projection: SpatialProjectionService | None = None
        # Phase 1: cross-table identity rewriter (orchestrator side).
        self._identity_rewriter: IdentityRewriter | None = None
        # Bbox annotation repository for per-keyframe bbox persistence.
        self._bbox_repo: BboxAnnotationRepository | None = None
        # Phase 7: per-PH trail deque (last 12 normalised foot-points).
        _trail_maxlen = 12
        self._trail_by_ph: dict[str, deque[tuple[float, float]]] = {}
        self._TRAIL_MAXLEN = _trail_maxlen
        # Frame batcher (optional; None when batch_window_s=0).
        self._batcher: FrameBatcher | None = None
        self._fall_detection_stage: FallDetectionStage | None = None
        self._gait_segmenter: WalkingBoutSegmenter | None = None
        self._gait_bout_repo: GaitBoutRepository | None = None
        self._gait_daily_repo: GaitDailyRepository | None = None
        self._gait_aggregator: GaitAggregator | None = None
        self._daily_appearance_repo: DailyAppearanceRepo | None = None
        self._face_stats_repo: FaceObservationStatsRepository | None = None
        self._appearance_evaluator: AppearanceEvaluator | None = None
        self._stage_runner: StageRunner | None = None
        self._io_runner: StageRunner | None = None
        self._post_detect_runner: StageRunner | None = None
        self._pre_world_runner: StageRunner | None = None
        self._post_world_runner: StageRunner | None = None
        self._device_free_post_world_runner: StageRunner | None = None
        self._device_free_per_sensor_runner: StageRunner | None = None
        self._default_stage_runner: StageRunner | None = None
        self._default_post_detect_runner: StageRunner | None = None
        self._world_tracking_stage: WorldTrackingStage | None = None
        self._fetch_stage: FetchStage | None = None
        self._detect_stage: DetectStage | None = None
        self._provenance_persist_stage: ProvenancePersistStage | None = None
        self._live_config = LiveConfigHolder(
            camera_room_map=CameraRoomMap(),
            room_polygon_map=RoomPolygonMap(),
            camera_profile_map=CameraProfileMap(),
        )
        self._warned_stream_size_mismatch: set[tuple[str, int, int]] = set()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def revision_publisher(self) -> RevisionPublisher | None:
        """Public accessor for the revision publisher."""
        return self._revision_publisher

    async def initialize(self, deps: PipelineDependencies | None = None) -> None:
        """Initialize all pipeline components.

        Args:
            deps: External dependencies. None means use all InMemory defaults.
        """
        deps = deps or PipelineDependencies()

        # Transport
        self._transport = RedisStreamsTransport(self._config.transport)
        await self._transport.connect()

        # Repositories — use in-memory defaults for skeleton/test mode.
        # In production, concrete Postgres implementations are injected.
        gallery = deps.gallery_repo or InMemoryGalleryRepository()
        self._gallery_repo = gallery
        self._gallery_cache = GalleryCache(gallery)
        self._settings_repo = deps.settings_repo or InMemorySettingsRepository()
        self._seen_cameras = set()
        self._position_track_source = deps.position_track_source
        self._active_device_free_sources = set()
        self._shadow_evaluated_through = {}

        # Detector
        self._detector = deps.detector
        self._frame_fetcher = deps.frame_fetcher
        self._reid_embedder = deps.reid_embedder

        # Pose estimation
        self._pose_estimator = deps.pose_estimator
        self._posture_strategy = deps.posture_strategy
        self._motion_energy_tracker = (
            MotionEnergyTracker() if deps.pose_estimator is not None else None
        )
        self._posture_tracker = GlobalPostureTracker(required_consecutive=2)

        # Identity rewriter (orchestrator side)
        self._identity_rewriter = deps.identity_rewriter or InMemoryIdentityRewriter()

        # Bbox annotation repository
        self._bbox_repo = deps.bbox_repo or InMemoryBboxAnnotationRepository()  # type: ignore[assignment]

        # World-coordinate person tracker (replaces per-camera + cross-camera).
        self._ph_repo = deps.ph_repo or InMemoryPHRepository()
        self._obs_repo = deps.obs_repo or InMemoryWorldObservationRepository()
        self._identity_provenance_repo = deps.identity_provenance_repo
        self._identity_correction_service = deps.identity_correction_service

        # ---- Identity resolution ----
        self._floor_projector = FloorProjector(calibration_state)
        self._spatial_projection = SpatialProjectionService(calibration_state)

        self._height_profile_repo = (
            deps.height_profile_repo or InMemoryIdentityHeightProfileRepository()
        )
        self._height_sample_repo = deps.height_sample_repo or InMemoryPHHeightSampleRepository()

        self._identity_resolver = IdentityResolver(
            gallery_repo=gallery,
            identities=self._config.known_identities,
            config=self._config.resolver,
            gallery_cache=self._gallery_cache,
            wearable_config=self._config.wearable,
            height_profile_repo=self._height_profile_repo,
            closed_world_config=self._config.closed_world,
            household_presence_source=deps.household_presence_source if deps else None,
            household_classifier_config=self._config.household_classifier,
            household_classifier_evaluator=(deps.household_classifier_evaluator if deps else None),
        )

        self._revision_publisher = RevisionPublisher(
            redis_url=self._config.transport.redis_url,
            stream=self._config.transport.revisions_stream,
        )
        await self._revision_publisher.connect()

        # Unknown-segment backfill. Requires the
        # identity-correction service (ranges/jobs/acks) and the identity
        # decision repository (to find prior conflicting decisions); both are
        # optional in dev/test wiring, so the backfill service is only built
        # when both are present. Config keys live on ResolverConfig.
        if (
            self._identity_correction_service is not None
            and self._identity_provenance_repo is not None
        ):
            resolver_cfg = self._config.resolver
            self._backfill_service = UnknownBackfillService(
                ph_repo=self._ph_repo,
                identity_decision_repo=self._identity_provenance_repo,
                correction_service=self._identity_correction_service,
                identity_rewriter=self._identity_rewriter,
                revision_publisher=self._revision_publisher,
                config=BackfillConfig(
                    enabled=resolver_cfg.enable_unknown_backfill,
                    shadow=resolver_cfg.backfill_shadow,
                    max_range_s=resolver_cfg.backfill_max_range_s,
                    wearable_enabled=resolver_cfg.enable_wearable_backfill,
                ),
                teaching_holds=deps.wearable_teaching_hold_repo if deps else None,
            )

        self._ph_continuation_publisher = PHContinuationPublisher(
            redis_url=self._config.transport.redis_url,
        )
        await self._ph_continuation_publisher.connect()

        feature_extractor: AppearanceFeatureExtractor | None = (
            deps.appearance_feature_extractor
            if deps and deps.appearance_feature_extractor is not None
            else (
                SoliderFeatureExtractor(
                    feature_version=self._config.reid_candidates.model_version or "reid-solider"
                )
                if self._config.household_classifier.mode != "off"
                else None
            )
        )
        self._world_tracker = WorldTracker(
            ph_repo=self._ph_repo,
            obs_repo=self._obs_repo,
            config=self._config.world_tracker,
            continuation_publisher=self._ph_continuation_publisher,
            identity_resolver=self._identity_resolver,
            gallery_repo=self._gallery_repo,
            topology_repo=deps.topology_repo if deps else None,
            copresence_repo=deps.copresence_repo if deps else None,
            overlap_groups=deps.overlap_groups if deps else None,
            wearable_config=self._config.wearable,
            closed_world_config=self._config.closed_world,
            appearance_feature_extractor=feature_extractor,
        )

        # ---- Trajectory writer + keyframe sampler ----
        # Use a single in-memory fallback so the signal worker can read
        # trajectories written by the writer.
        _traj_repo = deps.trajectory_repo or InMemoryTrajectoryRepository()
        self._trajectory_writer = TrajectoryWriter(repo=_traj_repo)

        # Reconcile dwells left open by a previous lifecycle: writer dwell state
        # is in-memory, so a restart strands every then-open dwell with
        # exited_at NULL — which the stillness detector reads as immobility.
        try:
            closed = await self._trajectory_writer.reconcile_open_dwells(
                closed_at=datetime.now(UTC)
            )
            if closed:
                logger.info("Reconciled dangling open dwells at startup", count=closed)
        except Exception:  # startup reconciliation must not block boot
            logger.warning("dwell_reconciliation_failed", exc_info=True)

        # Gait bout segmenter, daily aggregator, and their repositories.
        # Segmenter adds only arithmetic + one insert per bout (no behavioural risk).
        # Aggregator runs inside _signal_loop at gait.aggregate_interval_s cadence
        # so no additional asyncio task is created.
        self._gait_bout_repo = deps.gait_bout_repo or InMemoryGaitBoutRepository()
        self._gait_daily_repo = deps.gait_daily_repo or InMemoryGaitDailyRepository()
        gait_cfg = GaitConfig(
            tz_name=self._config.signals.tz_name,
            aggregate_interval_s=self._config.gait_aggregate_interval_s,
            min_daily_bouts=self._config.gait_min_daily_bouts,
            min_daily_walking_s=self._config.gait_min_daily_walking_s,
        )
        self._gait_segmenter = WalkingBoutSegmenter(gait_cfg)
        self._gait_aggregator = GaitAggregator(
            bout_repo=self._gait_bout_repo,
            daily_repo=self._gait_daily_repo,
            config=gait_cfg,
        )

        keyframe_repo = deps.keyframe_repo or InMemoryKeyframeRepository(bbox_repo=self._bbox_repo)
        self._keyframe_sampler = KeyframeSampler(
            repo=keyframe_repo,
            config=self._config.sampler,
        )

        # Daily appearance profile evaluator (same_clothes_suspected, DL-M07).
        # Runs inside _signal_loop alongside the gait aggregator: no additional
        # asyncio task, and its own once-per-identity-per-day gate makes a
        # separate due()-style wrapper unnecessary (see AppearanceEvaluator's
        # docstring).
        self._daily_appearance_repo = deps.daily_appearance_repo or InMemoryDailyAppearanceRepo()
        self._face_stats_repo = deps.face_stats_repo or InMemoryFaceObservationStatsRepository()
        self._appearance_evaluator = AppearanceEvaluator(
            ph_repo=self._ph_repo,
            profile_repo=self._daily_appearance_repo,
            gallery_repo=self._gallery_repo,
            keyframe_repo=keyframe_repo,
            cfg=self._config.appearance,
        )

        self._scene_publisher = SceneSamplesPublisher(
            redis_url=self._config.transport.redis_url,
            stream=self._config.transport.scene_samples_stream,
        )
        await self._scene_publisher.connect()

        # Signal worker — computes dementia signals from trajectory/dwell data.
        self._signal_repo = deps.signal_repo or InMemoryDementiaSignalRepository()
        if self._config.signals_enabled:
            self._signal_publisher = SignalPublisher(
                redis_url=self._config.transport.redis_url,
                stream=self._config.transport.signals_stream,
            )
            await self._signal_publisher.connect()
            # Build a baseline repository from the same trajectory source.
            baseline_repo: BehaviorBaselineRepository = (
                deps.baseline_repo or InMemoryBehaviorBaselineRepository()
            )
            self._signal_worker = DementiaSignalWorker(
                trajectory_repo=_traj_repo,
                signal_repo=self._signal_repo,
                cfg=self._config.signals,
                baseline_repo=baseline_repo,
                gait_daily_repo=deps.gait_daily_repo,
            )

        # Frame batcher — buffer frames for parallel cross-camera processing.
        if self._config.batch_window_s > 0:
            self._batcher = FrameBatcher(
                batch_window_s=self._config.batch_window_s,
                max_batch_size=self._config.max_batch_size,
                handler=self._handle_batch,
                batch_handler=(
                    self._handle_cross_camera_batch
                    if self._config.cross_camera_detector_batching and self._detector is not None
                    else None
                ),
            )
            logger.info(
                "Frame batcher enabled",
                batch_window_s=self._config.batch_window_s,
                max_batch_size=self._config.max_batch_size,
                cross_camera_detector_batching=self._config.cross_camera_detector_batching,
            )

        # Face identification client — calls person-identification-service.
        if self._config.face_id.enabled and self._config.face_id.url:
            self._face_id_client = FaceIdentificationClient(
                base_url=self._config.face_id.url,
                timeout_s=self._config.face_id.timeout_s,
                jpeg_quality=self._config.face_id.crop_jpeg_quality,
            )
            await self._face_id_client.connect()
            if self._config.face_templates.mode != "off":
                self._face_templates = FaceTemplateService(
                    self._config.face_templates,
                    self._face_id_client,
                    expected_quality_version=self._config.face_id.expected_quality_version,
                )
            if (
                self._config.wearable.mode != "off"
                and self._config.wearable.face_attestation == "enabled"
            ):
                self._face_attestation = WearableFaceAttestationService(
                    self._face_id_client,
                    teaching_holds=deps.wearable_teaching_hold_repo if deps else None,
                )

        # ---- Build the stage runner (order matters) ----
        fetch_stage = FetchStage(
            frame_fetcher=self._frame_fetcher,
            on_stream_size=self._record_observed_stream_size,
        )
        wt_cfg = self._config.world_tracker
        _high_threshold = (
            getattr(self._detector, "conf_threshold", 0.7) if self._detector is not None else 0.7
        )
        detect_stage = DetectStage(
            detector=self._detector,  # type: ignore[arg-type]
            iou_dedup_threshold=self._config.detection_iou_dedup_threshold,
            enable_low_confidence_recovery=wt_cfg.enable_low_confidence_recovery,
            low_confidence_floor=wt_cfg.low_confidence_floor,
            high_threshold=_high_threshold,
            measure_low_confidence_band=wt_cfg.measure_low_confidence_band,
        )
        world_tracking_stage = WorldTrackingStage(
            tracker=self._world_tracker,
            live_config=self._live_config,
            config=self._config.world_tracker,
            external_evidence=deps.external_evidence,
            floor_projector=self._floor_projector,
            cc_assertion_mode=self._config.resolver.cc_assertion_mode,
            room_match_confidence_scale=self._config.resolver.room_match_confidence_scale,
            cc_assertion_default_quality=self._config.resolver.cc_assertion_default_quality,
            cc_assertion_default_yaw_deg=self._config.resolver.cc_assertion_default_yaw_deg,
            face_templates=self._face_templates,
            wearable_fix_source=deps.wearable_fix_source,
            wearable_fix_window_s=max(
                self._config.wearable.window_s, self._config.wearable.max_fix_age_s
            ),
            height_sample_repo=self._height_sample_repo,
        )

        # Named stage groups — replace fragile integer slices so adding
        # or reordering a stage cannot silently corrupt batched paths.
        io_stages = [fetch_stage, detect_stage]

        # Build adaptive ReID policy when enabled or in shadow mode.
        _reid_policy: ReidNeedPolicy | None = None
        if (
            self._config.adaptive_reid.enabled or self._config.adaptive_reid.shadow
        ) and self._reid_embedder is not None:
            _reid_policy = ReidNeedPolicy(
                config=self._config.adaptive_reid,
                prior_maintenance_max_age_s=self._config.resolver.prior_maintenance_max_age_s,
                overlap_group_cameras=frozenset(
                    cid for group in (deps.overlap_groups or []) for cid in group.camera_ids
                ),
            )
        self._reid_policy = _reid_policy

        height_estimation_stage = HeightEstimationStage(
            calibration_state=calibration_state,
            camera_profiles_getter=lambda: self._live_config.camera_profile_map,
            config=self._config.height_estimation,
        )
        self._height_estimation_stage = height_estimation_stage

        pre_world_stages = [
            PrivacyStage(),
            SpatialProjectionStage(projection_service=self._spatial_projection),
            InferenceStage(
                reid_embedder=self._reid_embedder,
                pose_estimator=self._pose_estimator,
                pose_enabled=self._config.pose_enabled,
                reid_policy=_reid_policy,
                world_tracker=self._world_tracker,
            ),
            height_estimation_stage,
            FaceIdentityStage(
                face_stats_repo=self._face_stats_repo,
                face_id_client=self._face_id_client,
                gallery_repo=self._gallery_repo,
                face_id_cooldown_s=self._config.face_id.cooldown_s,
                identification_point_cooldown_s=self._config.face_id.identification_point_cooldown_s,
                face_id_min_raw_similarity=self._config.face_id.min_raw_similarity,
                evidence_policy=self._config.face_id.evidence_policy,
                collect_template_faces=self._face_templates is not None,
                face_id_camera_configs=self._config.face_id.camera_configs,
                live_config=self._live_config,
                last_face_id_by_tracklet=self._last_face_id_by_tracklet,
                expected_recognizer_version=self._config.face_id.expected_recognizer_version,
                expected_preprocessing_version=self._config.face_id.expected_preprocessing_version,
                expected_quality_version=self._config.face_id.expected_quality_version,
                head_region_policy=self._config.face_id.head_region,
                crop_padding=self._config.face_id.crop_padding,
            ),
        ]

        # Build fall detection stage when enabled; None otherwise.
        if (
            self._config.fall_detection.enabled
            and self._signal_repo is not None
            and self._signal_publisher is not None
        ):
            _fd_repo = self._signal_repo
            _fd_pub = self._signal_publisher
            self._fall_detection_stage = FallDetectionStage(
                config=self._config.fall_detection,
                signal_repo=_fd_repo,
                signal_publisher=_fd_pub,
                motion_energy_tracker=self._motion_energy_tracker,
            )

        if self._identity_provenance_repo is not None:
            self._provenance_persist_stage = ProvenancePersistStage(
                identity_provenance_repo=self._identity_provenance_repo
            )

        wearable_persist_stage: WearableAssociationPersistStage | None = None
        if self._config.wearable.mode != "off" or deps.wearable_association_repo is not None:
            wearable_repo = (
                deps.wearable_association_repo or InMemoryWearableAssociationRepository()
            )
            wearable_persist_stage = WearableAssociationPersistStage(
                repo=wearable_repo,
                revocation_service=deps.wearable_revocation_service if deps else None,
                auto_on_swap=self._config.wearable.revocation_auto_on_swap,
                swap_conflict_window_s=self._config.wearable.swap_conflict_window_s,
            )
        image_only_stage = (
            ImageOnlyEvaluationStage(deps.image_only_evaluation)
            if deps.image_only_evaluation is not None
            else None
        )
        appearance_sample_stage: AppearanceSampleRecorderStage | None = None
        if self._config.household_classifier.capture_enabled:
            sample_repo = deps.appearance_sample_repo or InMemoryAppearanceSampleRepository()
            hc_cfg = self._config.household_classifier
            recorder = AppearanceSampleRecorder(
                repo=sample_repo,
                config=AppearanceSampleRecorderConfig(
                    enabled=True,
                    feature_version=self._config.reid_candidates.model_version or "reid-solider",
                    tz_name=self._config.signals.tz_name,
                    min_quality=hc_cfg.min_quality,
                    dedup_window_s=hc_cfg.dedup_window_s,
                    max_negatives_per_day=hc_cfg.max_negatives_per_day,
                ),
                teaching_holds=deps.wearable_teaching_hold_repo if deps else None,
            )
            appearance_sample_stage = AppearanceSampleRecorderStage(recorder)

        close_ph_stage = ClosePHStage(
            trajectory_writer=self._trajectory_writer,
            motion_energy_tracker=self._motion_energy_tracker,
            posture_tracker=self._posture_tracker,
            prev_active_ph_ids=self._prev_active_ph_ids,
            fall_detection_stage=self._fall_detection_stage,
            gait_segmenter=self._gait_segmenter,
            gait_bout_repo=self._gait_bout_repo,
        )
        trajectory_stage = TrajectoryStage(
            trajectory_writer=self._trajectory_writer,
            floor_projector=self._floor_projector,
            motion_energy_tracker=self._motion_energy_tracker,
            posture_tracker=self._posture_tracker,
            gait_segmenter=self._gait_segmenter,
            gait_bout_repo=self._gait_bout_repo,
        )
        revisions_stage = RevisionsStage(
            revision_publisher=self._revision_publisher,
            identity_rewriter=self._identity_rewriter,
            bbox_repo=self._bbox_repo,
            identity_rewrite_on_face_commit=self._config.identity_rewrite_on_face_commit,
            backfill_service=self._backfill_service,
        )

        post_world_stages = [
            DetectionBackfillStage(),
            close_ph_stage,
            PostureStage(
                live_config=self._live_config,
                posture_strategy=self._posture_strategy,
            ),
            *([self._fall_detection_stage] if self._fall_detection_stage is not None else []),
            trajectory_stage,
            KeyframeStage(
                keyframe_sampler=self._keyframe_sampler,
                scene_publisher=self._scene_publisher,
                min_keyframe_detection_confidence=self._config.min_keyframe_detection_confidence,
            ),
            revisions_stage,
            TrailsStage(
                trail_by_tracklet=self._trail_by_ph,
                trail_maxlen=self._TRAIL_MAXLEN,
            ),
            *(
                [self._provenance_persist_stage]
                if self._provenance_persist_stage is not None
                else []
            ),
            *([wearable_persist_stage] if wearable_persist_stage is not None else []),
            *([image_only_stage] if image_only_stage is not None else []),
            *(
                [WearableFaceAttestationStage(self._face_attestation)]
                if self._face_attestation is not None
                else []
            ),
            *([appearance_sample_stage] if appearance_sample_stage is not None else []),
            # crop_storage: FrameImageFetcher only declares fetch_rgb, but the
            # concrete MinioFrameFetcher main.py injects also has put_bytes/delete_object
            # (CropStorageProtocol) -- same cross-protocol looseness as detect_stage above.
            ReIDCandidateStage(
                gallery_repo=self._gallery_repo,
                crop_storage=self._frame_fetcher,  # type: ignore[arg-type]
                policy=self._config.reid_candidates,
                teaching_holds=deps.wearable_teaching_hold_repo if deps else None,
            ),
            PublishStage(
                transport=self._transport,
                live_config=self._live_config,
                live_publish_max_hz=self._config.live_publish_max_hz,
            ),
        ]

        device_free_publish_stage = DeviceFreePublishStage(
            transport=self._transport,
            live_config=self._live_config,
        )
        device_free_post_world_stages = [
            close_ph_stage,
            trajectory_stage,
            revisions_stage,
            *(
                [self._provenance_persist_stage]
                if self._provenance_persist_stage is not None
                else []
            ),
            *([wearable_persist_stage] if wearable_persist_stage is not None else []),
            *([image_only_stage] if image_only_stage is not None else []),
            device_free_publish_stage,
        ]
        device_free_per_sensor_stages = [
            trajectory_stage,
            device_free_publish_stage,
        ]

        stages = io_stages + pre_world_stages + [world_tracking_stage] + post_world_stages

        self._fetch_stage = fetch_stage
        self._detect_stage = detect_stage
        self._world_tracking_stage = world_tracking_stage
        self._io_runner = StageRunner(io_stages)
        self._stage_runner = StageRunner(stages)
        self._post_detect_runner = StageRunner(
            [*pre_world_stages, world_tracking_stage, *post_world_stages]
        )
        self._pre_world_runner = StageRunner(pre_world_stages)
        self._post_world_runner = StageRunner(post_world_stages)
        self._device_free_post_world_runner = StageRunner(device_free_post_world_stages)
        self._device_free_per_sensor_runner = StageRunner(device_free_per_sensor_stages)
        self._default_stage_runner = self._stage_runner
        self._default_post_detect_runner = self._post_detect_runner

        logger.info(
            "Pipeline initialized",
            detector=bool(deps.detector),
            signal_worker=bool(self._signal_worker),
            face_id=bool(self._face_id_client),
            pose=bool(self._pose_estimator),
        )

        if self._detector is None:
            if not self._config.allow_skeleton:
                raise RuntimeError(
                    "Detector not configured and pipeline.allow_skeleton is False. "
                    "Set pipeline.allow_skeleton=true in settings.yaml for skeleton-only tests."
                )
            logger.warning(
                "Detector not configured; running in SKELETON mode — no bboxes will be produced. "
                "Set TRITON_GRPC_URL to enable person detection."
            )

    async def start(self) -> None:
        """Start the pipeline background tasks."""
        if self._running:
            return

        self._stop_event.clear()
        self._running = True
        self._tasks = [
            asyncio.create_task(self._consume_loop()),
            asyncio.create_task(self._stream_metrics_loop()),
        ]
        if self._signal_worker is not None:
            self._tasks.append(asyncio.create_task(self._signal_loop()))
        if self._config.position_sensor.mode != "off" and self._position_track_source is not None:
            self._tasks.append(asyncio.create_task(self._device_free_round_loop()))
        self._frame_semaphore = asyncio.Semaphore(max(1, self._config.max_concurrent_frames))
        logger.info("Pipeline started")

    @property
    def face_attestation(self) -> WearableFaceAttestationService | None:
        """Pending wearable face attestations; None unless enabled and face ID is on."""
        return self._face_attestation

    @property
    def face_templates(self) -> FaceTemplateService | None:
        """The per-PH face template service, or None while face templates are off."""
        return self._face_templates

    async def stop(self) -> None:
        """Stop the pipeline and wait for tasks to complete."""
        self._running = False
        self._stop_event.set()

        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

        if self._frame_tasks:
            await asyncio.gather(*self._frame_tasks, return_exceptions=True)
            self._frame_tasks.clear()

        if self._provenance_persist_stage is not None:
            await self._provenance_persist_stage.aclose()

        # Close all open dwells in the trajectory writer to prevent unbounded
        # per-track state from accumulating across restarts.
        if self._trajectory_writer:
            await self._trajectory_writer.close_all(closed_at=datetime.now(UTC))

        if self._transport:
            await self._transport.disconnect()

        if self._scene_publisher:
            await self._scene_publisher.disconnect()

        if self._signal_publisher:
            await self._signal_publisher.disconnect()

        if self._revision_publisher:
            await self._revision_publisher.disconnect()

        if self._ph_continuation_publisher:
            await self._ph_continuation_publisher.disconnect()

        if self._face_templates is not None:
            await self._face_templates.stop()

        if self._face_id_client:
            await self._face_id_client.disconnect()

        if self._batcher:
            await self._batcher.close()

        self._tasks.clear()
        logger.info("Pipeline stopped")

    async def _consume_loop(self) -> None:
        """Main consumption loop: read FrameReady, process, publish."""
        if self._transport is None:
            logger.error("Cannot start consume loop: transport not initialized")
            return

        logger.info("Consume loop started")

        while self._running:
            try:
                # Read a batch and process frames concurrently. Per-camera
                # locks preserve tracker ordering for each camera.
                async for frame in self._transport.consume_frames(
                    count=max(1, self._config.max_concurrent_frames)
                ):
                    if not self._running:
                        break
                    task = asyncio.create_task(self._handle_frame(frame))
                    self._frame_tasks.add(task)
                    task.add_done_callback(self._frame_tasks.discard)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Consume loop error, retrying in 1s")
                await asyncio.sleep(1)

        logger.info("Consume loop stopped")

    async def _signal_loop(self) -> None:
        """Periodic dementia signal computation, gait aggregation, and appearance loop.

        One scheduler loop drives three jobs:
          1. DementiaSignalWorker.run_once() — every signal_interval_s (default 60 s)
          2. GaitAggregator.run_once()        — every gait.aggregate_interval_s (default 3600 s)
          3. AppearanceEvaluator.run_once()   — once per identity per local day, at or
             after hygiene.same_clothes.evaluate_local_hour

        The GaitAggregator tracks its own last-run timestamp internally via
        GaitAggregator.due(); AppearanceEvaluator tracks its own per-identity
        last-evaluated-day and self-gates on the hour internally. No second
        asyncio task is needed for either.
        """
        assert self._signal_worker is not None
        assert self._signal_publisher is not None

        logger.info(
            "Signal loop started",
            interval_s=self._config.signal_interval_s,
        )

        first_run = True
        while not self._stop_event.is_set():
            try:
                if not first_run:
                    await asyncio.sleep(self._config.signal_interval_s)
                else:
                    first_run = False
                if self._stop_event.is_set():
                    break
                now = datetime.now(UTC)
                signals = await self._signal_worker.run_once(now=now)
                if self._appearance_evaluator is not None:
                    signals = signals + await self._appearance_evaluator.run_once(now=now)
                if signals:
                    await self._signal_publisher.publish_batch(signals)
                if self._gait_aggregator is not None and self._gait_aggregator.due(now):
                    await self._gait_aggregator.run_once(now=now)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Signal loop error, will retry on next cycle")

        logger.info("Signal loop stopped")

    async def _device_free_round_loop(self) -> None:
        """Periodic world-tracker rounds driven by device-free position sensors."""
        interval_s = self._config.position_sensor.round_interval_s
        logger.info(
            "Device-free round loop started",
            mode=self._config.position_sensor.mode,
            interval_s=interval_s,
        )
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval_s)
                break
            except TimeoutError:
                pass
            if self._stop_event.is_set():
                break
            try:
                await self.run_device_free_round_once()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Device-free round error, will retry on next cycle")
        logger.info("Device-free round loop stopped")

    async def run_device_free_round_once(self, *, now: datetime | None = None) -> int:
        """Execute one device-free position-sensor round (or shadow evaluation).

        Returns the number of position-sensor observations pulled in this tick.
        """
        cfg = self._config.position_sensor
        if cfg.mode == "off" or self._position_track_source is None:
            return 0
        # The round runs on the wall clock delayed by round_lag_s, so a radar sample never
        # overtakes camera frames captured at the same instant that are still in flight.
        round_now = (now or datetime.now(UTC)) - timedelta(seconds=cfg.round_lag_s)
        latest_at = round_now if cfg.round_lag_s > 0.0 else None

        if cfg.mode == "shadow":
            peeked = self._position_track_source.peek_round_tracks(
                now=round_now,
                max_age_s=cfg.round_max_track_age_s,
                min_track_age_s=cfg.min_track_age_s,
                latest_at=latest_at,
            )
            fresh = [
                track
                for track in peeked
                if (
                    track.track_key not in self._shadow_evaluated_through
                    or track.measured_at > self._shadow_evaluated_through[track.track_key]
                )
            ]
            if not fresh:
                return 0
            for track in fresh:
                self._shadow_evaluated_through[track.track_key] = track.measured_at
            cutoff = round_now - timedelta(seconds=cfg.buffer_max_age_s)
            stale_keys = [k for k, ts in self._shadow_evaluated_through.items() if ts < cutoff]
            for k in stale_keys:
                del self._shadow_evaluated_through[k]

            observations = [anonymous_track_to_world_observation(track) for track in fresh]
            open_phs = self._world_tracker.last_open_phs if self._world_tracker is not None else []
            room_ids_by_camera = await all_camera_room_ids(self._live_config.camera_room_map)
            room_polygons, _ = await room_polygon_snapshot(self._live_config.room_polygon_map)
            site_cfg = self._live_config.wearable_site_config_map.get_sync()
            for sensor in site_cfg.position_sensors:
                if sensor.room_id is not None:
                    room_ids_by_camera[source_id_for_sensor(sensor.sensor_id)] = sensor.room_id
            outcomes = evaluate_device_free_shadow(
                observations,
                open_phs,
                now=round_now,
                cfg=self._config.world_tracker,
                room_polygons=room_polygons,
                camera_room_ids=room_ids_by_camera,
            )
            for outcome in outcomes:
                _metrics.metrics.cts_device_free_shadow_total.labels(outcome=outcome).inc()
            return len(observations)

        if self._world_tracking_stage is None or self._device_free_post_world_runner is None:
            return 0

        tracks = self._position_track_source.take_round_tracks(
            now=round_now,
            max_age_s=cfg.round_max_track_age_s,
            min_track_age_s=cfg.min_track_age_s,
            latest_at=latest_at,
        )
        self._device_free_frame_seq += 1
        seq = self._device_free_frame_seq
        observations = [
            anonymous_track_to_world_observation(track, frame_index=seq) for track in tracks
        ]
        source_ids = sorted(
            {obs.camera_id for obs in observations} | self._active_device_free_sources
        )
        if not source_ids:
            return 0

        capture_ns = int(round_now.timestamp() * 1e9)
        contexts = [
            FrameContext(
                frame=FrameReady(
                    camera_id=src_id,
                    frame_index=seq,
                    minio_key="",
                    capture_time_unix_ns=capture_ns,
                ),
                event_time=round_now,
                capture_time=round_now,
            )
            for src_id in source_ids
        ]

        per_sensor_runner = (
            self._device_free_per_sensor_runner or self._device_free_post_world_runner
        )
        try:
            async with self._world_round_lock:
                self._begin_tracker_round()
                await self._world_tracking_stage.run_device_free_round(
                    contexts, observations, now=round_now
                )
                await self._device_free_post_world_runner.run(contexts[0])
                for ctx in contexts[1:]:
                    await per_sensor_runner.run(ctx)
        except Exception:
            _metrics.metrics.cts_device_free_rounds_total.labels(
                outcome=DeviceFreeRoundOutcome.FAILED
            ).inc()
            raise

        active_ids = contexts[0].active_ph_ids
        if not active_ids:
            self._active_device_free_sources.clear()
        else:
            df_snap_sources = {
                snap.camera_id
                for snap in contexts[0].world_snapshots
                if snap.ph_id in active_ids and is_device_free_source(snap.camera_id)
            }
            self._active_device_free_sources = df_snap_sources | {
                obs.camera_id for obs in observations
            }

        _metrics.metrics.cts_device_free_rounds_total.labels(
            outcome=DeviceFreeRoundOutcome.COMPLETED
        ).inc()
        return len(observations)

    async def _sample_stream_backlog_once(self) -> None:
        """Read pending and lag from Redis Streams and update Prometheus gauges."""
        if self._transport is None:
            return
        pending, lag = await self._transport.pending_count()
        _metrics.metrics.frames_stream_pending.set(pending)
        _metrics.metrics.frames_stream_lag.set(lag)

    async def _stream_metrics_loop(self) -> None:
        """Sample consumer-group pending and lag counts every 15 seconds."""
        while not self._stop_event.is_set():
            try:
                await self._sample_stream_backlog_once()
            except asyncio.CancelledError:
                break
            except (OSError, RuntimeError, ValueError, TypeError):
                logger.debug("Stream backlog sample failed", exc_info=True)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=15.0)
            except TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _finish_frame(self, frame: FrameReady, *, failed_reason: str | None = None) -> None:
        """Record failure (if any), observe end-to-end latency, and ACK the frame."""
        assert self._transport is not None
        if failed_reason is not None:
            _metrics.metrics.frames_failed_total.labels(
                camera_id=frame.camera_id, reason=failed_reason
            ).inc()
        if frame.capture_time_unix_ns > 0:
            e2e_ms = (time.time_ns() - frame.capture_time_unix_ns) / 1_000_000.0
            if e2e_ms >= 0.0:
                _metrics.metrics.frame_end_to_end_latency_ms.labels(
                    camera_id=frame.camera_id
                ).observe(e2e_ms)
        await self._transport.ack_frame(frame)

    async def _run_timed_fetch(self, ctx: FrameContext) -> None:
        """Execute FetchStage under ``timed_phase``."""
        assert self._fetch_stage is not None
        with timed_phase(getattr(self._fetch_stage, "name", "fetch"), ctx.frame.camera_id):
            await self._fetch_stage.run(ctx)

    async def _handle_frame(self, frame: FrameReady) -> None:
        """Push a frame into the batcher (or process directly when batching is off)."""
        if self._batcher is not None:
            try:
                await self._batcher.push(frame)
            except Exception:
                logger.exception("Batcher push failed, processing frame directly")
                await self._process_frame_direct(frame)
        else:
            await self._process_frame_direct(frame)

    async def _process_frame_direct(self, frame: FrameReady) -> None:
        """Process and ACK one frame under global and per-camera concurrency gates."""
        assert self._transport is not None
        if self._frame_semaphore is None:
            self._frame_semaphore = asyncio.Semaphore(max(1, self._config.max_concurrent_frames))

        camera_lock = self._camera_locks.setdefault(frame.camera_id, asyncio.Lock())
        async with self._frame_semaphore, camera_lock:
            start = time.monotonic()
            try:
                await self._ensure_camera_row(frame.camera_id)
                await self._process_frame(frame)
                await self._finish_frame(frame)
                latency_us = int((time.monotonic() - start) * 1e6)
                logger.debug(
                    "Frame processed",
                    camera_id=frame.camera_id,
                    frame_index=frame.frame_index,
                    latency_us=latency_us,
                )
            except Exception:
                logger.exception(
                    "Frame processing failed",
                    camera_id=frame.camera_id,
                    frame_index=frame.frame_index,
                )
                await self._finish_frame(frame, failed_reason="processing_error")

    async def _handle_cross_camera_batch(self, frames: list[FrameReady]) -> None:
        """Fetch and detect a mixed-camera frame batch with one Triton request.

        Per-camera locks are still held while downstream stages run, preserving
        frame order for tracker state. The detector call is shared across all
        frames in the flush, so a static batch-8 detector can be filled with
        real camera frames instead of duplicate padding.
        """
        assert self._transport is not None
        if not frames:
            return
        if (
            self._fetch_stage is None
            or self._detect_stage is None
            or self._pre_world_runner is None
            or self._world_tracking_stage is None
            or self._post_world_runner is None
        ):
            for camera_id, camera_frames in _group_frames_by_camera(frames).items():
                await self._handle_batch(camera_id, camera_frames)
            return
        if self._frame_semaphore is None:
            self._frame_semaphore = asyncio.Semaphore(max(1, self._config.max_concurrent_frames))

        frames_by_camera = _group_frames_by_camera(frames)
        async with self._frame_semaphore, contextlib.AsyncExitStack() as stack:
            for camera_id in sorted(frames_by_camera):
                lock = self._camera_locks.setdefault(camera_id, asyncio.Lock())
                await stack.enter_async_context(lock)

            contexts: list[FrameContext] = []
            for camera_frames in frames_by_camera.values():
                for frame in camera_frames:
                    if self._is_stale(frame):
                        await self._finish_frame(frame)
                        continue
                    contexts.append(self._init_context(frame))

            if not contexts:
                return

            fetch_results = await asyncio.gather(
                *(self._run_timed_fetch(ctx) for ctx in contexts),
                return_exceptions=True,
            )
            fetched_contexts: list[FrameContext] = []
            for ctx, result in zip(contexts, fetch_results, strict=True):
                if isinstance(result, Exception):
                    logger.warning(
                        "Frame fetch failed in detector batch",
                        camera_id=ctx.frame.camera_id,
                        frame_index=ctx.frame.frame_index,
                        error=str(result),
                    )
                    await self._finish_frame(ctx.frame, failed_reason="fetch_error")
                else:
                    fetched_contexts.append(ctx)

            if not fetched_contexts:
                return

            try:
                with timed_phase(getattr(self._detect_stage, "name", "detect"), "batch"):
                    await self._detect_stage.run_batch(fetched_contexts)
            except Exception:
                logger.exception(
                    "Batched detector inference failed",
                    count=len(fetched_contexts),
                )
                for ctx in fetched_contexts:
                    await self._finish_frame(ctx.frame, failed_reason="detector_error")
                return

            await self._process_cross_camera_post_detect_batch(fetched_contexts)

    async def _process_cross_camera_post_detect_batch(self, contexts: list[FrameContext]) -> None:
        """Run post-detect stages while preserving cross-camera world tracking.

        Detector batching may include multiple frames per camera. Process one
        ordered round at a time: the earliest remaining frame from each camera
        reaches WorldTrackingStage together, so pre-association dedup can see
        overlapping camera observations in the same tracker step.
        """
        assert self._transport is not None
        assert self._pre_world_runner is not None
        assert self._world_tracking_stage is not None
        assert self._post_world_runner is not None

        by_camera: dict[str, list[FrameContext]] = {}
        for ctx in contexts:
            by_camera.setdefault(ctx.frame.camera_id, []).append(ctx)
        for camera_contexts in by_camera.values():
            camera_contexts.sort(key=lambda ctx: ctx.frame.frame_index)

        while any(by_camera.values()):
            self._begin_tracker_round()
            round_contexts: list[FrameContext] = []
            for camera_id in sorted(by_camera):
                camera_contexts = by_camera[camera_id]
                if camera_contexts:
                    round_contexts.append(camera_contexts.pop(0))

            ready_contexts: list[FrameContext] = []
            for ctx in round_contexts:
                try:
                    await self._ensure_camera_row(ctx.frame.camera_id)
                    await self._pre_world_runner.run(ctx)
                    ready_contexts.append(ctx)
                except Exception:
                    logger.exception(
                        "Frame pre-world processing failed",
                        camera_id=ctx.frame.camera_id,
                        frame_index=ctx.frame.frame_index,
                    )
                    await self._finish_frame(ctx.frame, failed_reason="processing_error")

            if not ready_contexts:
                continue

            async with self._world_round_lock:
                try:
                    with timed_phase(
                        getattr(self._world_tracking_stage, "name", "world_tracking"), "batch"
                    ):
                        await self._world_tracking_stage.run_many(ready_contexts)
                except Exception:
                    logger.exception(
                        "Cross-camera world tracking failed",
                        count=len(ready_contexts),
                    )
                    for ctx in ready_contexts:
                        await self._finish_frame(ctx.frame, failed_reason="processing_error")
                    continue

                await asyncio.gather(
                    *(self._process_post_world_context(ctx) for ctx in ready_contexts),
                    return_exceptions=True,
                )

    async def _process_post_world_context(self, ctx: FrameContext) -> None:
        """Run camera-local stages after a shared world-tracking round."""
        assert self._transport is not None
        assert self._post_world_runner is not None
        start = time.monotonic()
        try:
            await self._post_world_runner.run(ctx)
            await self._finish_frame(ctx.frame)
            latency_us = int((time.monotonic() - start) * 1e6)
            logger.debug(
                "Frame processed",
                camera_id=ctx.frame.camera_id,
                frame_index=ctx.frame.frame_index,
                latency_us=latency_us,
            )
        except Exception:
            logger.exception(
                "Frame post-world processing failed",
                camera_id=ctx.frame.camera_id,
                frame_index=ctx.frame.frame_index,
            )
            await self._finish_frame(ctx.frame, failed_reason="processing_error")

    async def _process_post_detect_batch(self, contexts: list[FrameContext]) -> None:
        """Run stages after detection for one camera ordered context group."""
        assert self._transport is not None
        assert self._post_detect_runner is not None
        for ctx in contexts:
            start = time.monotonic()
            try:
                await self._ensure_camera_row(ctx.frame.camera_id)
                if (
                    self._post_detect_runner is not self._default_post_detect_runner
                    or self._pre_world_runner is None
                    or self._world_tracking_stage is None
                    or self._post_world_runner is None
                ):
                    async with self._world_round_lock:
                        self._begin_tracker_round()
                        await self._post_detect_runner.run(ctx)
                else:
                    await self._pre_world_runner.run(ctx)
                    async with self._world_round_lock:
                        self._begin_tracker_round()
                        await self._world_tracking_stage.run(ctx)
                        await self._post_world_runner.run(ctx)
                await self._finish_frame(ctx.frame)
                latency_us = int((time.monotonic() - start) * 1e6)
                logger.debug(
                    "Frame processed",
                    camera_id=ctx.frame.camera_id,
                    frame_index=ctx.frame.frame_index,
                    latency_us=latency_us,
                )
            except Exception:
                logger.exception(
                    "Frame processing failed",
                    camera_id=ctx.frame.camera_id,
                    frame_index=ctx.frame.frame_index,
                )
                await self._finish_frame(ctx.frame, failed_reason="processing_error")

    async def _handle_batch(self, camera_id: str, frames: list[FrameReady]) -> None:
        """Process a batch of frames for one camera (called by FrameBatcher).

        Frames are already sorted by frame_index. Each camera's frames
        are processed sequentially; different cameras run concurrently.
        """
        assert self._transport is not None
        if self._frame_semaphore is None:
            self._frame_semaphore = asyncio.Semaphore(max(1, self._config.max_concurrent_frames))

        camera_lock = self._camera_locks.setdefault(camera_id, asyncio.Lock())
        async with self._frame_semaphore, camera_lock:
            for frame in frames:
                start = time.monotonic()
                try:
                    await self._ensure_camera_row(frame.camera_id)
                    await self._process_frame(frame)
                    await self._finish_frame(frame)
                    latency_us = int((time.monotonic() - start) * 1e6)
                    logger.debug(
                        "Frame processed",
                        camera_id=frame.camera_id,
                        frame_index=frame.frame_index,
                        latency_us=latency_us,
                    )
                except Exception:
                    logger.exception(
                        "Frame processing failed",
                        camera_id=frame.camera_id,
                        frame_index=frame.frame_index,
                    )
                    await self._finish_frame(frame, failed_reason="processing_error")

    async def _ensure_camera_row(self, camera_id: str) -> None:
        """Lazily seed an FK-anchor row in ``cameras`` on first sight per process.

        The orchestrator's ``cameras`` table backs foreign keys from
        tracking_events, tracklets, detections, keyframes, and trajectories.
        Camera metadata (RTSP URL, name, location) is owned by
        cognitive-companion; the orchestrator only needs a row to exist.

        We ``get`` first and only ``save`` when absent — a blind upsert with a
        bare ``CameraConfig(camera_id=...)`` would stomp any real metadata
        written by a future CC sync. The per-camera lock in ``_handle_frame``
        serialises this check, so ``_seen_cameras`` is race-free per camera.
        """
        if (
            is_device_free_source(camera_id)
            or camera_id in self._seen_cameras
            or self._settings_repo is None
        ):
            return
        existing = await self._settings_repo.get_camera_config(camera_id)
        if existing is None:
            await self._settings_repo.save_camera_config(CameraConfig(camera_id=camera_id))
        self._seen_cameras.add(camera_id)

    def set_camera_room_map(self, camera_room_map: CameraRoomMap) -> None:
        """Replace the live CameraRoomMap read by pipeline stages.

        Called at startup after the CCConfigSyncService is created.
        Stages that need room attribution read from this map.
        """
        self._live_config.camera_room_map = camera_room_map

    def set_camera_profile_map(self, camera_profile_map: CameraProfileMap) -> None:
        """Replace the live CameraProfileMap read by pipeline stages."""
        self._live_config.camera_profile_map = camera_profile_map

    def set_wearable_site_config_map(self, wearable_site_config_map: WearableSiteConfigMap) -> None:
        """Replace the live WearableSiteConfigMap synced from CC."""
        self._live_config.wearable_site_config_map = wearable_site_config_map

    def _record_observed_stream_size(self, camera_id: str, width_px: int, height_px: int) -> None:
        """Record observed frame pixel size and log once if it differs from the CC profile."""
        calibration_state.record_observed_stream_size(camera_id, width_px, height_px)
        profile = self._live_config.camera_profile_map.get_sync(camera_id)
        if profile is None:
            return
        if (
            profile.frame_natural_width_px != width_px
            or profile.frame_natural_height_px != height_px
        ):
            key = (camera_id, width_px, height_px)
            if key not in self._warned_stream_size_mismatch:
                self._warned_stream_size_mismatch.add(key)
                logger.warning(
                    "camera_stream_size_mismatch",
                    camera_id=camera_id,
                    observed_width_px=width_px,
                    observed_height_px=height_px,
                    configured_width_px=profile.frame_natural_width_px,
                    configured_height_px=profile.frame_natural_height_px,
                )

    def set_overlap_groups(self, overlap_groups: Sequence[OverlapGroup]) -> None:
        """Apply camera overlap groups from the CC config sync to every consumer.

        The world tracker merges by appearance inside a group, and the adaptive ReID policy must
        then always embed on those cameras, or the merge has no embedding to compare.
        """
        if self._world_tracker is not None:
            self._world_tracker.set_overlap_groups(overlap_groups)
        if self._reid_policy is not None:
            self._reid_policy.set_overlap_group_cameras(
                frozenset(cid for group in overlap_groups for cid in group.camera_ids)
            )

    def overlap_group_count(self) -> int | None:
        """Overlap groups the world tracker uses; None before the tracker is built."""
        if self._world_tracker is None:
            return None
        return self._world_tracker.overlap_group_count()

    def active_wearable_association_count(self) -> int | None:
        """Open wearable-to-PH association segments; None before the tracker is built."""
        if self._world_tracker is None:
            return None
        return self._world_tracker.active_wearable_association_count()

    def purge_identity(self, identity_id: str) -> int:
        """Drop per-identity in-memory tracker state (e.g. non-parked wearable timestamps)."""
        if self._world_tracker is None:
            return 0
        return self._world_tracker.purge_identity(identity_id)

    def set_room_polygon_map(self, room_polygon_map: RoomPolygonMap) -> None:
        """Replace the live room polygon map read by WorldTrackingStage."""
        self._live_config.room_polygon_map = room_polygon_map

    def set_transit_config(
        self,
        transit_detector: TransitDetectorProtocol,
        transit_zone_map: TransitZoneMap,
        room_transition_publisher: RoomTransitionPublisherProtocol,
    ) -> None:
        """Replace transit dependencies read by WorldTrackingStage.

        Called at startup after the live transit-zone map is created.
        """
        self._live_config.transit_detector = transit_detector
        self._live_config.transit_zone_map = transit_zone_map
        self._live_config.room_transition_publisher = room_transition_publisher

    def _begin_tracker_round(self) -> None:
        """Invalidate the gallery cache at the start of each tracker round.

        Any execution path that runs WorldTrackingStage must call this
        method before the world-tracking stage executes.
        """
        if self._gallery_cache is not None:
            self._gallery_cache.invalidate()

    async def _process_frame(self, frame: FrameReady) -> None:
        """Process a single FrameReady through the full pipeline."""
        if self._is_stale(frame):
            return
        if self._detector is None:
            await self._skeleton_frame(frame)
            return

        ctx = self._init_context(frame)
        assert self._stage_runner is not None
        if (
            self._stage_runner is not self._default_stage_runner
            or self._io_runner is None
            or self._pre_world_runner is None
            or self._world_tracking_stage is None
            or self._post_world_runner is None
        ):
            async with self._world_round_lock:
                self._begin_tracker_round()
                await self._stage_runner.run(ctx)
            return

        await self._io_runner.run(ctx)
        await self._pre_world_runner.run(ctx)
        async with self._world_round_lock:
            self._begin_tracker_round()
            await self._world_tracking_stage.run(ctx)
            await self._post_world_runner.run(ctx)

    # ------------------------------------------------------------------
    # Per-frame helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_stale(frame: FrameReady) -> bool:
        if frame.capture_time_unix_ns <= 0:
            return False
        age_s = datetime.now(UTC).timestamp() - frame.capture_time_unix_ns / 1e9
        if age_s > _MAX_FRAME_AGE_S:
            logger.warning(
                "Stale frame dropped",
                camera_id=frame.camera_id,
                frame_index=frame.frame_index,
                age_s=round(age_s, 1),
            )
            _metrics.metrics.frames_dropped_stale_total.labels(camera_id=frame.camera_id).inc()
            return True
        return False

    def _init_context(self, frame: FrameReady) -> FrameContext:
        return FrameContext(
            frame=frame,
            event_time=datetime.now(UTC),
            capture_time=datetime.fromtimestamp(frame.capture_time_unix_ns / 1e9, tz=UTC),
        )

    async def _skeleton_frame(self, frame: FrameReady) -> None:
        """Process a frame in skeleton mode (no detector, no tracking).

        Produces a zero-detection tracking event and publishes it.
        This allows the pipeline to run end-to-end without Triton.
        """
        event_time = datetime.now(UTC)

        assert self._transport is not None
        room_name = await camera_room_name(self._live_config.camera_room_map, frame.camera_id)
        await self._transport.publish_event(
            camera_id=frame.camera_id,
            event_time=event_time,
            frame_index=frame.frame_index,
            minio_key=frame.minio_key,
            room_name=room_name if room_name is not None else "",
            frame_width=frame.width,
            frame_height=frame.height,
            capture_time_unix_ns=frame.capture_time_unix_ns,
        )

        logger.debug(
            "Skeleton frame processed",
            camera_id=frame.camera_id,
            frame_index=frame.frame_index,
        )

    # ------------------------------------------------------------------
