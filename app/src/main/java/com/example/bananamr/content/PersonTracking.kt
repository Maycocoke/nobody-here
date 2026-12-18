package com.example.bananamr.content

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.ml.readback.readbackContentSuspend
import com.pico.spatial.ml.securemr.GlobalTensor
import com.pico.spatial.ml.securemr.PipelinePackagePipeline
import com.pico.spatial.ml.securemr.SpatialMLInstance
import com.pico.spatial.ml.securemr.SpatialMLSession
import com.pico.spatial.ml.securemr.loadPipelinePackageFromAssets
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.yield

private const val CAPTURE_TO_SUBMIT_OFFSET_NS = 32_000_000L
private const val LEFT_CAMERA_X_OFFSET = 0.032f
private const val MIN_PIPELINE_PERIOD_MS = 22L
private const val POST_SUBMIT_WAIT_MS = 12L

internal enum class ReplacementModel(
    val label: String,
    val assetUri: String,
    val coverWidth: Float,
    val coverHeight: Float,
    val widthMargin: Float,
    val heightMargin: Float,
    val offsetX: Float,
    val offsetY: Float,
    val uniformScale: Boolean = false,
    val widthBoost: Float = 1f,
    val depthBoost: Float = 1f,
) {
    RABBIT("星黛紫兔", "asset://SpatialML/banana/rabbit.glb", 0.88f, 1.80f, 1.18f, 1.22f, 0f, 0f, true, 1.12f, 1.08f),
    PENGUIN("卡通企鹅", "asset://SpatialML/banana/penguin_body.glb", 0.88f, 1.80f, 1.18f, 1.12f, 0f, 0f, true),
    BANANA("大香蕉", "asset://SpatialML/banana/banana.glb", 0.744f, 1.815f, 1.16f, 1.12f, 0.0133f, 0.0039f, false),
}

internal data class PersonPose(
    val torsoRoll: Float = 0f,
    val headRoll: Float = 0f,
    val facingYawOffset: Float = 0f,
    val leftArmAngle: Float = 0.45f,
    val rightArmAngle: Float = 0.45f,
    val leftForearmAngle: Float = 0.45f,
    val rightForearmAngle: Float = 0.45f,
    val leftThighAngle: Float = 0.04f,
    val rightThighAngle: Float = 0.04f,
    val leftShinAngle: Float = 0.04f,
    val rightShinAngle: Float = 0.04f,
    val pose3d: Pose3D? = null,
)

internal data class PersonObservation(
    val position: Vector3,
    val scale: Vector3,
    val rotation: Quat = Quat.identity(),
    val pose: PersonPose = PersonPose(),
)

internal fun bananaObservationFromMetricBox(
    x: Float,
    y: Float,
    z: Float,
    widthMeters: Float,
    heightMeters: Float,
    depthPadding: Float = 0.02f,
    model: ReplacementModel = ReplacementModel.BANANA,
    pose: PersonPose = PersonPose(),
): PersonObservation {
    val boxScale = heightMeters * model.heightMargin / model.coverHeight
    val sy = if (model == ReplacementModel.RABBIT) {
        pose.pose3d?.rabbitTorsoScale() ?: boxScale.coerceIn(0.55f, 1.20f)
    } else {
        boxScale.coerceIn(0.25f, 2.2f)
    }
    val sx = if (model.uniformScale) sy * model.widthBoost else (widthMeters * model.widthMargin / model.coverWidth).coerceIn(0.25f, 2.5f)
    val sz = if (model.uniformScale) sy * model.depthBoost else sx.coerceIn(0.45f, 1.8f)
    val position = Vector3(
        x - model.offsetX * sx,
        y - model.offsetY * sy,
        z + depthPadding,
    )
    return PersonObservation(position, Vector3(sx, sy, sz), pose = pose)
}

internal data class TrackingReadback(
    val candidateCount: Int,
    val depthCount: Int,
    val observations: List<PersonObservation>,
) {
    companion object {
        const val STRIDE = 17
        const val VALUE_COUNT = MAX_PEOPLE * STRIDE + 2

        fun decode(
            values: FloatArray,
            model: ReplacementModel = ReplacementModel.BANANA,
            pose3dSlot: Pair<Int, Pose3D>? = null,
        ): TrackingReadback {
            require(values.size == VALUE_COUNT) {
                "Expected $VALUE_COUNT floats, got ${values.size}"
            }
            fun count(index: Int, limit: Int): Int {
                val value = values[index]
                require(value in 0f..limit.toFloat() && value == value.toInt().toFloat()) {
                    "Invalid tracking count: $value (limit $limit)"
                }
                return value.toInt()
            }
            val candidateCount = count(VALUE_COUNT - 2, MAX_PEOPLE)
            val depthCount = count(VALUE_COUNT - 1, candidateCount)
            val observations = buildList {
                for (i in 0 until MAX_PEOPLE) {
                    val offset = i * STRIDE
                    if (!(offset until offset + STRIDE).all { values[it].isFinite() }) continue
                    val score = values[offset]
                    val x = values[offset + 1]
                    val y = values[offset + 2]
                    val z = values[offset + 3]
                    val w = values[offset + 4]
                    val h = values[offset + 5]
                    if (score < YOLO_SCORE_THRESHOLD || z >= -0.35f || z <= -10.0f || w <= 0f || h <= 0f) {
                        continue
                    }
                    val pose = PersonPose(
                        torsoRoll = values[offset + 6].coerceIn(-0.6f, 0.6f),
                        headRoll = values[offset + 7].coerceIn(-1.0f, 1.0f),
                        facingYawOffset = values[offset + 8].coerceIn(-kotlin.math.PI.toFloat(), kotlin.math.PI.toFloat()),
                        leftArmAngle = values[offset + 9].coerceIn(-0.6f, kotlin.math.PI.toFloat()),
                        rightArmAngle = values[offset + 10].coerceIn(-0.6f, kotlin.math.PI.toFloat()),
                        leftForearmAngle = values[offset + 11].coerceIn(-1.2f, kotlin.math.PI.toFloat()),
                        rightForearmAngle = values[offset + 12].coerceIn(-1.2f, kotlin.math.PI.toFloat()),
                        leftThighAngle = values[offset + 13].coerceIn(-0.6f, 1.6f),
                        rightThighAngle = values[offset + 14].coerceIn(-0.6f, 1.6f),
                        leftShinAngle = values[offset + 15].coerceIn(-0.6f, 1.6f),
                        rightShinAngle = values[offset + 16].coerceIn(-0.6f, 1.6f),
                        pose3d = if (pose3dSlot != null && pose3dSlot.first == i) pose3dSlot.second else null,
                    )
                    add(bananaObservationFromMetricBox(x, y, z, w, h, model = model, pose = pose))
                }
            }
            require(observations.size <= depthCount)
            return TrackingReadback(candidateCount, depthCount, observations)
        }
    }
}

internal data class LiveTrackingFrame(
    val candidates: Int,
    val validDepth: Int,
    val people: List<TrackedPerson>,
    val receivedAtMs: Long,
    val inferMs: Long = 0L,
    val hasPose3d: Boolean = false,
)

private data class LoadedBananaPipelines(
    val inference: PipelinePackagePipeline,
    val output: GlobalTensor,
    val pose3d: PipelinePackagePipeline?,
    val pose3dOutput: GlobalTensor?,
)

internal suspend fun trackPeople(
    context: Context,
    poseHistory: StagePoseHistory,
    modelProvider: () -> ReplacementModel,
    status: (String) -> Unit,
    publish: (LiveTrackingFrame) -> Unit,
) {
    status("正在启动真人替换…")
    // The Mixed Stage needs time to acquire the camera before starting SpatialML.
    delay(1500)
    val instance = SpatialMLInstance.create(context)
    check(withTimeoutOrNull(6000) {
        while (!instance.ready) delay(100)
        true
    } == true) { "SpatialML service did not become ready" }
    val loaded = withContext(Dispatchers.Default) {
        val session = checkNotNull(instance.createSession(
            SpatialMLSession.InitInfo(
                imageWidth = 512,
                imageHeight = 512,
                containerWidth = 0,
                containerHeight = 0,
                containerDepth = 0,
                containerType = SpatialMLSession.ContainerType.DISABLED,
            ),
        ))
        val bundle = session.loadPipelinePackageFromAssets("SpatialML/banana")
        LoadedBananaPipelines(
            inference = checkNotNull(bundle.pipelines["inference"]),
            output = checkNotNull(bundle.globalTensors["tracking_result"]),
            pose3d = bundle.pipelines["pose3d"],
            pose3dOutput = bundle.globalTensors["pose3d_result"],
        )
    }
    Log.i("BananaMR", "people_pipeline_loaded max=$MAX_PEOPLE pose3d=${loaded.pose3d != null}")
    status("正在寻找视野中的人")
    val tracker = PeopleTracker()
    var previousState: Pair<List<Int>, String>? = null
    while (true) {
        val loopStartMs = SystemClock.elapsedRealtime()
        val submitNs = System.nanoTime()
        val (next, nextPose3d) = withContext(Dispatchers.Default) {
            checkNotNull(withTimeoutOrNull(1200) {
                val detectTask = loaded.inference.pipeline.submit(loaded.inference.submitBindings, null, null)
                loaded.pose3d?.let { p3d ->
                    p3d.pipeline.submit(p3d.submitBindings, null, detectTask)
                }
                delay(POST_SUBMIT_WAIT_MS)
                val detValues = loaded.output.readbackContentSuspend().use { content ->
                    content[0 until TrackingReadback.VALUE_COUNT].asFloatArray()
                }
                val p3dValues = loaded.pose3dOutput?.readbackContentSuspend()?.use { content ->
                    content[0 until Pose3DReadback.VALUE_COUNT].asFloatArray()
                }
                detValues to p3dValues
            }) { "Person result timed out" }
        }
        val doneNs = System.nanoTime()
        val inferMs = (doneNs - submitNs) / 1_000_000L
        val now = SystemClock.elapsedRealtime()
        val model = modelProvider()
        val pose3dSlot = nextPose3d?.let(Pose3DReadback::decode)
        val readback = TrackingReadback.decode(next, model, pose3dSlot)
        val headPose = poseHistory.at(submitNs - CAPTURE_TO_SUBMIT_OFFSET_NS)
        val people = if (headPose != null) {
            val stageObservations = readback.observations.map { obs ->
                val headRelative = Vector3(obs.position.x - LEFT_CAMERA_X_OFFSET, obs.position.y, obs.position.z)
                val stagePos = cameraPointToStage(headPose, headRelative)
                val stageRot = yawFacingHead(stagePos, headPose.position)
                PersonObservation(stagePos, obs.scale, stageRot, obs.pose)
            }
            tracker.update(stageObservations, now, headPose.position)
        } else {
            emptyList()
        }
        val ids = people.map { it.id }
        val message = when {
            headPose == null -> "正在等待头显空间定位…"
            people.isNotEmpty() -> "${model.label}替换 · ${people.size} 人"
            readback.candidateCount > 0 -> "已检出候选 · 等待有效测距"
            else -> "正在寻找视野中的人"
        }
        val state = ids to message
        if (state != previousState) {
            Log.i("BananaMR", "people_readback count=${people.size} ids=${ids.joinToString(",")} infer_ms=$inferMs")
            status(message)
        }
        previousState = state
        publish(LiveTrackingFrame(readback.candidateCount, readback.depthCount, people, now, inferMs, pose3dSlot != null))
        val remainingMs = MIN_PIPELINE_PERIOD_MS - (SystemClock.elapsedRealtime() - loopStartMs)
        if (remainingMs > 0L) delay(remainingMs) else yield()
    }
}
