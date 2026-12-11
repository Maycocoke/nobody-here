package com.example.bananamr.content

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.ml.readback.readbackContentSuspend
import com.pico.spatial.ml.securemr.SpatialMLInstance
import com.pico.spatial.ml.securemr.SpatialMLSession
import com.pico.spatial.ml.securemr.loadPipelinePackageFromAssets
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

internal data class TrackingReadback(
    val candidateCount: Int,
    val depthCount: Int,
    val observations: List<Vector3>,
) {
    companion object {
        const val VALUE_COUNT = MAX_PEOPLE * 4 + 2

        fun decode(values: FloatArray): TrackingReadback {
            require(values.size == VALUE_COUNT)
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
                    val offset = i * 4
                    if (!(offset until offset + 4).all { values[it].isFinite() }) continue
                    val z = values[offset + 3]
                    if (values[offset] <= .85f || z >= -.45f || z <= -5f) continue
                    add(Vector3(values[offset + 1], values[offset + 2], z + .22f))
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
    val passedGeometry: Int,
    val people: List<TrackedPerson>,
    val receivedAtMs: Long,
)

internal suspend fun trackPeople(
    context: Context,
    status: (String) -> Unit,
    publish: (LiveTrackingFrame) -> Unit,
) {
    status("正在启动真人跟随…")
    // The Mixed Stage needs time to acquire the camera before starting SpatialML.
    delay(1500)
    val instance = SpatialMLInstance.create(context)
    check(withTimeoutOrNull(6000) {
        while (!instance.ready) delay(100)
        true
    } == true) { "SpatialML service did not become ready" }
    val (inference, output) = withContext(Dispatchers.Default) {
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
        checkNotNull(bundle.pipelines["inference"]) to
            checkNotNull(bundle.globalTensors["tracking_result"])
    }
    Log.i("BananaMR", "people_pipeline_loaded max=$MAX_PEOPLE")
    status("正在寻找视野中的人")
    val tracker = PeopleTracker()
    var previousState: Pair<List<Int>, String>? = null
    while (true) {
        val next = withContext(Dispatchers.Default) {
            checkNotNull(withTimeoutOrNull(1200) {
                inference.pipeline.submit(inference.submitBindings, null, null)
                output.readbackContentSuspend().use { content ->
                    content[0 until TrackingReadback.VALUE_COUNT].asFloatArray()
                }
            }) { "Person result timed out" }
        }
        val now = SystemClock.elapsedRealtime()
        val readback = TrackingReadback.decode(next)
        val people = tracker.update(readback.observations, now)
        val ids = people.map { it.id }
        val message = when {
            people.isNotEmpty() -> "实验跟随 · ${people.size} 人"
            readback.depthCount > 0 -> "立体证据不足 · 暂不显示"
            readback.candidateCount > 0 -> "已检出候选 · 等待有效测距"
            else -> "正在寻找视野中的人"
        }
        val state = ids to message
        if (state != previousState) {
            Log.i("BananaMR", "people_readback count=${people.size} ids=${ids.joinToString(",")}")
            status(message)
        }
        previousState = state
        publish(LiveTrackingFrame(readback.candidateCount, readback.depthCount, readback.observations.size, people, now))
        delay(50)
    }
}
