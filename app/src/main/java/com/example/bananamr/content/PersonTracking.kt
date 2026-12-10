package com.example.bananamr.content

import android.content.Context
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

internal suspend fun trackPerson(
    context: Context,
    status: (String) -> Unit,
    publish: (Vector3?) -> Unit,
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
    Log.i("BananaMR", "person_pipeline_loaded")
    status("正在寻找视野中的人")
    var previous: Vector3? = null
    var first = true
    while (true) {
        val next = withContext(Dispatchers.Default) {
            checkNotNull(withTimeoutOrNull(1200) {
                inference.pipeline.submit(inference.submitBindings, null, null)
                output.readbackContentSuspend().use { content ->
                    content[0 until 4].asFloatArray()
                }
            }) { "Person result timed out" }
        }
        val valid = next.all(Float::isFinite) && next[0] > 0.85f && next[3] < -0.45f && next[3] > -5f
        val current = if (valid) Vector3(next[1], next[2], next[3] + 0.22f) else null
        val filtered = current?.let { position ->
            previous?.let { old ->
                Vector3(
                    old.x * 0.55f + position.x * 0.45f,
                    old.y * 0.55f + position.y * 0.45f,
                    old.z * 0.55f + position.z * 0.45f,
                )
            } ?: position
        }
        if (first || (previous == null) != (filtered == null)) {
            Log.i("BananaMR", "person_readback hasTarget=${filtered != null}")
            status(if (filtered == null) "正在寻找视野中的人" else "正在跟随一人")
        }
        first = false
        previous = filtered
        publish(filtered)
        delay(50)
    }
}
