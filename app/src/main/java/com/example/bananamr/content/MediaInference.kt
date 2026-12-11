package com.example.bananamr.content

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.media.MediaMetadataRetriever
import android.util.Log
import com.pico.spatial.core.math.Vector3
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.tensorflow.lite.Interpreter

private const val SIZE = 128
private const val COUNT = 896
private const val STEP_MS = 200L

internal enum class DemoMedia(val label: String, val asset: String, val video: Boolean = false, val imageScale: Float = 1f) {
    PERSON("有人图片", "demo/bananamr-pose.jpg"),
    SMALL_PERSON("缩小人物", "demo/bananamr-pose.jpg", imageScale = .63f),
    EMPTY("无人图片", "demo/bananamr-empty.jpg"),
    THREE("三人样例", "demo/bananamr-pose.jpg", imageScale = .62f),
    MOTION("横移视频", "demo/bananamr-walk.mp4", video = true),
}

internal data class DemoTarget(val position: Vector3, val scale: Vector3, val fitted: Boolean)

private fun loadModel(context: Context, path: String): Interpreter {
    val model = context.assets.open(path).use { it.readBytes() }
    val data = ByteBuffer.allocateDirect(model.size).order(ByteOrder.nativeOrder())
    data.put(model).rewind()
    return Interpreter(data, Interpreter.Options().setNumThreads(2).setUseNNAPI(false))
}

internal suspend fun detectDemoMedia(
    context: Context,
    media: DemoMedia,
    publish: (List<DemoTarget>) -> Unit,
) = withContext(Dispatchers.Default) {
    val estimator = lazy { DemoSilhouetteEstimator(loadModel(context, "demo/landmark.tflite")) }
    try {
        runDemo(context, media, { estimator.value }, publish)
    } finally {
        if (estimator.isInitialized()) estimator.value.close()
    }
}

private suspend fun runDemo(
    context: Context,
    media: DemoMedia,
    estimator: () -> DemoSilhouetteEstimator,
    publish: (List<DemoTarget>) -> Unit,
) {
    loadModel(context, "SpatialML/banana/model/detection.tflite").use { interpreter ->
        val input = ByteBuffer.allocateDirect(SIZE * SIZE * 3 * 4).order(ByteOrder.nativeOrder())
        val pixels = IntArray(SIZE * SIZE)
        val scores = Array(1) { Array(COUNT) { FloatArray(1) } }
        val coordinates = Array(1) { Array(COUNT) { FloatArray(12) } }
        val output = (0 until interpreter.outputTensorCount).associateWith { index ->
            when (interpreter.getOutputTensor(index).shape().toList()) {
                listOf(1, COUNT, 1) -> scores
                listOf(1, COUNT, 12) -> coordinates
                else -> error("Unexpected detector output")
            }
        }
        check(output.size == 2 && output.values.any { it === scores } && output.values.any { it === coordinates })

        suspend fun process(frame: Bitmap, timeMs: Long) {
            val square = Bitmap.createScaledBitmap(frame, SIZE, SIZE, true)
            try {
                square.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
                input.rewind()
                for (pixel in pixels) {
                    input.putFloat(((pixel shr 16) and 255) / 255f)
                    input.putFloat(((pixel shr 8) and 255) / 255f)
                    input.putFloat((pixel and 255) / 255f)
                }
                input.rewind()
                interpreter.runForMultipleInputsOutputs(arrayOf(input), output)
                val candidates = selectDemoCandidates(scores[0], coordinates[0])
                val targets = candidates.map { candidate ->
                    val outline = estimator().estimate(frame, candidate.hipX, candidate.hipY, candidate.dx, candidate.dy)
                    val target = fitOnDemoPlane(candidate.x, candidate.y, outline)
                    Log.d("BananaMR", "cpu_person frame_ms=$timeMs score=${candidate.score} u=${candidate.x} v=${candidate.y}" +
                        " fitted=${target.fitted} sx=${target.scale.x} sy=${target.scale.y}")
                    target
                }
                Log.i("BananaMR", "cpu_media frame_ms=$timeMs count=${targets.size} u=${candidates.joinToString(",") { it.x.toString() }}")
                withContext(Dispatchers.Main) { publish(targets) }
            } finally {
                if (square !== frame) square.recycle()
                frame.recycle()
            }
        }

        if (!media.video) {
            val bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.assets, media.asset)) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.setTargetSampleSize(max(1, max(info.size.width, info.size.height) / 512))
            }
            val frame = if (media.imageScale == 1f) bitmap else {
                val scaled = Bitmap.createBitmap(bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888)
                scaled.eraseColor(Color.BLACK)
                val canvas = Canvas(scaled)
                val paint = Paint(Paint.FILTER_BITMAP_FLAG)
                val three = media == DemoMedia.THREE
                val source = if (three) Rect(bitmap.width * 24 / 100, 0, bitmap.width * 76 / 100, bitmap.height) else null
                val centers = if (three) listOf(.17f, .50f, .83f) else listOf(.50f)
                val halfY = media.imageScale / 2f
                val halfX = if (three) halfY * .52f else halfY
                for (center in centers) {
                    val rect = RectF(bitmap.width * (center - halfX), bitmap.height * (.50f - halfY),
                        bitmap.width * (center + halfX), bitmap.height * (.50f + halfY))
                    canvas.drawBitmap(bitmap, source, rect, paint)
                }
                bitmap.recycle()
                scaled
            }
            process(frame, 0)
        } else {
            MediaMetadataRetriever().use { video ->
                context.assets.openFd(media.asset).use { asset ->
                    video.setDataSource(asset.fileDescriptor, asset.startOffset, asset.length)
                }
                val duration = checkNotNull(video.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)).toLong()
                check(duration > 0)
                var readFrames = 0
                // Decode a bounded clip; frame coordinates still come from the detector.
                for (time in 0 until minOf(duration, 30_000L) step STEP_MS) {
                    val frame = video.getScaledFrameAtTime(
                        time * 1000, MediaMetadataRetriever.OPTION_CLOSEST, 512, 512,
                    )
                    if (frame != null) {
                        process(frame, time)
                        readFrames++
                    } else {
                        withContext(Dispatchers.Main) { publish(emptyList()) }
                    }
                    delay(STEP_MS)
                }
                check(readFrames > 0) { "Video had no decodable frames" }
            }
        }
    }
}

private fun fitOnDemoPlane(u: Float, v: Float, outline: DemoSilhouette?): DemoTarget {
    val width = outline?.let { (it.right - it.left) * 2.8f } ?: 0f
    val height = outline?.let { (it.bottom - it.top) * 1.8f } ?: 0f
    if (outline == null || width < .05f || height < .15f) {
        return DemoTarget(Vector3((u - .5f) * 2.8f, (.5f - v) * 1.8f, -2.1f), Vector3(1f, 1f, 1f), false)
    }
    // GLB bounds in meters from tools/generate_banana.py. Match independent extents,
    // leaving a margin for segmentation error. This matches the box, not the actual silhouette.
    val sx = (width * 1.16f / .744f).coerceIn(.20f, 3f)
    val sy = (height * 1.12f / 1.815f).coerceIn(.20f, 2f)
    val sz = sx.coerceIn(.45f, 1.6f)
    return DemoTarget(
        Vector3(((outline.left + outline.right) / 2f - .5f) * 2.8f - .0133f * sx,
            (.5f - (outline.top + outline.bottom) / 2f) * 1.8f - .0039f * sy, -2.1f),
        Vector3(sx, sy, sz),
        true,
    )
}
