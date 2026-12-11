package com.example.bananamr.content

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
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

internal enum class DemoMedia(val label: String, val asset: String, val video: Boolean = false) {
    PERSON("有人图片", "demo/bananamr-pose.jpg"),
    EMPTY("无人图片", "demo/bananamr-empty.jpg"),
    MOTION("横移视频", "demo/bananamr-walk.mp4", video = true),
}

internal suspend fun detectDemoMedia(
    context: Context,
    media: DemoMedia,
    publish: (Vector3?, Float) -> Unit,
) = withContext(Dispatchers.Default) {
    val model = context.assets.open("SpatialML/banana/model/detection.tflite").use { it.readBytes() }
    val modelBuffer = ByteBuffer.allocateDirect(model.size).order(ByteOrder.nativeOrder())
    modelBuffer.put(model).rewind()
    Interpreter(modelBuffer, Interpreter.Options().setNumThreads(2).setUseNNAPI(false)).use { interpreter ->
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
                val index = scores[0].indices.maxBy { scores[0][it][0] }
                val score = scores[0][index][0]
                val grid = if (index < 512) 16 else 8
                val cell = if (index < 512) index / 2 else (index - 512) / 6
                val p = coordinates[0][index]
                val x = (cell % grid + 0.5f) / grid + (0.6f * p[4] + 0.4f * p[6]) / SIZE
                val y = (cell / grid + 0.5f) / grid + (0.6f * p[5] + 0.4f * p[7]) / SIZE
                // A display plane for 2D media, with no inferred metric depth.
                val target = if (score > 0.85f && x in 0f..<1f && y in 0f..<1f) {
                    Vector3((x - 0.5f) * 2.8f, (0.5f - y) * 1.8f, -2.1f)
                } else null
                Log.i("BananaMR", "cpu_media frame_ms=$timeMs detected=${target != null} score=$score" +
                    if (target == null) "" else " u=$x v=$y")
                withContext(Dispatchers.Main) { publish(target, score) }
            } finally {
                if (square !== frame) square.recycle()
                frame.recycle()
            }
        }

        if (!media.video) {
            process(
                ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.assets, media.asset)) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.setTargetSampleSize(max(1, max(info.size.width, info.size.height) / 512))
                }, 0,
            )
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
                        time * 1000, MediaMetadataRetriever.OPTION_CLOSEST, SIZE, SIZE,
                    )
                    if (frame != null) {
                        process(frame, time)
                        readFrames++
                    } else {
                        withContext(Dispatchers.Main) { publish(null, Float.NaN) }
                    }
                    delay(STEP_MS)
                }
                check(readFrames > 0) { "Video had no decodable frames" }
            }
        }
    }
}
