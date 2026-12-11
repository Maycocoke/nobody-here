package com.example.bananamr.content

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.tensorflow.lite.Interpreter

private const val CROP_SIZE = 256

/** Visible silhouette in normalized image coordinates, not metric body dimensions. */
internal data class DemoSilhouette(val left: Float, val top: Float, val right: Float, val bottom: Float)

internal class DemoSilhouetteEstimator(private val model: Interpreter) : AutoCloseable {
    private val crop = Bitmap.createBitmap(CROP_SIZE, CROP_SIZE, Bitmap.Config.ARGB_8888)
    private val pixels = IntArray(CROP_SIZE * CROP_SIZE)
    private val canvas = Canvas(crop)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val input = floats(CROP_SIZE * CROP_SIZE * 3)
    private val outputs = (0 until model.outputTensorCount).associateWith { floats(model.getOutputTensor(it).numElements()) }
    private val mask = outputs.getValue(outputIndex(listOf(1, CROP_SIZE, CROP_SIZE, 1)))
    private val presence = outputs.getValue(outputIndex(listOf(1, 1)))

    private fun outputIndex(shape: List<Int>) =
        (0 until model.outputTensorCount).single { model.getOutputTensor(it).shape().toList() == shape }

    fun estimate(frame: Bitmap, hipX: Float, hipY: Float, dx: Float, dy: Float): DemoSilhouette? {
        val w = frame.width.toFloat()
        val h = frame.height.toFloat()
        val affine = Matrix()
        // The PICO PosePipelineApp crop maps the hip to the center and the second
        // detector reference point to the top; its perpendicular sets the right edge.
        val source = floatArrayOf(hipX * w, hipY * h, (hipX + dx) * w, (hipY + dy) * h,
            (hipX - dy) * w, (hipY + dx) * h)
        val destination = floatArrayOf(128f, 128f, 128f, 0f, 255f, 128f)
        if (!affine.setPolyToPoly(source, 0, destination, 0, 3)) return null
        val inverse = Matrix()
        if (!affine.invert(inverse)) return null
        crop.eraseColor(Color.BLACK)
        canvas.drawBitmap(frame, affine, paint)
        crop.getPixels(pixels, 0, CROP_SIZE, 0, 0, CROP_SIZE, CROP_SIZE)
        input.clear()
        for (pixel in pixels) {
            input.putFloat(Color.red(pixel) / 127.5f - 1f)
            input.putFloat(Color.green(pixel) / 127.5f - 1f)
            input.putFloat(Color.blue(pixel) / 127.5f - 1f)
        }
        input.rewind()
        outputs.values.forEach { it.rewind() }
        model.runForMultipleInputsOutputs(arrayOf(input), outputs)
        if (!(presence.getFloat(0) >= .5f)) return null

        val xs = IntArray(CROP_SIZE)
        val ys = IntArray(CROP_SIZE)
        val point = FloatArray(2)
        var count = 0
        var clipped = 0
        for (y in 0 until CROP_SIZE step 2) {
            for (x in 0 until CROP_SIZE step 2) {
                // Segmentation logits >= 0 correspond to probability >= 0.5.
                if (!(mask.getFloat((y * CROP_SIZE + x) * 4) >= 0f)) continue
                point[0] = x + .5f
                point[1] = y + .5f
                inverse.mapPoints(point)
                val u = point[0] / w
                val v = point[1] / h
                if (!u.isFinite() || !v.isFinite()) continue
                if (x <= 2 || x >= CROP_SIZE - 4 || y <= 2 || y >= CROP_SIZE - 4 ||
                    u <= .005f || u >= .995f || v <= .005f || v >= .995f) clipped++
                xs[(u * CROP_SIZE).toInt().coerceIn(xs.indices)]++
                ys[(v * CROP_SIZE).toInt().coerceIn(ys.indices)]++
                count++
            }
        }
        if (count < 100 || clipped * 50 > count) return null
        val trim = count / 200
        fun edge(bins: IntArray, reverse: Boolean): Float {
            var sum = 0
            val order = if (reverse) bins.indices.reversed() else bins.indices
            return order.first { sum += bins[it]; sum > trim }.toFloat() / CROP_SIZE
        }
        return DemoSilhouette(edge(xs, false), edge(ys, false), edge(xs, true), edge(ys, true))
    }

    override fun close() {
        model.close()
        crop.recycle()
    }

    private fun floats(count: Int) = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder())
}
