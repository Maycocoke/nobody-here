package com.example.bananamr.content

import kotlin.math.max
import kotlin.math.min

internal const val MAX_PEOPLE = 8
internal const val YOLO_INPUT_SIZE = 320
internal const val YOLO_ANCHOR_COUNT = 2100
internal const val YOLO_SCORE_THRESHOLD = 0.24f
internal const val YOLO_NMS_IOU_THRESHOLD = 0.45f

internal data class YoloCandidate(
    val score: Float,
    val index: Int,
    val cx: Float,
    val cy: Float,
    val w: Float,
    val h: Float,
) {
    val left get() = cx - w * 0.5f
    val top get() = cy - h * 0.5f
    val right get() = cx + w * 0.5f
    val bottom get() = cy + h * 0.5f
}

/** Mirror the YOLO person decode and NMS in the SpatialML graph for CPU fixture validation. */
internal fun selectYoloCandidates(yoloOutput: FloatArray): List<YoloCandidate> {
    require(yoloOutput.size == 5 * YOLO_ANCHOR_COUNT) {
        "Expected ${5 * YOLO_ANCHOR_COUNT} floats, got ${yoloOutput.size}"
    }
    val ordered = (0 until YOLO_ANCHOR_COUNT).mapNotNull { i ->
        val score = yoloOutput[4 * YOLO_ANCHOR_COUNT + i]
        if (!score.isFinite() || score < YOLO_SCORE_THRESHOLD) return@mapNotNull null
        val cx = yoloOutput[i] / YOLO_INPUT_SIZE
        val cy = yoloOutput[YOLO_ANCHOR_COUNT + i] / YOLO_INPUT_SIZE
        val w = yoloOutput[2 * YOLO_ANCHOR_COUNT + i] / YOLO_INPUT_SIZE
        val h = yoloOutput[3 * YOLO_ANCHOR_COUNT + i] / YOLO_INPUT_SIZE
        if (!cx.isFinite() || !cy.isFinite() || !w.isFinite() || !h.isFinite()) return@mapNotNull null
        if (!(w > 0.02f && h > 0.04f)) return@mapNotNull null
        YoloCandidate(score, i, cx, cy, w, h).takeIf {
            it.right > 0f && it.left < 1f && it.bottom > 0f && it.top < 1f
        }
    }.sortedWith(compareByDescending<YoloCandidate> { it.score }.thenBy { it.index })

    return buildList {
        for (candidate in ordered) {
            if (none { iouOverlaps(it, candidate) }) add(candidate)
            if (size == MAX_PEOPLE) break
        }
    }
}

private fun iouOverlaps(a: YoloCandidate, b: YoloCandidate): Boolean {
    val intersection = max(0f, min(a.right, b.right) - max(a.left, b.left)) *
        max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
    val union = a.w * a.h + b.w * b.h - intersection
    return union > 0f && intersection / union >= YOLO_NMS_IOU_THRESHOLD
}
