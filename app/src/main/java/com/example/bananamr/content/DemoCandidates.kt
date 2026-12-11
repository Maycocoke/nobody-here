package com.example.bananamr.content

import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

internal const val MAX_PEOPLE = 3

internal data class PoseCandidate(
    val score: Float,
    val index: Int,
    val hipX: Float,
    val hipY: Float,
    val dx: Float,
    val dy: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val x get() = hipX + .4f * dx
    val y get() = hipY + .4f * dy
    val radiusSquared get() = dx * dx + dy * dy
}

/** Mirror the candidate suppression in the SpatialML graph for CPU fixture validation. */
internal fun selectDemoCandidates(scores: Array<FloatArray>, coords: Array<FloatArray>): List<PoseCandidate> {
    val ordered = scores.indices.mapNotNull { i ->
        val score = scores[i][0]
        if (!score.isFinite() || score <= .85f) return@mapNotNull null
        val grid = if (i < 512) 16 else 8
        val cell = if (i < 512) i / 2 else (i - 512) / 6
        val ax = (cell % grid + .5f) / grid
        val ay = (cell / grid + .5f) / grid
        val p = coords[i]
        val bx = ax + p[0] / 128f
        val by = ay + p[1] / 128f
        val w = p[2] / 256f
        val h = p[3] / 256f
        PoseCandidate(score, i, ax + p[4] / 128f, ay + p[5] / 128f,
            (p[6] - p[4]) / 128f, (p[7] - p[5]) / 128f, bx - w, by - h, bx + w, by + h)
            .takeIf {
                it.x.isFinite() && it.y.isFinite() &&
                    (it.x * 512).roundToInt() in 0..511 && (it.y * 512).roundToInt() in 0..511 &&
                    it.radiusSquared.isFinite() && it.radiusSquared > .0001f
            }
    }.sortedWith(compareByDescending<PoseCandidate> { it.score }.thenBy { it.index })

    return buildList {
        for (candidate in ordered) {
            if (none { overlaps(it, candidate) }) add(candidate)
            if (size == MAX_PEOPLE) break
        }
    }
}

private fun overlaps(a: PoseCandidate, b: PoseCandidate): Boolean {
    val dx = a.hipX - b.hipX
    val dy = a.hipY - b.hipY
    if (dx * dx + dy * dy <= .09f * min(a.radiusSquared, b.radiusSquared)) return true
    val intersection = max(0f, min(a.right, b.right) - max(a.left, b.left)) *
        max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
    val union = (a.right - a.left) * (a.bottom - a.top) +
        (b.right - b.left) * (b.bottom - b.top) - intersection
    return union > 0f && intersection / union >= .30f
}
