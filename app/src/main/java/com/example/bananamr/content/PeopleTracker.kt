package com.example.bananamr.content

import com.pico.spatial.core.math.Vector3

internal data class TrackedPerson(val id: Int, val slot: Int, val position: Vector3)

/** Associates up to three observations without identifying people. An unmatched model hides immediately. */
internal class PeopleTracker {
    private data class Track(
        val id: Int,
        val slot: Int,
        var observed: Vector3,
        var display: Vector3,
        var velocity: Vector3,
        var lastSeenMs: Long,
    )

    private val tracks = mutableListOf<Track>()
    private var nextId = 1

    fun update(rawObservations: List<Vector3>, nowMs: Long): List<TrackedPerson> {
        val observations = rawObservations.take(MAX_PEOPLE)
        tracks.removeAll { nowMs - it.lastSeenMs > 450 }
        val assignment = IntArray(tracks.size) { -1 }
        var best = assignment.copyOf()
        var bestMatches = -1
        var bestCost = Float.POSITIVE_INFINITY
        fun search(i: Int, used: Int, matches: Int, cost: Float) {
            if (i == tracks.size) {
                if (matches > bestMatches || (matches == bestMatches && cost < bestCost)) {
                    bestMatches = matches
                    bestCost = cost
                    best = assignment.copyOf()
                }
                return
            }
            val track = tracks[i]
            val seconds = ((nowMs - track.lastSeenMs) / 1000f).coerceIn(0f, .25f)
            val predicted = track.observed + track.velocity * seconds
            for (j in observations.indices) {
                if ((used and (1 shl j)) != 0) continue
                val d = observations[j] - predicted
                val distance = d.x * d.x + d.y * d.y + d.z * d.z
                if (distance > .55f * .55f) continue
                assignment[i] = j
                search(i + 1, used or (1 shl j), matches + 1, cost + distance)
            }
            assignment[i] = -1
            search(i + 1, used, matches, cost)
        }
        search(0, 0, 0, 0f)

        val seen = mutableListOf<Track>()
        val paired = BooleanArray(observations.size)
        for (i in tracks.indices) {
            val j = best[i]
            if (j < 0) continue
            paired[j] = true
            val track = tracks[i]
            val next = observations[j]
            val seconds = ((nowMs - track.lastSeenMs) / 1000f).coerceIn(.033f, .45f)
            val rawVelocity = (next - track.observed) * (1f / seconds)
            val speedSq = rawVelocity.x * rawVelocity.x + rawVelocity.y * rawVelocity.y + rawVelocity.z * rawVelocity.z
            val velocity = if (speedSq > 9f) rawVelocity * (3f / kotlin.math.sqrt(speedSq)) else rawVelocity
            track.velocity = track.velocity * .35f + velocity * .65f
            track.display = if (nowMs - track.lastSeenMs > 200) next else track.display * .40f + next * .60f
            track.observed = next
            track.lastSeenMs = nowMs
            seen.add(track)
        }
        val occupied = seen.mapTo(mutableSetOf()) { it.slot }
        for (j in observations.indices) {
            if (paired[j]) continue
            val free = (0 until MAX_PEOPLE).firstOrNull { slot -> tracks.none { it.slot == slot } }
            val slot = free ?: (0 until MAX_PEOPLE).firstOrNull { it !in occupied } ?: break
            tracks.removeAll { it.slot == slot }
            val next = observations[j]
            val born = Track(nextId++, slot, next, next, Vector3.ZERO, nowMs)
            tracks.add(born)
            occupied.add(slot)
            seen.add(born)
        }
        return seen.sortedBy { it.slot }.map { TrackedPerson(it.id, it.slot, it.display) }
    }
}
