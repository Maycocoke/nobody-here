package com.example.bananamr.content

import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

private const val HOLD_MS = 250L
private const val EXPIRE_MS = 600L

internal data class TrackedPerson(
    val id: Int,
    val slot: Int,
    val position: Vector3,
    val scale: Vector3,
    val rotation: Quat = Quat.identity(),
    val pose: PersonPose = PersonPose(),
)

/** Associates up to MAX_PEOPLE observations in world space without identifying people. */
internal class PeopleTracker {
    private data class Track(
        val id: Int,
        val slot: Int,
        var observed: Vector3,
        var display: Vector3,
        var displayScale: Vector3,
        var displayRotation: Quat,
        var displayPose: PersonPose,
        var velocity: Vector3,
        var lastSeenMs: Long,
    )

    private data class PairCandidate(val trackIdx: Int, val obsIdx: Int, val distanceSq: Float)

    private val tracks = mutableListOf<Track>()
    private var nextId = 1

    fun update(rawObservations: List<PersonObservation>, nowMs: Long): List<TrackedPerson> {
        val observations = rawObservations.take(MAX_PEOPLE)
        tracks.removeAll { nowMs - it.lastSeenMs > EXPIRE_MS }

        val candidates = buildList {
            for (i in tracks.indices) {
                val track = tracks[i]
                val seconds = ((nowMs - track.lastSeenMs) / 1000f).coerceIn(0f, 0.25f)
                val predicted = track.observed + track.velocity * seconds
                for (j in observations.indices) {
                    val d = observations[j].position - predicted
                    val distanceSq = d.x * d.x + d.y * d.y + d.z * d.z
                    if (distanceSq <= 0.65f * 0.65f) {
                        add(PairCandidate(i, j, distanceSq))
                    }
                }
            }
        }.sortedBy { it.distanceSq }

        val trackMatched = IntArray(tracks.size) { -1 }
        val obsPaired = BooleanArray(observations.size)
        for (pair in candidates) {
            if (trackMatched[pair.trackIdx] >= 0 || obsPaired[pair.obsIdx]) continue
            trackMatched[pair.trackIdx] = pair.obsIdx
            obsPaired[pair.obsIdx] = true
        }

        val seen = mutableListOf<Track>()
        for (i in tracks.indices) {
            val j = trackMatched[i]
            val track = tracks[i]
            if (j < 0) {
                if (nowMs - track.lastSeenMs <= HOLD_MS) {
                    seen.add(track)
                }
                continue
            }
            val obs = observations[j]
            val next = obs.position
            val seconds = ((nowMs - track.lastSeenMs) / 1000f).coerceIn(0.033f, 0.45f)
            val rawVelocity = (next - track.observed) * (1f / seconds)
            val speedSq = rawVelocity.x * rawVelocity.x + rawVelocity.y * rawVelocity.y + rawVelocity.z * rawVelocity.z
            val velocity = if (speedSq > 9f) rawVelocity * (3f / sqrt(speedSq)) else rawVelocity
            track.velocity = track.velocity * 0.35f + velocity * 0.65f
            val snap = nowMs - track.lastSeenMs > 200
            if (snap) {
                track.display = next
                track.displayScale = obs.scale
                track.displayPose = obs.pose
            } else {
                val diff = next - track.display
                val disp = sqrt(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z)
                // Suppress jitter when stationary while reacting promptly to real motion.
                val alpha = ((disp - 0.06f) / 0.22f).coerceIn(0f, 1f) * 0.60f + 0.25f
                track.display = track.display * (1f - alpha) + next * alpha
                val limitedScale = Vector3(
                    obs.scale.x.coerceIn(track.displayScale.x * 0.82f, track.displayScale.x * 1.22f),
                    obs.scale.y.coerceIn(track.displayScale.y * 0.82f, track.displayScale.y * 1.22f),
                    obs.scale.z.coerceIn(track.displayScale.z * 0.82f, track.displayScale.z * 1.22f),
                )
                track.displayScale = track.displayScale * 0.78f + limitedScale * 0.22f
                track.displayPose = smoothPose(track.displayPose, obs.pose)
            }
            track.displayRotation = obs.rotation
            track.observed = next
            track.lastSeenMs = nowMs
            seen.add(track)
        }

        val occupied = seen.mapTo(mutableSetOf()) { it.slot }
        for (j in observations.indices) {
            if (obsPaired[j]) continue
            val free = (0 until MAX_PEOPLE).firstOrNull { slot -> tracks.none { it.slot == slot } }
            val slot = free ?: (0 until MAX_PEOPLE).firstOrNull { it !in occupied } ?: break
            tracks.removeAll { it.slot == slot }
            val obs = observations[j]
            val born = Track(
                nextId++,
                slot,
                obs.position,
                obs.position,
                obs.scale,
                obs.rotation,
                obs.pose,
                Vector3.ZERO,
                nowMs,
            )
            tracks.add(born)
            occupied.add(slot)
            seen.add(born)
        }
        return seen.sortedBy { it.slot }.map {
            TrackedPerson(it.id, it.slot, it.display, it.displayScale, it.displayRotation, it.displayPose)
        }
    }

    private fun smoothPose(cur: PersonPose, target: PersonPose): PersonPose {
        val rawYaw = cur.facingYawOffset +
            atan2(sin(target.facingYawOffset - cur.facingYawOffset), cos(target.facingYawOffset - cur.facingYawOffset)) * 0.48f
        return PersonPose(
            torsoRoll = cur.torsoRoll + (target.torsoRoll - cur.torsoRoll) * 0.45f,
            headRoll = cur.headRoll + (target.headRoll - cur.headRoll) * 0.45f,
            facingYawOffset = atan2(sin(rawYaw), cos(rawYaw)),
            leftArmAngle = cur.leftArmAngle + (target.leftArmAngle - cur.leftArmAngle) * 0.62f,
            rightArmAngle = cur.rightArmAngle + (target.rightArmAngle - cur.rightArmAngle) * 0.62f,
            leftForearmAngle = cur.leftForearmAngle + (target.leftForearmAngle - cur.leftForearmAngle) * 0.62f,
            rightForearmAngle = cur.rightForearmAngle + (target.rightForearmAngle - cur.rightForearmAngle) * 0.62f,
            leftThighAngle = cur.leftThighAngle + (target.leftThighAngle - cur.leftThighAngle) * 0.50f,
            rightThighAngle = cur.rightThighAngle + (target.rightThighAngle - cur.rightThighAngle) * 0.50f,
            leftShinAngle = cur.leftShinAngle + (target.leftShinAngle - cur.leftShinAngle) * 0.50f,
            rightShinAngle = cur.rightShinAngle + (target.rightShinAngle - cur.rightShinAngle) * 0.50f,
        )
    }
}
