package com.example.bananamr.content

import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

private const val HOLD_MS = 80L
private const val AVATAR_HOLD_MS = 320L
private const val EXPIRE_MS = 600L
private const val DEPTH_JUMP_METERS = 0.35f
private const val DEPTH_CONFIRMATION_FRAMES = 3
private const val DEPTH_CONFIRMATION_RADIUS = 0.22f

internal data class TrackedPerson(
    val id: Int,
    val slot: Int,
    val position: Vector3,
    val scale: Vector3,
    val rotation: Quat = Quat.identity(),
    val pose: PersonPose = PersonPose(),
    val velocity: Vector3 = Vector3.ZERO,
)

/** Associates up to MAX_PEOPLE observations in world space without identifying people. */
internal class PeopleTracker {
    private class OneEuroFilter(
        private val minCutoff: Float,
        private val beta: Float,
        private val dCutoff: Float = 1.0f,
    ) {
        private var xPrev = 0f
        private var dxPrev = 0f
        private var initialized = false

        private fun alpha(cutoff: Float, dt: Float): Float {
            val tau = 1f / (2f * PI.toFloat() * cutoff)
            return 1f / (1f + tau / dt)
        }

        fun reset(value: Float) {
            xPrev = value
            dxPrev = 0f
            initialized = true
        }

        fun filter(x: Float, dt: Float): Float {
            if (!initialized) {
                reset(x)
                return x
            }
            val dx = (x - xPrev) / dt
            val edx = dxPrev + (dx - dxPrev) * alpha(dCutoff, dt)
            dxPrev = edx
            val cutoff = minCutoff + beta * abs(edx)
            val out = xPrev + (x - xPrev) * alpha(cutoff, dt)
            xPrev = out
            return out
        }
    }

    private class PoseFilterBank(initial: PersonPose) {
        private val torsoRoll = OneEuroFilter(2.2f, 1.5f)
        private val headRoll = OneEuroFilter(2.2f, 1.5f)
        private val yawSin = OneEuroFilter(2.0f, 1.2f)
        private val yawCos = OneEuroFilter(2.0f, 1.2f)
        private val leftArm = OneEuroFilter(3.2f, 2.5f)
        private val rightArm = OneEuroFilter(3.2f, 2.5f)
        private val leftForearm = OneEuroFilter(3.2f, 2.5f)
        private val rightForearm = OneEuroFilter(3.2f, 2.5f)
        private val leftThigh = OneEuroFilter(2.6f, 2.0f)
        private val rightThigh = OneEuroFilter(2.6f, 2.0f)
        private val leftShin = OneEuroFilter(2.6f, 2.0f)
        private val rightShin = OneEuroFilter(2.6f, 2.0f)
        private val torsoPitch3d = OneEuroFilter(2.2f, 1.5f)
        private val headYaw3d = OneEuroFilter(2.2f, 1.5f)
        private val headPitch3d = OneEuroFilter(2.2f, 1.5f)
        private val jointX = Array(Pose3DReadback.JOINT_COUNT) { OneEuroFilter(2.5f, 4.5f) }
        private val jointY = Array(Pose3DReadback.JOINT_COUNT) { OneEuroFilter(2.5f, 4.5f) }
        private val jointZ = Array(Pose3DReadback.JOINT_COUNT) { OneEuroFilter(1.5f, 2.0f) }
        private var lastPose3d = initial.pose3d

        init {
            reset(initial)
        }

        private fun resetPose3d(pose3d: Pose3D) {
            torsoPitch3d.reset(pose3d.torsoPitch)
            headYaw3d.reset(pose3d.headYaw)
            headPitch3d.reset(pose3d.headPitch)
            for (k in 0 until Pose3DReadback.JOINT_COUNT) {
                val j = pose3d.joints.getOrNull(k) ?: continue
                jointX[k].reset(j.x)
                jointY[k].reset(j.y)
                jointZ[k].reset(j.z)
            }
        }

        private fun reset(pose: PersonPose) {
            torsoRoll.reset(pose.torsoRoll)
            headRoll.reset(pose.headRoll)
            yawSin.reset(sin(pose.facingYawOffset))
            yawCos.reset(cos(pose.facingYawOffset))
            leftArm.reset(pose.leftArmAngle)
            rightArm.reset(pose.rightArmAngle)
            leftForearm.reset(pose.leftForearmAngle)
            rightForearm.reset(pose.rightForearmAngle)
            leftThigh.reset(pose.leftThighAngle)
            rightThigh.reset(pose.rightThighAngle)
            leftShin.reset(pose.leftShinAngle)
            rightShin.reset(pose.rightShinAngle)
            if (pose.pose3d != null) {
                resetPose3d(pose.pose3d)
            }
        }

        fun filter(target: PersonPose, dt: Float): PersonPose {
            val ys = yawSin.filter(sin(target.facingYawOffset), dt)
            val yc = yawCos.filter(cos(target.facingYawOffset), dt)
            val previous3d = lastPose3d
            val filtered3d = target.pose3d?.let { p3d ->
                if (previous3d == null) {
                    resetPose3d(p3d)
                    p3d
                } else {
                    Pose3D(
                        joints = List(Pose3DReadback.JOINT_COUNT) { k ->
                            val j = p3d.joints[k]
                            if (j.confidence >= 0.25f) {
                                Joint3D(jointX[k].filter(j.x, dt), jointY[k].filter(j.y, dt), jointZ[k].filter(j.z, dt), j.confidence)
                            } else {
                                previous3d.joints[k].copy(confidence = j.confidence)
                            }
                        },
                        torsoPitch = torsoPitch3d.filter(p3d.torsoPitch, dt),
                        headYaw = headYaw3d.filter(p3d.headYaw, dt),
                        headPitch = headPitch3d.filter(p3d.headPitch, dt),
                    )
                }
            } ?: previous3d
            lastPose3d = filtered3d
            return PersonPose(
                torsoRoll = torsoRoll.filter(target.torsoRoll, dt),
                headRoll = headRoll.filter(target.headRoll, dt),
                facingYawOffset = atan2(ys, yc),
                leftArmAngle = leftArm.filter(target.leftArmAngle, dt),
                rightArmAngle = rightArm.filter(target.rightArmAngle, dt),
                leftForearmAngle = leftForearm.filter(target.leftForearmAngle, dt),
                rightForearmAngle = rightForearm.filter(target.rightForearmAngle, dt),
                leftThighAngle = leftThigh.filter(target.leftThighAngle, dt),
                rightThighAngle = rightThigh.filter(target.rightThighAngle, dt),
                leftShinAngle = leftShin.filter(target.leftShinAngle, dt),
                rightShinAngle = rightShin.filter(target.rightShinAngle, dt),
                pose3d = filtered3d,
            )
        }
    }

    private data class Track(
        val id: Int,
        val slot: Int,
        var observed: Vector3,
        var display: Vector3,
        var displayScale: Vector3,
        var displayRotation: Quat,
        var displayPose: PersonPose,
        val poseFilter: PoseFilterBank,
        var velocity: Vector3,
        var lastSeenMs: Long,
        var pendingDepth: DepthConfirmation? = null,
    )

    private data class DepthConfirmation(val position: Vector3, val frames: Int)
    private data class PairCandidate(val trackIdx: Int, val obsIdx: Int, val effectiveCost: Float, val depthJump: Boolean)

    private val tracks = mutableListOf<Track>()
    private var nextId = 1

    private fun sameRay(head: Vector3, a: Vector3, b: Vector3, minCos: Float): Boolean {
        val ax = a.x - head.x
        val ay = a.y - head.y
        val az = a.z - head.z
        val bx = b.x - head.x
        val by = b.y - head.y
        val bz = b.z - head.z
        val aLenSq = ax * ax + ay * ay + az * az
        val bLenSq = bx * bx + by * by + bz * bz
        if (aLenSq <= 0.04f || bLenSq <= 0.04f) return false
        val dot = ax * bx + ay * by + az * bz
        return dot > 0f && (dot * dot) > (minCos * minCos) * aLenSq * bLenSq
    }

    private fun isSameRayDuplicate(head: Vector3, a: Vector3, b: Vector3): Boolean {
        if (!sameRay(head, a, b, 0.9975f)) return false
        val ax = a.x - head.x
        val ay = a.y - head.y
        val az = a.z - head.z
        val bx = b.x - head.x
        val by = b.y - head.y
        val bz = b.z - head.z
        val aLenSq = ax * ax + ay * ay + az * az
        val bLenSq = bx * bx + by * by + bz * bz
        if (aLenSq <= 0.04f || bLenSq <= 0.04f) return false
        val dot = ax * bx + ay * by + az * bz
        val perpSq = (bLenSq - (dot * dot) / aLenSq).coerceAtLeast(0f)
        return perpSq < 0.28f * 0.28f
    }

    fun update(
        rawObservations: List<PersonObservation>,
        nowMs: Long,
        headPosition: Vector3? = null,
    ): List<TrackedPerson> {
        val observations = rawObservations.take(MAX_PEOPLE)
        tracks.removeAll { nowMs - it.lastSeenMs > EXPIRE_MS }

        val candidates = buildList {
            for (i in tracks.indices) {
                val track = tracks[i]
                val seconds = ((nowMs - track.lastSeenMs) / 1000f).coerceIn(0f, 0.25f)
                val predicted = track.observed + track.velocity * seconds
                val toPred = headPosition?.let { predicted - it }
                val rayLen = toPred?.let { sqrt(it.x * it.x + it.y * it.y + it.z * it.z) } ?: 0f
                val hasRay = headPosition != null && rayLen > 0.2f
                val rx = if (hasRay) toPred!!.x / rayLen else 0f
                val ry = if (hasRay) toPred!!.y / rayLen else 0f
                val rz = if (hasRay) toPred!!.z / rayLen else 0f
                for (j in observations.indices) {
                    val d = observations[j].position - predicted
                    val distanceSq = d.x * d.x + d.y * d.y + d.z * d.z
                    if (hasRay) {
                        val radial = d.x * rx + d.y * ry + d.z * rz
                        val perpSq = (distanceSq - radial * radial).coerceAtLeast(0f)
                        if (distanceSq <= 0.85f * 0.85f || (abs(radial) <= 1.10f && perpSq <= 0.30f * 0.30f)) {
                            add(PairCandidate(i, j, perpSq + 0.25f * radial * radial, abs(radial) > DEPTH_JUMP_METERS))
                        }
                    } else if (distanceSq <= 0.85f * 0.85f) {
                        add(PairCandidate(i, j, distanceSq, false))
                    }
                }
            }
        }.sortedWith(compareBy<PairCandidate> { it.depthJump }.thenBy { it.effectiveCost })

        val trackMatched = arrayOfNulls<PairCandidate>(tracks.size)
        val obsPaired = BooleanArray(observations.size)
        for (pair in candidates) {
            if (trackMatched[pair.trackIdx] != null || obsPaired[pair.obsIdx]) continue
            trackMatched[pair.trackIdx] = pair
            obsPaired[pair.obsIdx] = true
        }

        val seen = mutableListOf<Track>()
        for (i in tracks.indices) {
            val match = trackMatched[i]
            val track = tracks[i]
            if (match == null) {
                track.pendingDepth = null
                val age = nowMs - track.lastSeenMs
                if (track.displayPose.pose3d != null && age <= AVATAR_HOLD_MS) {
                    // Keep the last rendered 3D pose and position during a brief depth or detection dropout.
                    seen.add(track)
                } else if (age <= HOLD_MS) {
                    val occludedByObs = observations.any { obs ->
                        val dx = obs.position.x - track.display.x
                        val dz = obs.position.z - track.display.z
                        (dx * dx + dz * dz < 0.55f * 0.55f) ||
                            (headPosition != null && sameRay(headPosition, track.display, obs.position, 0.985f))
                    }
                    if (!occludedByObs) {
                        seen.add(track)
                    }
                }
                continue
            }
            val obs = observations[match.obsIdx]
            val next = obs.position
            if (match.depthJump) {
                val previous = track.pendingDepth
                val frames = previous?.let {
                    val delta = next - it.position
                    val distanceSquared = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z
                    if (distanceSquared <= DEPTH_CONFIRMATION_RADIUS * DEPTH_CONFIRMATION_RADIUS) it.frames + 1 else 1
                } ?: 1
                if (frames < DEPTH_CONFIRMATION_FRAMES) {
                    track.pendingDepth = DepthConfirmation(next, frames)
                    track.velocity = Vector3.ZERO
                    seen.add(track)
                    continue
                }
            }
            track.pendingDepth = null
            val seconds = ((nowMs - track.lastSeenMs) / 1000f).coerceIn(0.033f, 0.45f)
            val rawVelocity = (next - track.observed) * (1f / seconds)
            val speedSq = rawVelocity.x * rawVelocity.x + rawVelocity.y * rawVelocity.y + rawVelocity.z * rawVelocity.z
            val velocity = if (speedSq > 9f) rawVelocity * (3f / sqrt(speedSq)) else rawVelocity
            track.velocity = if (match.depthJump || nowMs - track.lastSeenMs > 200) {
                Vector3.ZERO
            } else {
                track.velocity * 0.35f + velocity * 0.65f
            }
            val diff = next - track.display
            val disp = sqrt(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z)
            val velSpeed = sqrt(
                track.velocity.x * track.velocity.x +
                    track.velocity.y * track.velocity.y +
                    track.velocity.z * track.velocity.z,
            )
            // Suppress jitter when stationary while reacting promptly to real motion.
            val dispAlpha = ((disp - 0.025f) / 0.12f).coerceIn(0f, 1f) * 0.47f + 0.48f
            val speedAlpha = ((velSpeed - 0.25f) / 0.45f).coerceIn(0f, 1f) * 0.44f + 0.48f
            val alpha = minOf(maxOf(dispAlpha, speedAlpha), 0.16f / disp.coerceAtLeast(0.16f))
            track.display = track.display * (1f - alpha) + next * alpha
            val scaleTarget = if (track.displayPose.pose3d != null && obs.pose.pose3d?.rabbitTorsoScale() == null) {
                track.displayScale
            } else {
                obs.scale
            }
            val limitedScale = Vector3(
                scaleTarget.x.coerceIn(track.displayScale.x * 0.88f, track.displayScale.x * 1.12f),
                scaleTarget.y.coerceIn(track.displayScale.y * 0.88f, track.displayScale.y * 1.12f),
                scaleTarget.z.coerceIn(track.displayScale.z * 0.88f, track.displayScale.z * 1.12f),
            )
            track.displayScale = track.displayScale * 0.70f + limitedScale * 0.30f
            val poseDt = ((nowMs - track.lastSeenMs) / 1000f).coerceIn(1f / 120f, 0.25f)
            track.displayPose = track.poseFilter.filter(obs.pose, poseDt)
            track.displayRotation = obs.rotation
            track.observed = next
            track.lastSeenMs = nowMs
            seen.add(track)
        }

        val occupied = seen.mapTo(mutableSetOf()) { it.slot }
        for (j in observations.indices) {
            if (obsPaired[j]) continue
            val obs = observations[j]
            if (headPosition != null && seen.any { isSameRayDuplicate(headPosition, it.display, obs.position) }) {
                continue
            }
            val free = (0 until MAX_PEOPLE).firstOrNull { slot -> tracks.none { it.slot == slot } }
            val slot = free ?: (0 until MAX_PEOPLE).firstOrNull { it !in occupied } ?: break
            tracks.removeAll { it.slot == slot }
            val born = Track(
                nextId++,
                slot,
                obs.position,
                obs.position,
                obs.scale,
                obs.rotation,
                obs.pose,
                PoseFilterBank(obs.pose),
                Vector3.ZERO,
                nowMs,
            )
            tracks.add(born)
            occupied.add(slot)
            seen.add(born)
        }
        return seen.sortedBy { it.slot }.map { track ->
            var pos = track.display
            var outVelocity = Vector3.ZERO
            if (track.lastSeenMs == nowMs) {
                val vx = track.velocity.x
                val vy = track.velocity.y
                val vz = track.velocity.z
                val speed = sqrt(vx * vx + vy * vy + vz * vz)
                if (speed > 0.20f) {
                    val ramp = ((speed - 0.20f) / 0.30f).coerceIn(0f, 1f)
                    val leadScale = (speed * 0.065f * ramp).coerceAtMost(0.26f) / speed
                    pos = Vector3(
                        track.display.x + vx * leadScale,
                        track.display.y + vy * leadScale,
                        track.display.z + vz * leadScale,
                    )
                    outVelocity = Vector3(vx * ramp, vy * ramp, vz * ramp)
                }
            }
            TrackedPerson(
                track.id,
                track.slot,
                pos,
                track.displayScale,
                track.displayRotation,
                track.displayPose,
                outVelocity,
            )
        }
    }
}
