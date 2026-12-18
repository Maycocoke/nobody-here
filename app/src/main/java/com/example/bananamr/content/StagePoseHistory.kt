package com.example.bananamr.content

import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

internal data class HeadPose(val position: Vector3, val rotation: Quat)

/** Thread-safe ring buffer of recent HMD poses for capture-time camera-to-Stage reprojection. */
internal class StagePoseHistory(private val capacity: Int = 128) {
    private data class Sample(val timeNs: Long, val pose: HeadPose)

    private val lock = Any()
    private val samples = ArrayList<Sample>(capacity)

    fun record(timeNs: Long, position: Vector3, rotation: Quat) {
        if (!isFinite(position) || !isFinite(rotation)) return
        val normalized = normalizeQuat(rotation)
        synchronized(lock) {
            if (samples.isNotEmpty() && timeNs <= samples.last().timeNs) return
            if (samples.size >= capacity) samples.removeAt(0)
            samples.add(Sample(timeNs, HeadPose(position, normalized)))
        }
    }

    fun at(queryTimeNs: Long): HeadPose? = synchronized(lock) {
        if (samples.isEmpty()) return null
        val first = samples.first()
        if (queryTimeNs <= first.timeNs) return first.pose
        val last = samples.last()
        if (queryTimeNs >= last.timeNs) return last.pose

        var lo = 0
        var hi = samples.lastIndex
        while (lo + 1 < hi) {
            val mid = (lo + hi) ushr 1
            if (samples[mid].timeNs <= queryTimeNs) lo = mid else hi = mid
        }
        val a = samples[lo]
        val b = samples[hi]
        val span = (b.timeNs - a.timeNs).coerceAtLeast(1L)
        val t = ((queryTimeNs - a.timeNs).toDouble() / span.toDouble()).toFloat().coerceIn(0f, 1f)
        return HeadPose(
            position = lerpVec3(a.pose.position, b.pose.position, t),
            rotation = nlerpQuat(a.pose.rotation, b.pose.rotation, t),
        )
    }

    fun clear() = synchronized(lock) {
        samples.clear()
    }
}

internal fun rotateVector(q: Quat, v: Vector3): Vector3 {
    val tx = 2f * (q.y * v.z - q.z * v.y)
    val ty = 2f * (q.z * v.x - q.x * v.z)
    val tz = 2f * (q.x * v.y - q.y * v.x)
    return Vector3(
        v.x + q.w * tx + (q.y * tz - q.z * ty),
        v.y + q.w * ty + (q.z * tx - q.x * tz),
        v.z + q.w * tz + (q.x * ty - q.y * tx),
    )
}

internal fun cameraPointToStage(headPose: HeadPose, cameraPoint: Vector3): Vector3 =
    headPose.position + rotateVector(headPose.rotation, cameraPoint)

internal fun yawFacingHead(targetWorld: Vector3, headWorld: Vector3): Quat {
    val dx = headWorld.x - targetWorld.x
    val dz = headWorld.z - targetWorld.z
    if (dx * dx + dz * dz < 1e-6f) return Quat.identity()
    val halfYaw = 0.5f * atan2(dx, dz)
    return Quat(0f, sin(halfYaw), 0f, cos(halfYaw))
}

internal fun quatFromAxisX(angleRad: Float): Quat {
    val half = 0.5f * angleRad
    return Quat(sin(half), 0f, 0f, cos(half))
}

internal fun quatFromAxisY(angleRad: Float): Quat {
    val half = 0.5f * angleRad
    return Quat(0f, sin(half), 0f, cos(half))
}

internal fun quatFromAxisZ(angleRad: Float): Quat {
    val half = 0.5f * angleRad
    return Quat(0f, 0f, sin(half), cos(half))
}

internal fun quatConjugate(q: Quat): Quat = Quat(-q.x, -q.y, -q.z, q.w)

internal fun quatFromAxisAngle(axis: Vector3, angleRad: Float): Quat {
    val len = sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z)
    if (len < 1e-6f) return Quat.identity()
    val half = 0.5f * angleRad
    val s = sin(half) / len
    return Quat(axis.x * s, axis.y * s, axis.z * s, cos(half))
}

internal fun quatMultiply(a: Quat, b: Quat): Quat = normalizeQuat(
    Quat(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    ),
)

private fun lerpVec3(a: Vector3, b: Vector3, t: Float) =
    Vector3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t)

private fun nlerpQuat(a: Quat, b: Quat, t: Float): Quat {
    val dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
    val sign = if (dot < 0f) -1f else 1f
    return normalizeQuat(
        Quat(
            a.x + (sign * b.x - a.x) * t,
            a.y + (sign * b.y - a.y) * t,
            a.z + (sign * b.z - a.z) * t,
            a.w + (sign * b.w - a.w) * t,
        ),
    )
}

private fun normalizeQuat(q: Quat): Quat {
    val len = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if (len < 1e-6f) return Quat.identity()
    val inv = 1f / len
    return Quat(q.x * inv, q.y * inv, q.z * inv, q.w * inv)
}

private fun isFinite(v: Vector3) = v.x.isFinite() && v.y.isFinite() && v.z.isFinite()

private fun isFinite(q: Quat) = q.x.isFinite() && q.y.isFinite() && q.z.isFinite() && q.w.isFinite()
