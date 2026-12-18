package com.example.bananamr.content

import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

internal data class Joint3D(
    val x: Float,
    val y: Float,
    val z: Float,
    val confidence: Float,
)

/**
 * 13-joint hip-centered BlazePose 3D subset in camera-aligned meters (+X right, +Y up, +Z toward camera):
 * 0=Nose, 1=LSh, 2=RSh, 3=LEl, 4=REl, 5=LWr, 6=RWr, 7=LHip, 8=RHip, 9=LKnee, 10=RKnee, 11=LAnk, 12=RAnk.
 */
internal data class Pose3D(
    val joints: List<Joint3D>,
    val torsoPitch: Float = 0f,
    val headYaw: Float = 0f,
    val headPitch: Float = 0f,
)

internal fun Pose3D.rabbitTorsoScale(): Float? {
    val leftShoulder = joints[1]
    val rightShoulder = joints[2]
    val leftHip = joints[7]
    val rightHip = joints[8]
    if (minOf(leftShoulder.confidence, rightShoulder.confidence, leftHip.confidence, rightHip.confidence) < 0.45f) {
        return null
    }
    val x = (leftShoulder.x + rightShoulder.x - leftHip.x - rightHip.x) * 0.5f
    val y = (leftShoulder.y + rightShoulder.y - leftHip.y - rightHip.y) * 0.5f
    val z = (leftShoulder.z + rightShoulder.z - leftHip.z - rightHip.z) * 0.5f
    val torsoLength = sqrt(x * x + y * y + z * z)
    // rabbit.glb bind distance from Hips to the midpoint of both UpperArm joints.
    val rabbitTorsoLength = 0.623f
    return if (torsoLength in 0.25f..0.85f) (torsoLength / rabbitTorsoLength).coerceIn(0.55f, 1.20f) else null
}

internal fun Pose3D.torsoRotation(): Quat? {
    val leftShoulder = joints[1]
    val rightShoulder = joints[2]
    val leftHip = joints[7]
    val rightHip = joints[8]
    if (minOf(leftShoulder.confidence, rightShoulder.confidence, leftHip.confidence, rightHip.confidence) < 0.25f) {
        return null
    }
    val shoulderX = leftShoulder.x - rightShoulder.x
    val shoulderZ = leftShoulder.z - rightShoulder.z
    val torsoX = (leftShoulder.x + rightShoulder.x - leftHip.x - rightHip.x) * 0.5f
    val torsoY = (leftShoulder.y + rightShoulder.y - leftHip.y - rightHip.y) * 0.5f
    if (hypot(shoulderX, shoulderZ) < 0.08f || hypot(torsoX, torsoY) < 0.10f) return null
    val yaw = atan2(-shoulderZ, shoulderX)
    val roll = atan2(-torsoX, torsoY).coerceIn(-0.6f, 0.6f)
    return quatMultiply(quatFromAxisZ(roll), quatMultiply(quatFromAxisY(yaw), quatFromAxisX(torsoPitch)))
}

internal data class TwoBoneDirections(
    val upperDir: Vector3?,
    val lowerDir: Vector3?,
)

internal fun quatFromUnitVectors(from: Vector3, to: Vector3): Quat {
    val fLen = sqrt(from.x * from.x + from.y * from.y + from.z * from.z)
    val tLen = sqrt(to.x * to.x + to.y * to.y + to.z * to.z)
    if (fLen < 1e-6f || tLen < 1e-6f) return Quat.identity()
    val fx = from.x / fLen
    val fy = from.y / fLen
    val fz = from.z / fLen
    val tx = to.x / tLen
    val ty = to.y / tLen
    val tz = to.z / tLen
    val dot = fx * tx + fy * ty + fz * tz
    if (dot > 0.9999f) return Quat.identity()
    if (dot < -0.9999f) {
        val ortho = if (abs(fx) < 0.9f) Vector3(1f, 0f, 0f) else Vector3(0f, 1f, 0f)
        val ax = fy * ortho.z - fz * ortho.y
        val ay = fz * ortho.x - fx * ortho.z
        val az = fx * ortho.y - fy * ortho.x
        return quatFromAxisAngle(Vector3(ax, ay, az), PI.toFloat())
    }
    val cx = fy * tz - fz * ty
    val cy = fz * tx - fx * tz
    val cz = fx * ty - fy * tx
    val qw = 1f + dot
    val inv = 1f / sqrt(cx * cx + cy * cy + cz * cz + qw * qw)
    return Quat(cx * inv, cy * inv, cz * inv, qw * inv)
}

internal fun solve2BoneIk(
    joints: List<Joint3D>,
    rootIdx: Int,
    midIdx: Int,
    endIdx: Int,
    l1: Float,
    l2: Float,
    expUp: Float,
    expLo: Float,
    fallbackPole: Vector3,
    kpMin: Float = 0.25f,
): TwoBoneDirections {
    val vUp = segDeltaClamped(joints, rootIdx, midIdx, expUp, 0.03f, kpMin)
    val vLo = segDeltaClamped(joints, midIdx, endIdx, expLo, 0.03f, kpMin)
    if (vUp != null && vLo != null) {
        return TwoBoneDirections(normalizeVec(vUp), normalizeVec(vLo))
    }
    if (vUp != null) {
        return TwoBoneDirections(normalizeVec(vUp), null)
    }

    val direct = segDeltaClamped(joints, rootIdx, endIdx, expUp + expLo, 0.03f, kpMin)
        ?: return TwoBoneDirections(null, null)
    val rawD = lenVec(direct)
    if (rawD < 0.03f) return TwoBoneDirections(null, null)
    val targetDir = Vector3(direct.x / rawD, direct.y / rawD, direct.z / rawD)
    val scale = (l1 + l2) / (expUp + expLo)
    val d = (rawD * scale).coerceIn(abs(l1 - l2) + 0.02f, l1 + l2 - 0.005f)

    val fpDot = dotVec(fallbackPole, targetDir)
    val fpOrtho = Vector3(
        fallbackPole.x - targetDir.x * fpDot,
        fallbackPole.y - targetDir.y * fpDot,
        fallbackPole.z - targetDir.z * fpDot,
    )
    val poleDir = if (lenVec(fpOrtho) > 0.01f) {
        normalizeVec(fpOrtho)
    } else if (abs(targetDir.z) < 0.8f) {
        normalizeVec(
            Vector3(
                targetDir.x * targetDir.z,
                targetDir.y * targetDir.z,
                -1f + targetDir.z * targetDir.z,
            ),
        )
    } else {
        normalizeVec(
            Vector3(
                1f - targetDir.x * targetDir.x,
                -targetDir.y * targetDir.x,
                -targetDir.z * targetDir.x,
            ),
        )
    }

    val cosA = ((l1 * l1 + d * d - l2 * l2) / (2f * l1 * d)).coerceIn(-1f, 1f)
    val sinA = sqrt(max(0f, 1f - cosA * cosA))
    val upperDir = normalizeVec(
        Vector3(
            targetDir.x * cosA + poleDir.x * sinA,
            targetDir.y * cosA + poleDir.y * sinA,
            targetDir.z * cosA + poleDir.z * sinA,
        ),
    )
    val lowerDir = normalizeVec(
        Vector3(
            targetDir.x * d - upperDir.x * l1,
            targetDir.y * d - upperDir.y * l1,
            targetDir.z * d - upperDir.z * l1,
        ),
    )
    return TwoBoneDirections(upperDir, lowerDir)
}

private fun segDeltaClamped(
    joints: List<Joint3D>,
    idxA: Int,
    idxB: Int,
    expectedLenM: Float,
    minLen: Float,
    kpMin: Float,
): Vector3? {
    val a = joints.getOrNull(idxA) ?: return null
    val b = joints.getOrNull(idxB) ?: return null
    if (a.confidence < kpMin || b.confidence < kpMin) return null
    val dx = b.x - a.x
    val dy = b.y - a.y
    val rawDz = b.z - a.z
    val len2d = hypot(dx, dy)
    val foreshort = ((0.88f - len2d / expectedLenM) / 0.35f).coerceIn(0f, 1f)
    val zWeight = 0.15f + 0.85f * foreshort
    val maxDz = sqrt(max(0f, expectedLenM * expectedLenM - len2d * len2d)) * 1.15f + 0.06f
    val dz = (rawDz * zWeight).coerceIn(-maxDz, maxDz)
    val len = sqrt(dx * dx + dy * dy + dz * dz)
    if (len < minLen) return null
    return Vector3(dx, dy, dz)
}

private fun dotVec(a: Vector3, b: Vector3): Float = a.x * b.x + a.y * b.y + a.z * b.z

private fun lenVec(v: Vector3): Float = sqrt(v.x * v.x + v.y * v.y + v.z * v.z)

internal fun normalizeVec(v: Vector3): Vector3 {
    val len = lenVec(v)
    return if (len > 1e-6f) Vector3(v.x / len, v.y / len, v.z / len) else Vector3(0f, 1f, 0f)
}

internal object Pose3DReadback {
    const val JOINT_COUNT = 13
    const val HEADER_FLOATS = 5
    const val VALUE_COUNT = HEADER_FLOATS + JOINT_COUNT * 4

    fun decode(values: FloatArray): Pair<Int, Pose3D>? {
        if (values.size != VALUE_COUNT) return null
        if (!values.all { it.isFinite() }) return null
        val slotF = values[0]
        val conf = values[1]
        if (slotF < 0f || slotF >= MAX_PEOPLE.toFloat() || conf < 0.30f) return null
        val slot = slotF.toInt()
        if (slotF != slot.toFloat()) return null
        val torsoPitch = values[2].coerceIn(-0.55f, 0.55f)
        val headYaw = values[3].coerceIn(-0.85f, 0.85f)
        val headPitch = values[4].coerceIn(-0.55f, 0.55f)
        val joints = List(JOINT_COUNT) { k ->
            val b = HEADER_FLOATS + k * 4
            Joint3D(
                x = values[b],
                y = values[b + 1],
                z = values[b + 2],
                confidence = values[b + 3].coerceIn(0f, 1f),
            )
        }
        return slot to Pose3D(joints, torsoPitch, headYaw, headPitch)
    }
}
