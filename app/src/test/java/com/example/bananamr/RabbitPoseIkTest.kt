package com.example.bananamr

import com.example.bananamr.content.Joint3D
import com.example.bananamr.content.Pose3D
import com.example.bananamr.content.Pose3DReadback
import com.example.bananamr.content.quatFromUnitVectors
import com.example.bananamr.content.rotateVector
import com.example.bananamr.content.solve2BoneIk
import com.example.bananamr.content.torsoRotation
import com.pico.spatial.core.math.Vector3
import kotlin.math.abs
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RabbitPoseIkTest {
    private fun emptyJoints() = MutableList(Pose3DReadback.JOINT_COUNT) {
        Joint3D(0f, 0f, 0f, 0f)
    }

    @Test
    fun quatFromUnitVectorsHandlesIdentityOrthogonalAndAntiParallel() {
        val id = quatFromUnitVectors(Vector3(0f, 1f, 0f), Vector3(0f, 1f, 0f))
        val rotatedSame = rotateVector(id, Vector3(0f, 1f, 0f))
        assertEquals(1f, rotatedSame.y, 1e-4f)

        val ortho = quatFromUnitVectors(Vector3(0f, 1f, 0f), Vector3(0f, 0f, 1f))
        val rotatedFwd = rotateVector(ortho, Vector3(0f, 1f, 0f))
        assertEquals(0f, rotatedFwd.y, 1e-4f)
        assertEquals(1f, rotatedFwd.z, 1e-4f)

        val flip = quatFromUnitVectors(Vector3(0f, 1f, 0f), Vector3(0f, -1f, 0f))
        val rotatedDown = rotateVector(flip, Vector3(0f, 1f, 0f))
        assertEquals(-1f, rotatedDown.y, 1e-4f)
    }

    @Test
    fun torsoOrientationFollows3dShouldersAndRejectsUnreliableHips() {
        val joints = emptyJoints()
        joints[1] = Joint3D(0f, 0.5f, -0.2f, 0.9f)
        joints[2] = Joint3D(0f, 0.5f, 0.2f, 0.9f)
        joints[7] = Joint3D(0f, 0f, -0.1f, 0.9f)
        joints[8] = Joint3D(0f, 0f, 0.1f, 0.9f)
        val rotation = checkNotNull(Pose3D(joints).torsoRotation())
        val forward = rotateVector(rotation, Vector3(0f, 0f, 1f))
        assertEquals(1f, forward.x, 1e-4f)
        assertEquals(0f, forward.z, 1e-4f)

        joints[7] = joints[7].copy(confidence = 0f)
        assertNull(Pose3D(joints).torsoRotation())
    }

    @Test
    fun solve2BoneIkFollowsVisibleElbowAndReconstructsOccludedElbowWithPole() {
        val joints = emptyJoints()
        // Visible arm: Shoulder at (0.2, 0.5, 0), Elbow at (0.2, 0.3, -0.2), Wrist forward-up at (0.2, 0.4, -0.45)
        joints[1] = Joint3D(0.2f, 0.5f, 0f, 0.9f)
        joints[3] = Joint3D(0.2f, 0.3f, -0.2f, 0.9f)
        joints[5] = Joint3D(0.2f, 0.4f, -0.45f, 0.9f)

        val pole = Vector3(0.35f, -0.25f, -0.90f)
        val visible = solve2BoneIk(joints, 1, 3, 5, 0.313f, 0.260f, 0.28f, 0.25f, pole)
        assertNotNull(visible.upperDir)
        assertNotNull(visible.lowerDir)
        assertTrue(visible.upperDir!!.y < 0f && visible.upperDir!!.z < 0f)
        assertTrue(visible.lowerDir!!.y > 0f && visible.lowerDir!!.z < 0f)

        // Occluded elbow: low confidence on joint 3, hand reaching straight forward (+Z)
        joints[3] = Joint3D(0f, 0f, 0f, 0.05f)
        joints[5] = Joint3D(0.2f, 0.45f, 0.38f, 0.9f)
        val l1 = 0.313f
        val l2 = 0.260f
        val occluded = solve2BoneIk(joints, 1, 3, 5, l1, l2, 0.28f, 0.25f, Vector3(0f, -1f, 0f))
        val up = occluded.upperDir!!
        val lo = occluded.lowerDir!!
        assertEquals(1f, sqrt(up.x * up.x + up.y * up.y + up.z * up.z), 1e-3f)
        assertEquals(1f, sqrt(lo.x * lo.x + lo.y * lo.y + lo.z * lo.z), 1e-3f)
        // Elbow bends downward toward fallback pole (0, -1, 0): upper arm goes down-forward, forearm comes back up-forward.
        assertTrue(up.y < 0f && up.z > 0f)
        assertTrue(lo.y > 0f)
        val reachY = up.y * l1 + lo.y * l2
        assertTrue(abs(reachY) < 0.15f)
    }

    @Test
    fun pose3dReadbackDecodesValidAndRejectsInvalidSlots() {
        val invalid = FloatArray(Pose3DReadback.VALUE_COUNT)
        invalid[0] = -1f
        assertNull(Pose3DReadback.decode(invalid))

        val payload = FloatArray(Pose3DReadback.VALUE_COUNT)
        payload[0] = 2f
        payload[1] = 0.91f
        payload[2] = 0.22f
        payload[3] = -0.30f
        payload[4] = 0.12f
        payload[5 + 1 * 4 + 1] = 0.52f
        payload[5 + 1 * 4 + 3] = 0.95f
        val decoded = Pose3DReadback.decode(payload)
        assertNotNull(decoded)
        assertEquals(2, decoded!!.first)
        assertEquals(0.22f, decoded.second.torsoPitch, 1e-4f)
        assertEquals(-0.30f, decoded.second.headYaw, 1e-4f)
        assertEquals(0.52f, decoded.second.joints[1].y, 1e-4f)
        assertEquals(0.95f, decoded.second.joints[1].confidence, 1e-4f)
    }
}
