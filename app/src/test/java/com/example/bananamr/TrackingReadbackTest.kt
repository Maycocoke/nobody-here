package com.example.bananamr

import com.example.bananamr.content.Joint3D
import com.example.bananamr.content.MAX_PEOPLE
import com.example.bananamr.content.Pose3D
import com.example.bananamr.content.Pose3DReadback
import com.example.bananamr.content.ReplacementModel
import com.example.bananamr.content.TrackingReadback
import com.example.bananamr.content.YOLO_ANCHOR_COUNT
import com.example.bananamr.content.selectYoloCandidates
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class TrackingReadbackTest {
    @Test
    fun decodesMetricBoxesAndCountsCandidatesBeforeDepth() {
        val payload = FloatArray(TrackingReadback.VALUE_COUNT)
        // Slot 0: valid person at (-2.0m) with 0.6m x 1.65m bounding box + 11 full-body pose angles
        payload[0] = 0.88f
        payload[1] = 0.30f
        payload[2] = 0.10f
        payload[3] = -2.00f
        payload[4] = 0.60f
        payload[5] = 1.65f
        payload[6] = 0.18f
        payload[7] = -0.22f
        payload[8] = 0.55f
        payload[9] = 1.40f
        payload[10] = 0.35f
        payload[11] = 1.85f
        payload[12] = 0.55f
        payload[13] = 0.25f
        payload[14] = -0.10f
        payload[15] = 0.30f
        payload[16] = 0.05f
        // Slot 1: score below threshold (filtered)
        payload[17] = 0.20f
        payload[18] = 0.50f
        payload[19] = 0.10f
        payload[20] = -2.00f
        payload[21] = 0.60f
        payload[22] = 1.65f
        payload[TrackingReadback.VALUE_COUNT - 2] = 3f
        payload[TrackingReadback.VALUE_COUNT - 1] = 2f

        val readback = TrackingReadback.decode(payload)
        assertEquals(3, readback.candidateCount)
        assertEquals(2, readback.depthCount)
        assertEquals(1, readback.observations.size)
        val obs = readback.observations.single()
        assertEquals(-1.98f, obs.position.z, 0.001f)
        assertEquals(0.60f * 1.16f / 0.744f, obs.scale.x, 0.001f)
        assertEquals(1.65f * 1.12f / 1.815f, obs.scale.y, 0.001f)
        assertEquals(0.18f, obs.pose.torsoRoll, 0.001f)
        assertEquals(-0.22f, obs.pose.headRoll, 0.001f)
        assertEquals(0.55f, obs.pose.facingYawOffset, 0.001f)
        assertEquals(1.40f, obs.pose.leftArmAngle, 0.001f)
        assertEquals(0.35f, obs.pose.rightArmAngle, 0.001f)
        assertEquals(1.85f, obs.pose.leftForearmAngle, 0.001f)
        assertEquals(0.55f, obs.pose.rightForearmAngle, 0.001f)
        assertEquals(0.25f, obs.pose.leftThighAngle, 0.001f)
        assertEquals(-0.10f, obs.pose.rightThighAngle, 0.001f)
        assertEquals(0.30f, obs.pose.leftShinAngle, 0.001f)
        assertEquals(0.05f, obs.pose.rightShinAngle, 0.001f)
    }

    @Test
    fun rejectsOldPayloadAndInvalidDiagnosticCount() {
        assertThrows(IllegalArgumentException::class.java) { TrackingReadback.decode(FloatArray(14)) }
        assertThrows(IllegalArgumentException::class.java) {
            TrackingReadback.decode(FloatArray(TrackingReadback.VALUE_COUNT).apply {
                this[TrackingReadback.VALUE_COUNT - 2] = MAX_PEOPLE + 0.5f
            })
        }
    }

    @Test
    fun selectsTopEightDistinctYoloPeopleWithNms() {
        val output = FloatArray(5 * YOLO_ANCHOR_COUNT)
        fun put(index: Int, cx: Float, cy: Float, w: Float, h: Float, score: Float) {
            output[index] = cx
            output[YOLO_ANCHOR_COUNT + index] = cy
            output[2 * YOLO_ANCHOR_COUNT + index] = w
            output[3 * YOLO_ANCHOR_COUNT + index] = h
            output[4 * YOLO_ANCHOR_COUNT + index] = score
        }
        for (i in 0 until 10) {
            put(i * 10, 20f + i * 30f, 160f, 24f, 140f, 0.92f - i * 0.04f)
        }
        // Duplicate overlapping anchor 0
        put(5, 21f, 161f, 24f, 140f, 0.89f)

        val selected = selectYoloCandidates(output)
        assertEquals(MAX_PEOPLE, selected.size)
        assertEquals(0.92f, selected.first().score, 0.001f)
        assertEquals(0.64f, selected.last().score, 0.001f)
    }

    @Test
    fun scalesPenguinGenerouslyForHumanCoverage() {
        val payload = FloatArray(TrackingReadback.VALUE_COUNT)
        payload[0] = 0.90f
        payload[1] = 0.0f
        payload[2] = 0.0f
        payload[3] = -2.0f
        payload[4] = 1.20f
        payload[5] = 1.70f
        payload[TrackingReadback.VALUE_COUNT - 2] = 1f
        payload[TrackingReadback.VALUE_COUNT - 1] = 1f

        val obs = TrackingReadback.decode(payload, ReplacementModel.PENGUIN).observations.single()
        val expected = 1.70f * 1.12f / 1.80f
        assertEquals(-1.98f, obs.position.z, 0.001f)
        assertEquals(expected, obs.scale.x, 0.001f)
        assertEquals(expected, obs.scale.y, 0.001f)
        assertEquals(expected, obs.scale.z, 0.001f)
    }

    @Test
    fun anchorsRabbitTorsoCenterPivotAndKeepsUniformScaleUnderDistortedBox() {
        val payload = FloatArray(TrackingReadback.VALUE_COUNT)
        payload[0] = 0.90f
        payload[1] = 0.0f
        payload[2] = 0.10f
        payload[3] = -2.0f
        payload[4] = 1.40f
        payload[5] = 1.80f
        payload[TrackingReadback.VALUE_COUNT - 2] = 1f
        payload[TrackingReadback.VALUE_COUNT - 1] = 1f

        val obs = TrackingReadback.decode(payload, ReplacementModel.RABBIT).observations.single()
        val sy = 1.20f
        assertEquals(sy * 1.12f, obs.scale.x, 0.001f)
        assertEquals(sy, obs.scale.y, 0.001f)
        assertEquals(sy * 1.08f, obs.scale.z, 0.001f)
        assertEquals(0.10f, obs.position.y, 0.001f)
        assertEquals(-1.98f, obs.position.z, 0.001f)
    }

    @Test
    fun scalesRabbitFromMetricShouldersAndHipsDespiteOversizedDetectionBox() {
        val payload = FloatArray(TrackingReadback.VALUE_COUNT)
        payload[0] = 0.90f
        payload[3] = -3f
        payload[4] = 2f
        payload[5] = 4f
        payload[TrackingReadback.VALUE_COUNT - 2] = 1f
        payload[TrackingReadback.VALUE_COUNT - 1] = 1f
        val joints = MutableList(Pose3DReadback.JOINT_COUNT) { Joint3D(0f, 0f, 0f, 0f) }
        joints[1] = Joint3D(0.2f, 0.50f, 0f, 0.9f)
        joints[2] = Joint3D(-0.2f, 0.50f, 0f, 0.9f)
        joints[7] = Joint3D(0.1f, 0f, 0f, 0.9f)
        joints[8] = Joint3D(-0.1f, 0f, 0f, 0.9f)

        val observation = TrackingReadback.decode(payload, ReplacementModel.RABBIT, 0 to Pose3D(joints))
            .observations.single()
        assertEquals(0.50f / 0.623f, observation.scale.y, 0.001f)
    }

    @Test
    fun attachesPose3dOnlyToMatchingRawSlot() {
        val payload = FloatArray(TrackingReadback.VALUE_COUNT)
        payload[0] = 0.85f; payload[3] = -2.0f; payload[4] = 0.6f; payload[5] = 1.7f
        payload[17] = 0.90f; payload[20] = -1.8f; payload[21] = 0.6f; payload[22] = 1.7f
        payload[TrackingReadback.VALUE_COUNT - 2] = 2f
        payload[TrackingReadback.VALUE_COUNT - 1] = 2f

        val pose3d = Pose3D(List(Pose3DReadback.JOINT_COUNT) { Joint3D(0.1f, 0.2f, 0.3f, 0.9f) }, torsoPitch = 0.15f)
        val decoded = TrackingReadback.decode(payload, ReplacementModel.RABBIT, 1 to pose3d)
        assertEquals(2, decoded.observations.size)
        assertEquals(null, decoded.observations[0].pose.pose3d)
        assertEquals(0.15f, decoded.observations[1].pose.pose3d!!.torsoPitch, 1e-4f)
    }
}
