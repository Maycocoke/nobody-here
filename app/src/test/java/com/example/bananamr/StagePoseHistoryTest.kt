package com.example.bananamr

import com.example.bananamr.content.HeadPose
import com.example.bananamr.content.StagePoseHistory
import com.example.bananamr.content.cameraPointToStage
import com.example.bananamr.content.rotateVector
import com.example.bananamr.content.yawFacingHead
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class StagePoseHistoryTest {
    @Test
    fun rotatesCameraPointIntoStageSpaceAtCapturePose() {
        // 90 degrees left yaw around +Y: +Y sin(45 deg), w cos(45 deg)
        val half = sqrt(0.5f)
        val yawLeft90 = Quat(0f, half, 0f, half)
        val rotated = rotateVector(yawLeft90, Vector3(0f, 0f, -2f))
        assertEquals(-2f, rotated.x, 0.001f)
        assertEquals(0f, rotated.y, 0.001f)
        assertEquals(0f, rotated.z, 0.001f)

        val stage = cameraPointToStage(HeadPose(Vector3(1f, 1.6f, 0.5f), yawLeft90), Vector3(0f, 0f, -2f))
        assertEquals(-1f, stage.x, 0.001f)
        assertEquals(1.6f, stage.y, 0.001f)
        assertEquals(0.5f, stage.z, 0.001f)

        val facing = yawFacingHead(stage, Vector3(1f, 1.6f, 0.5f))
        val forward = rotateVector(facing, Vector3(0f, 0f, 1f))
        assertEquals(1f, forward.x, 0.001f)
        assertEquals(0f, forward.y, 0.001f)
        assertEquals(0f, forward.z, 0.001f)
    }

    @Test
    fun interpolatesBetweenRecordedPoses() {
        val history = StagePoseHistory(capacity = 8)
        assertNull(history.at(1000L))
        history.record(100_000_000L, Vector3(0f, 1.5f, 0f), Quat.identity())
        val half = sqrt(0.5f)
        history.record(200_000_000L, Vector3(2f, 1.5f, 0f), Quat(0f, half, 0f, half))

        val mid = history.at(150_000_000L)
        assertNotNull(mid)
        assertEquals(1f, mid!!.position.x, 0.001f)
        val midForward = rotateVector(mid.rotation, Vector3(0f, 0f, -1f))
        assertEquals(-half, midForward.x, 0.01f)
        assertEquals(-half, midForward.z, 0.01f)
    }
}
