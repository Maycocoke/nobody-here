package com.example.bananamr

import com.example.bananamr.content.Joint3D
import com.example.bananamr.content.MAX_PEOPLE
import com.example.bananamr.content.PeopleTracker
import com.example.bananamr.content.PersonObservation
import com.example.bananamr.content.PersonPose
import com.example.bananamr.content.Pose3D
import com.example.bananamr.content.Pose3DReadback
import com.pico.spatial.core.math.Vector3
import kotlin.math.PI
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PeopleTrackerTest {
    private fun obs(x: Float, scale: Vector3 = Vector3(1f, 1f, 1f)) =
        PersonObservation(Vector3(x, 0f, -2f), scale)

    @Test
    fun crossingWithReorderedDetectionsKeepsMovingTrackIds() {
        val tracker = PeopleTracker()
        val initial = tracker.update(listOf(obs(-.6f), obs(.6f), obs(1.7f)), 0)
        val leftId = initial[0].id
        val rightId = initial[1].id
        val stationaryId = initial[2].id
        tracker.update(listOf(obs(.36f), obs(1.7f), obs(-.36f)), 100)
        tracker.update(listOf(obs(.12f), obs(-.12f), obs(1.7f)), 200)
        tracker.update(listOf(obs(1.7f), obs(-.12f), obs(.12f)), 300)
        val crossed = tracker.update(listOf(obs(-.36f), obs(.36f), obs(1.7f)), 400).associateBy { it.id }
        assertEquals(3, crossed.size)
        assertTrue(crossed.getValue(leftId).position.x > .15f)
        assertTrue(crossed.getValue(rightId).position.x < -.15f)
        assertEquals(1.7f, crossed.getValue(stationaryId).position.x, .001f)
    }

    @Test
    fun holdsBriefDropoutThenHidesAndExpiresId() {
        val tracker = PeopleTracker()
        val original = tracker.update(listOf(obs(0f)), 0).single()
        // Brief 60ms dropout stays visible (<= 80ms hold)
        assertEquals(original.id, tracker.update(emptyList(), 60).single().id)
        // Missing > 80ms hides the model
        assertTrue(tracker.update(emptyList(), 150).isEmpty())
        // Reappearing within 600ms keeps the same ID
        assertEquals(original.id, tracker.update(listOf(obs(.1f)), 450).single().id)
        assertTrue(tracker.update(emptyList(), 750).isEmpty())
        // After > 600ms unseen, ID expires
        assertNotEquals(original.id, tracker.update(listOf(obs(.1f)), 1100).single().id)
    }

    @Test
    fun keepsTrackIdAndSuppressesDuplicateAcrossSameRayDepthJump() {
        val tracker = PeopleTracker()
        val head = Vector3.ZERO
        val nearObs = PersonObservation(Vector3(0.4f, -0.2f, -2.0f), Vector3(1f, 1f, 1f))
        val first = tracker.update(listOf(nearObs), 0, head).single()

        // Same viewing ray from origin (scaled 1.45x farther along depth) should match the existing track, not spawn a second rabbit.
        val jumpedObs = PersonObservation(Vector3(0.58f, -0.29f, -2.9f), Vector3(1f, 1f, 1f))
        val sameRayDuplicate = PersonObservation(Vector3(0.41f, -0.205f, -2.05f), Vector3(1f, 1f, 1f))
        val updated = tracker.update(listOf(jumpedObs, sameRayDuplicate), 40, head)
        assertEquals(1, updated.size)
        assertEquals(first.id, updated.single().id)
    }

    @Test
    fun waitsForConsistentDepthAndMovesWithoutSnappingAfterConfirmation() {
        val tracker = PeopleTracker()
        val head = Vector3.ZERO
        val near = obs(0f)
        val far = near.copy(position = Vector3(0f, 0f, -2.9f))
        val original = tracker.update(listOf(near), 0, head).single()

        assertEquals(-2f, tracker.update(listOf(far), 33, head).single().position.z, .001f)
        tracker.update(listOf(near), 66, head)
        for (time in listOf(99L, 132L)) {
            val held = tracker.update(listOf(far), time, head).single()
            assertEquals(original.id, held.id)
            assertTrue(held.position.z > -2.1f)
        }
        val accepted = tracker.update(listOf(far), 165, head).single()
        assertEquals(original.id, accepted.id)
        assertTrue(accepted.position.z in -2.25f..-2.10f)
    }

    @Test
    fun tracksAdjacentCrowdPeopleWithoutSuppressingNeighborsAndClearsGhost() {
        val tracker = PeopleTracker()
        val head = Vector3.ZERO
        // Two shoulder-to-shoulder people 0.50m apart at 5m depth should both be tracked.
        val left = PersonObservation(Vector3(-0.25f, 0f, -5.0f), Vector3(1f, 1f, 1f))
        val right = PersonObservation(Vector3(0.25f, 0f, -5.0f), Vector3(1f, 1f, 1f))
        val crowd = tracker.update(listOf(left, right), 0, head)
        assertEquals(2, crowd.size)

        // When one track temporarily fails association due to a >1.2m depth jump on its ray,
        // the incoming observation on that same ray immediately clears the stale held ghost.
        val leftSame = PersonObservation(Vector3(-0.25f, 0f, -5.0f), Vector3(1f, 1f, 1f))
        val rightJumpedFar = PersonObservation(Vector3(0.32f, 0f, -6.4f), Vector3(1f, 1f, 1f))
        val next = tracker.update(listOf(leftSame, rightJumpedFar), 40, head)
        assertEquals(2, next.size)
    }

    @Test
    fun tracksUpToMaxPeopleAndSmoothsScale() {
        val tracker = PeopleTracker()
        val crowd = (0 until MAX_PEOPLE + 2).map { i ->
            obs((i - 4) * 0.9f, Vector3(0.8f, 0.9f, 0.8f))
        }
        val first = tracker.update(crowd, 0)
        assertEquals(MAX_PEOPLE, first.size)
        assertEquals(0.9f, first[0].scale.y, 0.001f)

        val grown = (0 until MAX_PEOPLE).map { i ->
            obs((i - 4) * 0.9f, Vector3(1.3f, 1.4f, 1.3f))
        }
        val smoothed = tracker.update(grown, 50)
        // Rate-limited target min(1.4, 0.9 * 1.12) = 1.008; EMA 0.70 * 0.9 + 0.30 * 1.008 = 0.9324
        assertEquals(0.9324f, smoothed[0].scale.y, 0.001f)

        val reacquired = tracker.update(grown, 300)
        assertEquals(0.9324f * 1.036f, reacquired[0].scale.y, 0.001f)
    }

    @Test
    fun smoothsPoseAnglesWithOneEuroAndWrapsYawShortestArc() {
        val tracker = PeopleTracker()
        val first = PersonObservation(
            Vector3(0f, 0f, -2f),
            Vector3(1f, 1f, 1f),
            pose = PersonPose(torsoRoll = 0f, headRoll = 0f, facingYawOffset = 2.9f, leftArmAngle = 0.25f, rightArmAngle = 0.25f),
        )
        tracker.update(listOf(first), 0)

        // Small jitter step (0.04 rad) vs large fast arm move (1.0 rad) over dt=50ms, plus +-pi yaw wrap.
        val second = PersonObservation(
            Vector3(0f, 0f, -2f),
            Vector3(1f, 1f, 1f),
            pose = PersonPose(torsoRoll = 0.04f, headRoll = 0.20f, facingYawOffset = -2.9f, leftArmAngle = 1.25f, rightArmAngle = 0.29f),
        )
        val smoothed = tracker.update(listOf(second), 50).single()
        val smallFraction = (smoothed.pose.rightArmAngle - 0.25f) / 0.04f
        val fastFraction = (smoothed.pose.leftArmAngle - 0.25f) / 1.00f
        assertTrue(smoothed.pose.torsoRoll > 0f && smoothed.pose.torsoRoll < 0.04f)
        assertTrue(smoothed.pose.leftArmAngle > 0.25f && smoothed.pose.leftArmAngle < 1.25f)
        assertTrue("Expected One-Euro fast move fraction ($fastFraction) > small jitter fraction ($smallFraction)", fastFraction > smallFraction)
        assertTrue(abs(smoothed.pose.facingYawOffset) > 2.9f)
    }

    @Test
    fun smoothsPose3dJointsAndTorsoPitchAcrossFrames() {
        val tracker = PeopleTracker()
        val joints0 = List(Pose3DReadback.JOINT_COUNT) { Joint3D(0f, 0f, 0f, 0.9f) }
        val joints1 = List(Pose3DReadback.JOINT_COUNT) { k ->
            if (k == 5) Joint3D(0.20f, 0.40f, 0.50f, 0.9f) else Joint3D(0f, 0f, 0f, 0.9f)
        }
        val first = PersonObservation(
            Vector3(0f, 0f, -2f),
            Vector3(1f, 1f, 1f),
            pose = PersonPose(pose3d = Pose3D(joints0, torsoPitch = 0f)),
        )
        val second = PersonObservation(
            Vector3(0f, 0f, -2f),
            Vector3(1f, 1f, 1f),
            pose = PersonPose(pose3d = Pose3D(joints1, torsoPitch = 0.20f)),
        )
        tracker.update(listOf(first), 0)
        val smoothed = tracker.update(listOf(second), 33).single()
        val p3d = smoothed.pose.pose3d!!
        assertTrue(p3d.torsoPitch > 0f && p3d.torsoPitch < 0.20f)
        assertTrue(p3d.joints[5].z > 0f && p3d.joints[5].z < 0.50f)
    }

    @Test
    fun holds3dForItsOwnTrackThroughMissingFramesAndResumesFiltering() {
        val tracker = PeopleTracker()
        val left = obs(-1f)
        val right = obs(1f)
        val initial = Pose3D(List(Pose3DReadback.JOINT_COUNT) { Joint3D(0f, 0f, 0f, .9f) })
        val next = initial.copy(torsoPitch = .4f)
        tracker.update(listOf(left.copy(pose = PersonPose(pose3d = initial)), right), 0)

        val held = tracker.update(listOf(right, left), 250)
        assertEquals(initial, held[0].pose.pose3d)
        assertNull(held[1].pose.pose3d)

        val resumed = tracker.update(listOf(left.copy(pose = PersonPose(pose3d = next)), right), 283)
        val pitch = checkNotNull(resumed[0].pose.pose3d).torsoPitch
        assertTrue(pitch > 0f && pitch < .4f)
        assertNull(resumed[1].pose.pose3d)
        assertNull(tracker.update(listOf(left), 1000).single().pose.pose3d)
    }

    @Test
    fun keepsRenderedAvatarDuringPositionDropoutAndHidesItAfterGracePeriod() {
        val tracker = PeopleTracker()
        val observation = obs(0f).copy(
            pose = PersonPose(pose3d = Pose3D(List(Pose3DReadback.JOINT_COUNT) { Joint3D(0f, 0f, 0f, .9f) })),
        )
        val initial = tracker.update(listOf(observation), 0, Vector3.ZERO).single()
        val contested = observation.copy(position = Vector3(0f, 0f, -3.5f), pose = PersonPose())
        val held = tracker.update(listOf(contested), 200, Vector3.ZERO).single()
        assertEquals(initial, held)
        assertTrue(tracker.update(emptyList(), 321, Vector3.ZERO).isEmpty())
        val reacquired = tracker.update(listOf(observation.copy(pose = PersonPose())), 450, Vector3.ZERO).single()
        assertEquals(initial.id, reacquired.id)
        assertEquals(initial.pose.pose3d, reacquired.pose.pose3d)
    }
}
