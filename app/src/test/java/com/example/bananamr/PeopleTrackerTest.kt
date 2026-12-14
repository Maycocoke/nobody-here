package com.example.bananamr

import com.example.bananamr.content.MAX_PEOPLE
import com.example.bananamr.content.PeopleTracker
import com.example.bananamr.content.PersonObservation
import com.example.bananamr.content.PersonPose
import com.pico.spatial.core.math.Vector3
import kotlin.math.PI
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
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
        // Brief 100ms dropout stays visible (<= 250ms hold)
        assertEquals(original.id, tracker.update(emptyList(), 100).single().id)
        // Missing > 250ms hides the model
        assertTrue(tracker.update(emptyList(), 300).isEmpty())
        // Reappearing within 600ms keeps the same ID
        assertEquals(original.id, tracker.update(listOf(obs(.1f)), 450).single().id)
        assertTrue(tracker.update(emptyList(), 750).isEmpty())
        // After > 600ms unseen, ID expires
        assertNotEquals(original.id, tracker.update(listOf(obs(.1f)), 1100).single().id)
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
        // Rate-limited target min(1.4, 0.9 * 1.22) = 1.098; EMA 0.78 * 0.9 + 0.22 * 1.098 = 0.94356
        assertEquals(0.94356f, smoothed[0].scale.y, 0.001f)

        // Gap > 200ms snaps directly to the new scale
        val snapped = tracker.update(grown, 300)
        assertEquals(1.4f, snapped[0].scale.y, 0.001f)
    }

    @Test
    fun smoothsPoseAnglesAcrossFramesAndWrapsYawShortestArc() {
        val tracker = PeopleTracker()
        val first = PersonObservation(
            Vector3(0f, 0f, -2f),
            Vector3(1f, 1f, 1f),
            pose = PersonPose(torsoRoll = 0f, headRoll = 0f, facingYawOffset = 2.9f, leftArmAngle = 0.25f, rightArmAngle = 0.25f),
        )
        tracker.update(listOf(first), 0)

        // Turning across +-pi boundary (-2.9 rad is only +0.483 rad from +2.9 rad, not -5.8 rad)
        val second = PersonObservation(
            Vector3(0f, 0f, -2f),
            Vector3(1f, 1f, 1f),
            pose = PersonPose(torsoRoll = 0.20f, headRoll = 0.20f, facingYawOffset = -2.9f, leftArmAngle = 1.25f, rightArmAngle = 0.25f),
        )
        val smoothed = tracker.update(listOf(second), 50).single()
        assertEquals(0.09f, smoothed.pose.torsoRoll, 0.001f)
        assertEquals(0.87f, smoothed.pose.leftArmAngle, 0.001f)
        assertTrue(abs(smoothed.pose.facingYawOffset) > 2.9f)
    }
}
