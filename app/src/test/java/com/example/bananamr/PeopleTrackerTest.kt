package com.example.bananamr

import com.example.bananamr.content.PeopleTracker
import com.pico.spatial.core.math.Vector3
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PeopleTrackerTest {
    private fun at(x: Float) = Vector3(x, 0f, -2f)

    @Test
    fun crossingWithReorderedDetectionsKeepsMovingTrackIds() {
        val tracker = PeopleTracker()
        val initial = tracker.update(listOf(at(-.6f), at(.6f), at(1.7f)), 0)
        val leftId = initial[0].id
        val rightId = initial[1].id
        val stationaryId = initial[2].id
        tracker.update(listOf(at(.36f), at(1.7f), at(-.36f)), 100)
        tracker.update(listOf(at(.12f), at(-.12f), at(1.7f)), 200)
        tracker.update(listOf(at(1.7f), at(-.12f), at(.12f)), 300)
        val crossed = tracker.update(listOf(at(-.36f), at(.36f), at(1.7f)), 400).associateBy { it.id }
        assertEquals(3, crossed.size)
        assertTrue(crossed.getValue(leftId).position.x > .15f)
        assertTrue(crossed.getValue(rightId).position.x < -.15f)
        assertEquals(1.7f, crossed.getValue(stationaryId).position.x, .001f)
    }

    @Test
    fun hidesMissingTargetImmediatelyAndExpiresItsId() {
        val tracker = PeopleTracker()
        val original = tracker.update(listOf(at(0f)), 0).single()
        assertTrue(tracker.update(emptyList(), 100).isEmpty())
        assertEquals(original.id, tracker.update(listOf(at(.1f)), 300).single().id)
        assertTrue(tracker.update(emptyList(), 350).isEmpty())
        assertNotEquals(original.id, tracker.update(listOf(at(.1f)), 800).single().id)
    }
}
