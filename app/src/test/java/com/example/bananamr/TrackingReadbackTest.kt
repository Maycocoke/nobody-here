package com.example.bananamr

import com.example.bananamr.content.TrackingReadback
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class TrackingReadbackTest {
    @Test
    fun countsCandidatesBeforeDepthWithoutTreatingInvalidRowsAsPeople() {
        val readback = TrackingReadback.decode(floatArrayOf(
            1.2f, .3f, .1f, -2f,
            0f, 0f, 0f, 0f,
            0f, 0f, 0f, 0f,
            3f, 2f,
        ))
        assertEquals(3, readback.candidateCount)
        assertEquals(2, readback.depthCount)
        assertEquals(1, readback.observations.size)
        assertEquals(-1.78f, readback.observations.single().z, .001f)
    }

    @Test
    fun rejectsOldPayloadAndInvalidDiagnosticCount() {
        assertThrows(IllegalArgumentException::class.java) { TrackingReadback.decode(FloatArray(13)) }
        assertThrows(IllegalArgumentException::class.java) {
            TrackingReadback.decode(FloatArray(14).apply { this[12] = 3.5f })
        }
    }
}
