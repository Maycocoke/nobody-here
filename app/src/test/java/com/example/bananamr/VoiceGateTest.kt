package com.example.bananamr

import com.example.bananamr.content.VoiceGate
import kotlin.math.PI
import kotlin.math.sin
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VoiceGateTest {
    @Test
    fun ignoresIsolatedPeakAndRearmsOnlyAfterQuiet() {
        val gate = VoiceGate()
        val quiet = ShortArray(320)
        val voiced = ShortArray(320) { (1200 * sin(2 * PI * 250 * it / 16000)).toInt().toShort() }
        assertFalse(gate.accept(voiced))
        assertFalse(gate.accept(quiet))
        repeat(4) { assertFalse(gate.accept(voiced)) }
        assertTrue(gate.accept(voiced))
        repeat(25) { assertFalse(gate.accept(voiced)) }
        repeat(10) { assertFalse(gate.accept(quiet)) }
        repeat(4) { assertFalse(gate.accept(voiced)) }
        assertTrue(gate.accept(voiced))
    }
}
