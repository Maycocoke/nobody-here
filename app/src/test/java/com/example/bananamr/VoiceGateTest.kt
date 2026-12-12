package com.example.bananamr

import com.example.bananamr.content.BananaSynthesizer
import com.example.bananamr.content.VoiceGate
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VoiceGateTest {
    @Test
    fun attacksFastOnSpeechStaysActiveAndReleasesQuickly() {
        val gate = VoiceGate()
        val quiet = ShortArray(160)
        val voiced = ShortArray(160) { (1200 * sin(2 * PI * 250 * it / 16000)).toInt().toShort() }

        // Isolated single 10ms frame should not trigger.
        assertEquals(0f, gate.update(voiced), 0.001f)
        assertEquals(0f, gate.update(quiet), 0.001f)

        // Two consecutive voiced frames (20ms) activate output immediately.
        assertEquals(0f, gate.update(voiced), 0.001f)
        val firstGain = gate.update(voiced)
        assertTrue(firstGain > 0.3f)

        // Continuous speech remains active without locking out.
        repeat(25) {
            assertTrue(gate.update(voiced) > 0.3f)
        }

        // Stopping speech decays smoothly back to 0 within ~140ms.
        var finalGain = 1f
        repeat(15) {
            finalGain = gate.update(quiet)
        }
        assertEquals(0f, finalGain, 0.001f)
    }

    @Test
    fun synthesizerStreamsNonZeroSyllablesAndSilencesCleanly() {
        val synth = BananaSynthesizer()
        val buffer = ShortArray(160)

        synth.render(buffer, 0f)
        assertTrue(buffer.all { it == 0.toShort() })

        synth.render(buffer, 0.8f)
        assertTrue(buffer.any { abs(it.toInt()) > 100 })

        // Decay back to silence
        repeat(4) { synth.render(buffer, 0f) }
        synth.render(buffer, 0f)
        assertTrue(buffer.all { it == 0.toShort() })
    }
}
