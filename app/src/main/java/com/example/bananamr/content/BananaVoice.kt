package com.example.bananamr.content

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaPlayer
import android.media.MediaRecorder
import android.util.Log
import com.example.bananamr.R
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext

private const val SAMPLE_RATE = 16_000
private const val FRAME_SAMPLES = 320

/** A lightweight voice activity heuristic, without speaker or source recognition. */
internal class VoiceGate {
    private var voicedFrames = 0
    private var quietFrames = 0
    private var armed = true

    fun accept(frame: ShortArray): Boolean {
        var sum = 0.0
        var squares = 0.0
        var crossings = 0
        for (i in frame.indices) {
            val sample = frame[i].toDouble()
            sum += sample
            squares += sample * sample
            if (i > 0 && (frame[i] < 0) != (frame[i - 1] < 0)) crossings++
        }
        val mean = sum / frame.size
        val rmsSquared = squares / frame.size - mean * mean
        val voiceLike = rmsSquared >= 380.0 * 380.0 && crossings in 4..90
        if (voiceLike) {
            quietFrames = 0
            voicedFrames++
            if (armed && voicedFrames >= 5) {
                armed = false
                return true
            }
        } else {
            voicedFrames = 0
            quietFrames++
            if (quietFrames >= 10) armed = true
        }
        return false
    }
}

internal suspend fun playBananaVoice(context: Context, source: String) = withContext(Dispatchers.Main) {
    val player = checkNotNull(MediaPlayer.create(context, R.raw.banana_voice)) { "Voice sample unavailable" }
    try {
        suspendCancellableCoroutine<Unit> { done ->
            player.setVolume(.72f, .72f)
            player.setOnCompletionListener {
                Log.i("BananaMRVoice", "playback_complete source=$source")
                if (done.isActive) done.resume(Unit)
            }
            player.setOnErrorListener { _, what, extra ->
                if (done.isActive) done.resumeWithException(IllegalStateException("Audio error $what/$extra"))
                true
            }
            player.start()
            Log.i("BananaMRVoice", "playback_started source=$source")
        }
    } finally {
        player.release()
    }
}

@SuppressLint("MissingPermission") // The stage checks RECORD_AUDIO before invoking this function.
internal suspend fun listenForBananaVoice(context: Context, listening: (Boolean) -> Unit) =
    withContext(Dispatchers.IO) {
        val channel = AudioFormat.CHANNEL_IN_MONO
        val encoding = AudioFormat.ENCODING_PCM_16BIT
        val buffer = AudioRecord.getMinBufferSize(SAMPLE_RATE, channel, encoding)
        check(buffer > 0) { "Microphone format unavailable: $buffer" }
        val microphone = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION,
            SAMPLE_RATE, channel, encoding, maxOf(buffer, FRAME_SAMPLES * 8))
        try {
            check(microphone.state == AudioRecord.STATE_INITIALIZED) { "Microphone initialization failed" }
            val gate = VoiceGate()
            val frame = ShortArray(FRAME_SAMPLES)
            fun startInput() {
                microphone.startRecording()
                check(microphone.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "Microphone did not start" }
            }
            startInput()
            withContext(Dispatchers.Main) { listening(true) }
            Log.i("BananaMRVoice", "microphone_started")
            var offset = 0
            while (true) {
                currentCoroutineContext().ensureActive()
                val read = microphone.read(frame, offset, frame.size - offset, AudioRecord.READ_NON_BLOCKING)
                check(read >= 0) { "Microphone read failed: $read" }
                offset += read
                if (offset < frame.size) {
                    delay(10)
                    continue
                }
                offset = 0
                if (!gate.accept(frame)) continue
                microphone.stop()
                withContext(Dispatchers.Main) { listening(false) }
                playBananaVoice(context, "microphone")
                delay(350)
                startInput()
                withContext(Dispatchers.Main) { listening(true) }
            }
        } finally {
            microphone.release()
            Log.i("BananaMRVoice", "microphone_released")
        }
    }
