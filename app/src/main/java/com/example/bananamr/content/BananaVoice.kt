package com.example.bananamr.content

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaPlayer
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.util.Log
import com.example.bananamr.R
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext

private const val SAMPLE_RATE = 16_000
private const val FRAME_SAMPLES = 160 // 10 ms @ 16 kHz

/** Fast-attack, fast-release voice activity envelope gate (20 ms attack, ~70 ms release). */
internal class VoiceGate {
    private var voicedFrames = 0
    private var quietFrames = 0
    private var speaking = false
    private var envelope = 0f

    fun update(frame: ShortArray): Float {
        if (frame.isEmpty()) return 0f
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
        val variance = (squares / frame.size - mean * mean).coerceAtLeast(0.0)
        val rms = sqrt(variance)
        val voiceLike = rms >= 320.0 && crossings in 2..55

        if (voiceLike) {
            quietFrames = 0
            voicedFrames++
            if (voicedFrames >= 2) speaking = true
        } else {
            voicedFrames = 0
            quietFrames++
            if (quietFrames >= 7) speaking = false
        }

        if (speaking) {
            val target = ((rms - 250.0) / 1800.0).toFloat().coerceIn(0.35f, 1.0f)
            envelope = if (envelope <= 0.01f) target else envelope * 0.35f + target * 0.65f
        } else {
            envelope *= 0.55f
            if (envelope < 0.02f) envelope = 0f
        }
        return envelope
    }

    fun reset() {
        voicedFrames = 0
        quietFrames = 0
        speaking = false
        envelope = 0f
    }
}

/** Real-time streaming "ba-na-na-na..." formant synthesizer driven by live speech envelope. */
internal class BananaSynthesizer {
    private data class Syllable(
        val durationSamples: Int,
        val startHz: Float,
        val endHz: Float,
        val consonantSec: Float,
        val gain: Float,
    )

    private val syllables = listOf(
        Syllable((0.15f * SAMPLE_RATE).roundToInt(), 295f, 260f, 0.028f, 0.88f), // ba
        Syllable((0.21f * SAMPLE_RATE).roundToInt(), 305f, 240f, 0.036f, 1.00f), // na
        Syllable((0.21f * SAMPLE_RATE).roundToInt(), 280f, 215f, 0.036f, 0.94f), // na
        Syllable((0.22f * SAMPLE_RATE).roundToInt(), 260f, 195f, 0.036f, 0.90f), // na
    )

    private var syllableIdx = 0
    private var sampleInSyllable = 0
    private var phase = 0.0
    private var totalTime = 0.0
    private var currentGain = 0f

    fun render(out: ShortArray, targetGain: Float) {
        val wasSilent = currentGain <= 0.01f
        val becomingActive = targetGain > 0.01f
        if (wasSilent && becomingActive) {
            syllableIdx = 0
            sampleInSyllable = 0
        }
        if (wasSilent && !becomingActive) {
            out.fill(0)
            currentGain = 0f
            return
        }

        val startGain = currentGain
        val n = out.size.coerceAtLeast(1)
        for (i in out.indices) {
            val g = startGain + (targetGain - startGain) * ((i + 1).toFloat() / n)
            val syl = syllables[syllableIdx]
            val t = sampleInSyllable.toDouble() / SAMPLE_RATE
            val u = (sampleInSyllable.toDouble() / syl.durationSamples).coerceIn(0.0, 1.0)
            val pitch = syl.startHz + (syl.endHz - syl.startHz) * u.pow(1.2) +
                2.5 * sin(2.0 * PI * 5.5 * totalTime)
            phase = (phase + pitch / SAMPLE_RATE) % 1.0
            totalTime += 1.0 / SAMPLE_RATE

            val mouth = ((t - syl.consonantSec + 0.010) / 0.026).coerceIn(0.0, 1.0)
            val f1 = 290.0 + 460.0 * mouth - 95.0 * u
            val f2 = 1050.0 + 290.0 * mouth

            var voiced = 0.0
            for (h in 1..10) {
                val freq = h * pitch
                val d1 = (freq - f1) / 140.0
                val d2 = (freq - f2) / 175.0
                val res = 0.45 * exp(-0.5 * d1 * d1) + 0.30 * mouth * exp(-0.5 * d2 * d2)
                voiced += (0.10 + res) * sin(2.0 * PI * phase * h) / h.toDouble().pow(0.72)
            }
            val sylEnv = (0.35 + 0.65 * mouth) * (1.0 - 0.18 * u)
            val sample = (voiced * sylEnv * syl.gain * g * 0.38 * Short.MAX_VALUE)
                .roundToInt()
                .coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
            out[i] = sample.toShort()

            sampleInSyllable++
            if (sampleInSyllable >= syl.durationSamples) {
                sampleInSyllable = 0
                syllableIdx = if (syllableIdx + 1 < syllables.size) syllableIdx + 1 else 1
            }
        }
        currentGain = targetGain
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
        val inChannel = AudioFormat.CHANNEL_IN_MONO
        val encoding = AudioFormat.ENCODING_PCM_16BIT
        val minInBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE, inChannel, encoding)
        check(minInBuf > 0) { "Microphone format unavailable: $minInBuf" }
        val microphone = AudioRecord(
            MediaRecorder.AudioSource.VOICE_COMMUNICATION,
            SAMPLE_RATE,
            inChannel,
            encoding,
            maxOf(minInBuf, FRAME_SAMPLES * 4),
        )

        val minOutBuf = AudioTrack.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_OUT_MONO, encoding)
        check(minOutBuf > 0) { "Audio output format unavailable: $minOutBuf" }
        val speaker = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(encoding)
                    .setSampleRate(SAMPLE_RATE)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            .setBufferSizeInBytes(maxOf(minOutBuf, FRAME_SAMPLES * 4))
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
            .build()

        var aec: AcousticEchoCanceler? = null
        try {
            check(microphone.state == AudioRecord.STATE_INITIALIZED) { "Microphone initialization failed" }
            check(speaker.state == AudioTrack.STATE_INITIALIZED) { "Audio output initialization failed" }

            if (AcousticEchoCanceler.isAvailable()) {
                aec = runCatching {
                    AcousticEchoCanceler.create(microphone.audioSessionId)?.apply { enabled = true }
                }.getOrNull()
            }

            val gate = VoiceGate()
            val synth = BananaSynthesizer()
            val inFrame = ShortArray(FRAME_SAMPLES)
            val outFrame = ShortArray(FRAME_SAMPLES)

            microphone.startRecording()
            check(microphone.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "Microphone did not start" }
            speaker.play()
            speaker.write(outFrame, 0, outFrame.size, AudioTrack.WRITE_BLOCKING)

            var isSpeaking = false
            withContext(Dispatchers.Main) { listening(true) }
            Log.i("BananaMRVoice", "streaming_voice_started aec=${aec?.enabled == true}")

            while (true) {
                currentCoroutineContext().ensureActive()
                val read = microphone.read(inFrame, 0, inFrame.size, AudioRecord.READ_BLOCKING)
                check(read >= 0) { "Microphone read failed: $read" }
                if (read == 0) continue
                val frame = if (read == inFrame.size) inFrame else inFrame.copyOf(read)
                val targetGain = gate.update(frame)
                val activeNow = targetGain > 0.01f
                if (activeNow != isSpeaking) {
                    isSpeaking = activeNow
                    withContext(Dispatchers.Main) { listening(!activeNow) }
                }
                val chunk = if (read == outFrame.size) outFrame else ShortArray(read)
                synth.render(chunk, targetGain)
                speaker.write(chunk, 0, chunk.size, AudioTrack.WRITE_BLOCKING)
            }
        } finally {
            runCatching { aec?.release() }
            runCatching {
                if (speaker.playState == AudioTrack.PLAYSTATE_PLAYING) speaker.stop()
                speaker.release()
            }
            runCatching {
                if (microphone.recordingState == AudioRecord.RECORDSTATE_RECORDING) microphone.stop()
                microphone.release()
            }
            Log.i("BananaMRVoice", "microphone_released")
        }
    }
