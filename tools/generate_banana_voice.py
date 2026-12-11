"""Synthesize a soft, sliding 'ba-naa-naa-naa' without a recorded voice."""
import math
import random
import struct
import wave
from pathlib import Path

RATE = 24000
OUTPUT = Path(__file__).resolve().parents[1] / "app/src/main/res/raw/banana_voice.wav"


def synthesize():
    rng = random.Random(42)
    pcm = []
    phase = 0.0
    # Duration, initial pitch, final pitch, volume, consonant length.
    for duration, start, end, volume, consonant in [
        (.19, 285, 263, .78, .043),
        (.34, 304, 239, 1.0, .070),
        (.34, 282, 220, .91, .069),
        (.51, 258, 172, .82, .078),
    ]:
        for i in range(round(RATE * duration)):
            time = i / RATE
            u = time / duration
            pitch = start + (end - start) * u ** 1.25 + 2.6 * math.sin(2 * math.pi * 5.4 * time)
            phase = (phase + pitch / RATE) % 1
            mouth = min(1, max(0, (time - consonant + .012) / .032))
            f1 = 290 + 460 * mouth - 100 * u
            f2 = 1050 + 290 * mouth
            envelope = min(1, time / .025) * min(1, (duration - time) / .078) ** 1.3
            voiced = 0.0
            for h in range(1, 25):
                frequency = h * pitch
                resonance = (
                    .42 * math.exp(-.5 * ((frequency - f1) / 135) ** 2)
                    + .29 * mouth * math.exp(-.5 * ((frequency - f2) / 170) ** 2)
                    + .14 * mouth * math.exp(-.5 * ((frequency - 2650) / 230) ** 2)
                )
                voiced += (.10 + resonance) * math.sin(2 * math.pi * phase * h) / h ** .72
            breath = .021 * mouth * (rng.random() * 2 - 1)
            pcm.append((voiced + breath) * envelope * volume)
        pcm.extend([0] * round(RATE * .034))
    gain = .44 / max(map(abs, pcm))
    return b"".join(struct.pack("<h", round(s * gain * 32767)) for s in pcm)


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUTPUT), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(synthesize())
