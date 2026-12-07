r"""
JARVIS voice mode: talk to JARVIS and hear the answer.

    .\.venv\Scripts\python.exe voice.py          # press Enter to talk
    .\.venv\Scripts\python.exe voice.py --wake   # hands-free: say "Hey JARVIS", then your request

Press Enter (or say "Hey JARVIS"), speak, and stop talking: JARVIS notices the silence, works out what you said
(Whisper, on this laptop), answers with its tools like normal, and speaks the reply.
You can also type a message instead of pressing Enter. Ctrl-C while it talks makes it stop talking.
Commands: /exit  /reset  /memory  /mute (text only)  /voice (list voices)

Speech-to-text runs offline. The voice uses Microsoft's free online neural voices (a British "Ryan" by
default, a few KB per reply); with no internet it falls back to the built-in Windows voice.
"""

import asyncio
import os
import platform
import re
import sys
import time

import numpy as np
import sounddevice as sd
from openai import OpenAI

import jarvis
import tools

RATE = 16000
VOICE = os.environ.get("JARVIS_VOICE", "en-GB-RyanNeural")
WHISPER_MODEL = os.environ.get("JARVIS_WHISPER", "whisper-base")
DIM, CYAN, YELLOW, RESET = jarvis.DIM, jarvis.CYAN, jarvis.YELLOW, jarvis.RESET

VOICE_RULES = (
    "\n\nVoice mode: the user is speaking to you and hears your reply read aloud. Their words come from "
    "speech recognition, so small mistakes are possible; guess the obvious meaning. Answer in one to three "
    "short, natural spoken sentences with no markdown, lists, or code unless they ask for detail. If you "
    "write code or a long answer, say briefly that it's on screen.")

_whisper = None


def whisper():
    # onnx-asr runs Whisper on onnxruntime. (faster-whisper's engine is blocked by Windows Smart App Control.)
    global _whisper
    if _whisper is None:
        import onnx_asr
        print(f"{DIM}Loading speech recognition ({WHISPER_MODEL}; the first time downloads it)...{RESET}")
        _whisper = onnx_asr.load_model(WHISPER_MODEL, quantization="int8")
    return _whisper


# ---------------------------------------------------------------- listening
def record(max_seconds: float = 30, silence_after: float = 1.2) -> np.ndarray:
    """Record from the microphone until the user stops talking."""
    block = int(RATE * 0.05)  # 50 ms
    chunks, noise, heard, quiet = [], [], False, 0.0
    start = time.time()
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=block) as stream:
        while time.time() - start < max_seconds:
            data, _ = stream.read(block)
            data = data[:, 0].copy()
            level = float(np.sqrt(np.mean(data ** 2)))
            if len(noise) < 8:  # first 0.4 s: measure the room's background noise
                noise.append(level)
                chunks.append(data)
                continue
            threshold = max(0.01, 3 * float(np.mean(noise)))
            chunks.append(data)
            if level > threshold:
                heard, quiet = True, 0.0
            elif heard:
                quiet += 0.05
                if quiet >= silence_after:
                    break
            elif time.time() - start > 8:  # nothing said for 8 seconds
                break
    return np.concatenate(chunks) if heard else np.zeros(0, dtype=np.float32)


def transcribe(audio: np.ndarray) -> str:
    if audio.size < RATE * 0.3:
        return ""
    try:
        text = whisper().recognize(audio, sample_rate=RATE, language="en")
    except TypeError:  # model type without a language option
        text = whisper().recognize(audio, sample_rate=RATE)
    return str(text).strip()


# ---------------------------------------------------------------- speaking
def speakable(text: str) -> str:
    text = re.sub(r"```.*?```", " I've put the code on screen. ", text, flags=re.S)
    text = re.sub(r"https?://\S+", "the link on screen", text)
    text = re.sub(r"[`*#>|_~]", "", text)
    text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.M)
    text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]", "", text)  # emojis
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 700:  # long answers: read the start, the rest is on screen
        cut = text[:700].rfind(". ")
        text = text[:cut + 1 if cut > 200 else 700] + " The rest is on screen."
    return text


def _decode_mp3(mp3: bytes) -> np.ndarray:
    import io
    import av
    with av.open(io.BytesIO(mp3)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=24000)
        pcm = [f.to_ndarray().reshape(-1) for frame in container.decode(stream) for f in resampler.resample(frame)]
    return np.concatenate(pcm) if pcm else np.zeros(0, dtype=np.float32)


def _play_mp3(mp3: bytes):
    pcm = _decode_mp3(mp3)
    if pcm.size:
        sd.play(pcm, 24000)
        sd.wait()


def _synth(text: str) -> bytes:
    import edge_tts

    async def run():
        out = bytearray()
        async for chunk in edge_tts.Communicate(text, VOICE, rate="+5%").stream():
            if chunk["type"] == "audio":
                out += chunk["data"]
        return bytes(out)
    return asyncio.run(run())


class LiveSpeaker:
    """Speaks a reply WHILE it is still being written: each finished sentence is turned into audio in one
    thread and played in another, so JARVIS starts talking after the first sentence instead of the last."""

    def __init__(self):
        import queue
        import threading
        self.buf, self.spoken_chars, self.in_code = "", 0, False
        self.texts, self.audio = queue.Queue(), queue.Queue()
        self.synth_thread = threading.Thread(target=self._synth_loop, daemon=True)
        self.play_thread = threading.Thread(target=self._play_loop, daemon=True)
        self.synth_thread.start()
        self.play_thread.start()

    def feed(self, chunk: str):
        self.buf += chunk
        while True:
            m = re.search(r"(.+?[.!?])(\s+|$)|(.+?)\n\s*\n", self.buf, re.S)
            if not m or (m.end() == len(self.buf) and not m.group(3)):  # sentence may continue; wait for more
                return
            self._say(m.group(0))
            self.buf = self.buf[m.end():]

    def _say(self, text: str):
        # Speak the words around code blocks; replace each code block with one short line.
        for i, part in enumerate(text.split("```")):
            if i > 0:
                self.in_code = not self.in_code
                if self.in_code:
                    self.texts.put("I've put the code on screen.")
            if self.in_code:
                continue
            part = speakable(part)
            if part and self.spoken_chars < 700:
                self.spoken_chars += len(part)
                self.texts.put(part)

    def _synth_loop(self):
        while (text := self.texts.get()) is not None:
            try:
                self.audio.put(_decode_mp3(_synth(text)))
            except Exception:
                self.audio.put(text)  # offline: play loop uses the Windows voice
        self.audio.put(None)

    def _play_loop(self):
        while (item := self.audio.get()) is not None:
            if isinstance(item, str):
                try:
                    import pyttsx3
                    e = pyttsx3.init()
                    e.say(item)
                    e.runAndWait()
                except Exception:
                    pass
            elif item.size:
                sd.play(item, 24000)
                sd.wait()

    def finish(self):
        """Say whatever is left and wait until done. Ctrl-C stops talking."""
        if self.buf.strip():
            self._say(self.buf)
        if self.spoken_chars >= 700:
            self.texts.put("The rest is on screen.")
        self.texts.put(None)
        try:
            self.play_thread.join()
        except KeyboardInterrupt:
            sd.stop()
            print(f"{DIM}(stopped talking){RESET}")


def speak(text: str):
    text = speakable(text)
    if not text:
        return
    try:
        import edge_tts

        async def synth():
            out = bytearray()
            async for chunk in edge_tts.Communicate(text, VOICE, rate="+5%").stream():
                if chunk["type"] == "audio":
                    out += chunk["data"]
            return bytes(out)

        _play_mp3(asyncio.run(synth()))
    except KeyboardInterrupt:
        sd.stop()
        print(f"{DIM}(stopped talking){RESET}")
    except Exception:  # offline or the online voice failed: use the built-in Windows voice
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except KeyboardInterrupt:
            print(f"{DIM}(stopped talking){RESET}")
        except Exception as e:
            print(f"{DIM}(couldn't speak: {e}){RESET}")


def chime():
    """Short two-note beep: 'I'm listening'."""
    t = np.linspace(0, 0.08, int(24000 * 0.08), False)
    tone = np.concatenate([np.sin(2 * np.pi * 880 * t), np.sin(2 * np.pi * 1320 * t)]) * 0.2
    sd.play(tone.astype(np.float32), 24000)
    sd.wait()


# ---------------------------------------------------------------- main loop
def main():
    jarvis.load_env()
    jarvis.warm_up()
    if platform.system() == "Windows":
        os.system("")
    client = OpenAI(base_url=os.environ["JARVIS_URL"], api_key=os.environ["JARVIS_API_KEY"], timeout=600)
    history: list[dict] = []
    muted = False

    hands_free = "--wake" in sys.argv
    waker = None
    if hands_free:
        import wakeword
        waker = wakeword.WakeWord()
    whisper()
    if hands_free:
        print(f"{CYAN}JARVIS hands-free mode online.{RESET} {DIM}Say \"Hey JARVIS\", then your request. Ctrl-C to quit.{RESET}")
    else:
        print(f"{CYAN}JARVIS voice mode online.{RESET} {DIM}Press Enter and speak, or type a message. /exit to quit.{RESET}")
    speak("JARVIS online. What can I do for you?")
    while True:
        if hands_free:
            try:
                print(f"\n{DIM}Waiting for \"Hey JARVIS\"...{RESET}")
                waker.wait()
            except KeyboardInterrupt:
                print()
                break
            chime()
            typed = ""
        else:
            try:
                typed = input(f"\n{YELLOW}[Enter = talk]{RESET} ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
        if typed == "/exit":
            break
        if typed == "/reset":
            history = []
            print(f"{DIM}Conversation cleared.{RESET}")
            continue
        if typed == "/memory":
            print("\n".join(f"{i}. {m}" for i, m in enumerate(tools.load_memory(), 1)) or "(memory is empty)")
            continue
        if typed == "/mute":
            muted = not muted
            print(f"{DIM}Speaking {'off' if muted else 'on'}.{RESET}")
            continue
        if typed == "/voice":
            print(f"{DIM}Current voice: {VOICE}. Try JARVIS_VOICE=en-US-GuyNeural or en-GB-ThomasNeural in .env{RESET}")
            continue

        if typed:
            user = typed
        else:
            print(f"{DIM}Listening... (stop talking to finish){RESET}")
            try:
                audio = record()
            except Exception as e:
                print(f"{DIM}Microphone problem: {e}{RESET}")
                continue
            print(f"{DIM}Understanding...{RESET}")
            user = transcribe(audio)
            if not user:
                print(f"{DIM}(didn't catch anything; try again){RESET}")
                continue
            print(f"{YELLOW}You said:{RESET} {user}")
            if user.lower().strip(" .!") in ("exit", "goodbye jarvis", "bye jarvis", "shut down"):
                speak("Goodbye.")
                break

        history.append({"role": "user", "content": user})
        speaker = None if muted else LiveSpeaker()
        try:
            jarvis.run_turn(client, history, show_thinking=False, extra_system=VOICE_RULES,
                            on_text=speaker.feed if speaker else None)
        except KeyboardInterrupt:
            print(f"\n{DIM}(interrupted){RESET}")
        except Exception as e:
            print(f"\n{DIM}Error talking to the model: {e}{RESET}")
            history.pop()
        if speaker:
            speaker.finish()


if __name__ == "__main__":
    main()
