"""100% local macOS voice input (Apple on-device Speech) and spoken replies (macOS `say`)."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from hai.driver.base import escape_control_chars

_STOP_PHRASES: frozenset[str] = frozenset(
    {
        "stop",
        "stop hai",
        "hai stop",
        "cancel",
        "cancel hai",
        "abort",
        "abort hai",
        "halt",
        "stop now",
    }
)
_PUNCT_RE = re.compile(r"[^\w\s]+")


def is_voice_stop_command(text: str) -> bool:
    """Return True if a spoken transcript is an explicit voice stop/abort command."""
    norm = _PUNCT_RE.sub(" ", text.lower()).strip()
    norm = " ".join(norm.split())
    return norm in _STOP_PHRASES


class MacOSVoiceSpeaker:
    """Non-blocking local macOS TTS via `/usr/bin/say` (zero cloud calls, safe argv list)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        rate: int = 205,
        popen_fn: Callable[..., Any] = subprocess.Popen,
        say_path: str | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.rate = max(120, min(320, int(rate)))
        self._popen = popen_fn
        self._say_path = say_path if say_path is not None else (
            "/usr/bin/say" if sys.platform == "darwin" else shutil.which("say")
        )
        self._lock = threading.Lock()
        self._proc: Any = None

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self.stop()

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass

    def wait_until_quiet(self, timeout_sec: float = 30.0) -> bool:
        """Wait for the current reply to end. False if it still speaks after `timeout_sec`."""
        with self._lock:
            proc = self._proc
        if proc is None:
            return True
        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return False
        except Exception:
            pass
        return True

    def speak(self, text: str) -> bool:
        """Speak a short, sanitized update asynchronously. Returns True if speech started."""
        if not self.enabled or not self._say_path:
            return False
        cleaned = " ".join(escape_control_chars(str(text)).split()).strip()
        if not cleaned:
            return False
        if len(cleaned) > 220:
            cleaned = cleaned[:217].rstrip() + "..."

        self.stop()
        try:
            proc = self._popen(
                [self._say_path, "-r", str(self.rate), cleaned],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            return False
        with self._lock:
            self._proc = proc
        return True


class MacOSSpeechRecognizer:
    """Native Apple on-device Speech-to-Text (`SFSpeechRecognizer` + `AVAudioEngine`).

    - Streams live partial transcripts as you speak.
    - Auto-finalizes after `silence_timeout_sec` of quiet once speech is detected,
      or immediately when `stop_listening(commit=True)` is called.
    - Zero audio is written to disk and on-device recognition is preferred whenever supported.
    """

    def __init__(
        self,
        *,
        silence_timeout_sec: float = 1.6,
        max_duration_sec: float = 20.0,
        locale_id: str | None = None,
    ) -> None:
        self.silence_timeout_sec = max(0.5, float(silence_timeout_sec))
        self.max_duration_sec = max(3.0, float(max_duration_sec))
        self.locale_id = locale_id
        self._lock = threading.RLock()
        self._listening = False
        self._recognizer: Any = None
        self._audio_engine: Any = None
        self._request: Any = None
        self._task: Any = None
        self._latest_text: str = ""
        self._last_speech_at: float = 0.0
        self._started_at: float = 0.0
        self._on_partial: Callable[[str], None] | None = None
        self._on_final: Callable[[str], None] | None = None
        self._on_error: Callable[[str], None] | None = None
        self._on_state: Callable[[bool], None] | None = None
        self._delivered_final = False
        self._watchdog: threading.Thread | None = None

    @property
    def is_listening(self) -> bool:
        with self._lock:
            return self._listening

    @staticmethod
    def is_available() -> tuple[bool, str]:
        if sys.platform != "darwin":
            return (False, "Apple Speech recognition is only available on macOS.")
        try:
            import AVFoundation  # type: ignore[import-not-found]
            import Speech  # type: ignore[import-not-found]

            _ = (AVFoundation.AVAudioEngine, Speech.SFSpeechRecognizer)
            return (True, "Apple on-device Speech ready")
        except ImportError:
            return (
                False,
                "Install macOS Speech bindings with: uv sync --extra desktop",
            )

    def start_listening(
        self,
        *,
        on_partial: Callable[[str], None] | None = None,
        on_final: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_state: Callable[[bool], None] | None = None,
    ) -> tuple[bool, str]:
        ok, msg = self.is_available()
        if not ok:
            return (False, msg)

        with self._lock:
            if self._listening:
                return (True, "Already listening")

        try:
            import AVFoundation  # type: ignore[import-not-found]
            import Foundation  # type: ignore[import-not-found]
            import Speech  # type: ignore[import-not-found]
        except ImportError as exc:
            return (False, f"macOS Speech framework unavailable: {exc}")

        # 1. Verify / request Speech Recognition permission
        auth_status = int(Speech.SFSpeechRecognizer.authorizationStatus())
        # 0=NotDetermined, 1=Denied, 2=Restricted, 3=Authorized
        if auth_status == 0:
            done = threading.Event()
            box = [0]

            def _on_auth(status: int) -> None:
                box[0] = int(status)
                done.set()

            Speech.SFSpeechRecognizer.requestAuthorization_(_on_auth)
            done.wait(timeout=15.0)
            auth_status = box[0]

        if auth_status != 3:
            return (
                False,
                "Grant Speech Recognition permission to Seadive in System Settings -> Privacy & Security.",
            )

        # 2. Verify / request Microphone permission before touching AVAudioEngine
        try:
            media_audio = getattr(AVFoundation, "AVMediaTypeAudio", "soun")
            av_device = getattr(AVFoundation, "AVCaptureDevice", None)
            if av_device is not None:
                mic_status = int(av_device.authorizationStatusForMediaType_(media_audio))
                # 0=NotDetermined, 1=Restricted, 2=Denied, 3=Authorized
                if mic_status == 0:
                    mic_done = threading.Event()
                    mic_granted = [False]

                    def _on_mic(granted: bool) -> None:
                        mic_granted[0] = bool(granted)
                        mic_done.set()

                    av_device.requestAccessForMediaType_completionHandler_(media_audio, _on_mic)
                    mic_done.wait(timeout=15.0)
                    mic_status = 3 if mic_granted[0] else 2
                if mic_status != 3:
                    return (
                        False,
                        "Grant Microphone permission to Seadive in System Settings -> Privacy & Security.",
                    )
        except Exception:
            pass

        # 3. Initialize recognizer
        if self.locale_id:
            loc = Foundation.NSLocale.alloc().initWithLocaleIdentifier_(self.locale_id)
            recognizer = Speech.SFSpeechRecognizer.alloc().initWithLocale_(loc)
        else:
            recognizer = Speech.SFSpeechRecognizer.alloc().init()

        if recognizer is None or not recognizer.isAvailable():
            return (False, "macOS Speech recognizer is currently unavailable.")

        request = Speech.SFSpeechAudioBufferRecognitionRequest.alloc().init()
        request.setShouldReportPartialResults_(True)
        try:
            if hasattr(recognizer, "supportsOnDeviceRecognition") and recognizer.supportsOnDeviceRecognition():
                request.setRequiresOnDeviceRecognition_(True)
        except Exception:
            pass

        audio_engine = AVFoundation.AVAudioEngine.alloc().init()
        input_node = audio_engine.inputNode()
        if input_node is None:
            return (False, "No microphone input device available.")

        fmt = input_node.outputFormatForBus_(0)
        if fmt is None or fmt.sampleRate() <= 0:
            return (False, "Microphone format unavailable — check Microphone permission in System Settings.")

        now = time.monotonic()
        with self._lock:
            self._listening = True
            self._recognizer = recognizer
            self._audio_engine = audio_engine
            self._request = request
            self._latest_text = ""
            self._last_speech_at = 0.0
            self._started_at = now
            self._on_partial = on_partial
            self._on_final = on_final
            self._on_error = on_error
            self._on_state = on_state
            self._delivered_final = False

        def _tap(buf: Any, _when: Any) -> None:
            try:
                request.appendAudioPCMBuffer_(buf)
            except Exception:
                pass

        try:
            input_node.removeTapOnBus_(0)
        except Exception:
            pass
        input_node.installTapOnBus_bufferSize_format_block_(0, 1024, fmt, _tap)

        def _on_result(result: Any, error: Any) -> None:
            if result is not None:
                try:
                    transcript = str(result.bestTranscription().formattedString() or "").strip()
                except Exception:
                    transcript = ""
                if transcript:
                    with self._lock:
                        self._latest_text = transcript
                        self._last_speech_at = time.monotonic()
                        partial_cb = self._on_partial
                    if partial_cb is not None:
                        try:
                            partial_cb(transcript)
                        except Exception:
                            pass
                is_final = False
                try:
                    is_final = bool(result.isFinal())
                except Exception:
                    is_final = False
                if is_final:
                    self.stop_listening(commit=True)
                    return

            if error is not None:
                with self._lock:
                    still_active = self._listening
                    has_text = bool(self._latest_text)
                    err_cb = self._on_error
                if still_active:
                    if has_text:
                        self.stop_listening(commit=True)
                    else:
                        self.stop_listening(commit=False)
                        if err_cb is not None:
                            try:
                                err_cb(str(error.localizedDescription()))
                            except Exception:
                                pass

        task = recognizer.recognitionTaskWithRequest_resultHandler_(request, _on_result)
        with self._lock:
            self._task = task

        audio_engine.prepare()
        ok_start, start_err = audio_engine.startAndReturnError_(None)
        if not ok_start:
            self.stop_listening(commit=False)
            detail = str(start_err.localizedDescription()) if start_err is not None else "audio engine failed"
            return (False, f"Could not start microphone ({detail}).")

        if on_state is not None:
            try:
                on_state(True)
            except Exception:
                pass

        wd = threading.Thread(target=self._silence_watchdog, name="hai-voice-watchdog", daemon=True)
        with self._lock:
            self._watchdog = wd
        wd.start()
        return (True, "Listening...")

    def _silence_watchdog(self) -> None:
        while True:
            time.sleep(0.1)
            with self._lock:
                if not self._listening:
                    return
                now = time.monotonic()
                elapsed = now - self._started_at
                spoke = self._last_speech_at > 0.0
                quiet = (now - self._last_speech_at) if spoke else 0.0
            if spoke and quiet >= self.silence_timeout_sec:
                self.stop_listening(commit=True)
                return
            if elapsed >= self.max_duration_sec:
                self.stop_listening(commit=bool(spoke))
                return

    def stop_listening(self, *, commit: bool = True) -> str:
        with self._lock:
            if not self._listening:
                return ""
            self._listening = False
            engine = self._audio_engine
            request = self._request
            task = self._task
            text = self._latest_text.strip()
            final_cb = self._on_final
            state_cb = self._on_state
            should_deliver = bool(commit and text and not self._delivered_final)
            if should_deliver:
                self._delivered_final = True
            self._recognizer = None
            self._audio_engine = None
            self._request = None
            self._task = None
            self._latest_text = ""

        if engine is not None:
            try:
                engine.stop()
                node = engine.inputNode()
                if node is not None:
                    node.removeTapOnBus_(0)
            except Exception:
                pass
        if request is not None:
            try:
                request.endAudio()
            except Exception:
                pass
        if task is not None:
            try:
                task.cancel()
            except Exception:
                pass

        if state_cb is not None:
            try:
                state_cb(False)
            except Exception:
                pass

        if should_deliver and final_cb is not None:
            try:
                final_cb(text)
            except Exception:
                pass
        return text if should_deliver else ""
