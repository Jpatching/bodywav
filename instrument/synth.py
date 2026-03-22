"""Real-time audio synthesis engine using pyo."""

import pyo


class SynthEngine:
    def __init__(self, config: dict):
        self.config = config

        # Start the audio server
        self.server = pyo.Server(sr=44100, nchnls=2, buffersize=512, duplex=0)
        self.server.setOutputDevice(pyo.pa_get_default_output())
        self.server.boot()

        # Current state
        self._current_freq = 261.63  # Middle C
        self._current_amp = 0.0
        self._is_muted = True

        # Smooth parameter signals (avoids clicks)
        self.freq_sig = pyo.SigTo(value=self._current_freq, time=0.05)
        self.amp_sig = pyo.SigTo(value=0.0, time=0.02)
        self.cutoff_sig = pyo.SigTo(value=2000, time=0.1)
        self.reverb_mix_sig = pyo.SigTo(value=0.3, time=0.2)

        # Build the synth chain
        waveform = config.get("waveform", "saw")
        if waveform == "sine":
            self.osc = pyo.Sine(freq=self.freq_sig, mul=self.amp_sig)
        elif waveform == "saw":
            self.osc = pyo.SuperSaw(freq=self.freq_sig, mul=self.amp_sig, detune=0.5)
        elif waveform == "square":
            self.osc = pyo.LFO(freq=self.freq_sig, sharp=0.8, type=2, mul=self.amp_sig)
        else:
            self.osc = pyo.Sine(freq=self.freq_sig, mul=self.amp_sig)

        # Low-pass filter
        self.filt = pyo.MoogLP(self.osc, freq=self.cutoff_sig, res=0.3)

        # Reverb
        reverb_size = config.get("reverb_size", 0.8)
        reverb_damp = config.get("reverb_damp", 0.5)
        self.reverb = pyo.Freeverb(self.filt, size=reverb_size, damp=reverb_damp, bal=self.reverb_mix_sig)

        # Final output with limiter to prevent clipping
        self.limiter = pyo.Compress(self.reverb, thresh=-12, ratio=4, knee=0.5)
        self.output = self.limiter

    def start(self):
        """Start audio output."""
        self.server.start()
        self.output.out()

    def update(self, musical_params: dict):
        """Update synth parameters from mapped body data."""
        if musical_params.get("mute"):
            self.amp_sig.value = 0.0
            self._is_muted = True
            return

        self._is_muted = False

        # Update pitch (MIDI note to frequency)
        pitch = musical_params.get("pitch", 60)
        freq = self._midi_to_freq(pitch)
        self.freq_sig.value = freq

        # Update amplitude
        amp = musical_params.get("amplitude", 0.5)
        # Swell gesture boosts amplitude
        if musical_params.get("swell"):
            amp = min(1.0, amp * 1.5)
        self.amp_sig.value = amp * 0.4  # Scale down to avoid clipping

        # Update filter
        cutoff = musical_params.get("filter_cutoff", 2000)
        self.cutoff_sig.value = cutoff

        # Update reverb
        reverb_mix = musical_params.get("reverb_mix", 0.3)
        self.reverb_mix_sig.value = reverb_mix

    def _midi_to_freq(self, midi_note: float) -> float:
        """Convert MIDI note number to frequency in Hz."""
        return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))

    def stop(self):
        """Stop and cleanup."""
        self.server.stop()

    def shutdown(self):
        """Full shutdown."""
        self.stop()
        self.server.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.shutdown()
