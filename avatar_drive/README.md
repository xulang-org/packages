# avatar_drive

Pure-Xu real-time parametric digital human driving package for `github.com/xulang-org/packages` (zero C/FFI/`dlopen`, zero external model weights, 100% `json.ArenaDoc`).

Inspired by the spatial decoupling and internal-anatomy design principles of modern parametric head models and built directly on the Khronos OpenXR `XR_ANDROID_face_tracking` (68 facial & tongue parameters) interface, `avatar_drive` emits wire-compatible `nexus.xuhead_params` v1 JSON frames consumed natively by Nexus Engine's `XuHead` (`xuhead.studio`) subsystem.

## Modules

- `mod.xu`: Core `AvatarDriveFrame`, `EmotionState`, 68-channel OpenXR parameter catalog, bounds validation, and `json.ArenaDoc`-backed `nexus.xuhead_params` v1 codec.
- `audio_viseme.xu`: `AudioFaceDriver` wired directly to `voice_tts.AudioRingBuffer` and `voice_tts.SharedAudioRingBuffer` via zero-allocation `read_into_f32`; uses Goertzel 3-band formant energy (low/mid/high), RMS VAD, zero-crossing rate, plosive transients, prosody head/brow motion, autonomous smooth blinking, and micro-saccades.
- `temporal_filter.xu`: `TemporalFaceFilter` implementing the One-Euro adaptive low-pass filter (Casiez et al., CHI 2012), shared identity locking, OpenXR `[0, 1]` clamping, optional gaze masking (`14..21`), lip-jaw anti-interpenetration damping, and physiological joint limits (`neck`, `head`, `eye_l`, `eye_r`).
- `frame_ring.xu`: Fixed-capacity `FrameRingBuffer` with oldest-frame drop backpressure and channel-synchronized `SharedFrameRingBuffer` (`chan FrameRingBuffer{cap: 1}`).
- `landmark_solver.xu`: Pure-Xu geometric 68-point facial landmark solver (`solve_landmarks_to_drive_frame`) and stateful `LandmarkTracker` with integrated temporal smoothing.
- `agent_bridge.xu`: `emotion_from_tag`, `parse_agent_cue_json` (`json.ArenaDoc`), and JSON-RPC 2.0 request builders targeting `nexus-mcp` `xuhead.studio`.
