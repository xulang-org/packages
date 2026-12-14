# voice_tts

Pure-Xu cross-platform hardware-decoupled voice cloning TTS, VoxCPM 1.5 streaming latent diffusion TTS, real-time bounded PCM ring buffer HAL, and Whisper GGML ASR engine for `packages`.

## Architecture & Platform Decoupling

`voice_tts` separates hardware compute/audio drivers, pure-Xu model/DSP logic, and platform UI/audio presentation layers:

1. **Hardware Compute & Real-Time Audio Driver HAL (`driver_hal.xu`, `audio_ring.xu`)**:
   - Compute backend discovery and selection (`BACKEND_AUTO`, `BACKEND_METAL`, `BACKEND_CUDA`, `BACKEND_VULKAN`, `BACKEND_CPU`, `backend_available`, `probe_driver_info`, `resolve_gpu_backend`), plus backend-parameterized constructors (`open_dir_with_backend`, `open_voxcpm_dir_with_backend`, `open_whisper_ggml_with_backend`).
   - Platform audio sink/source format descriptors (`PLATFORM_EMBEDDED`, `PLATFORM_MOBILE`, `PLATFORM_DESKTOP`, `PLATFORM_SERVER`, `AudioStreamFormat`, `AudioDriverInfo`, `default_audio_format(platform, sample_rate)`, `validate_audio_stream_format`), bidirectional NaN/Inf-safe `pcm_f32_to_s16le` and `pcm_s16le_to_f32` conversion, and fixed-capacity steady-state zero-reallocation `AudioRingBuffer` (`new_audio_ring_buffer`, `MAX_RING_FRAMES = 65536`, `write_f32`, `write_s16le`, `read_samples_f32`, `read_frame_f32`, `read_frame_s16le`, `dropped_samples`, `reset`, `close`, `is_closed`) with oldest-sample sliding-window backpressure for MCU I2S/DMA, iOS/Android CoreAudio/AAudio, desktop audio callbacks, and server streaming sinks.
2. **Pure-Xu Tokenizer, DSP & Binary Bounds (`dsp_fft.xu`, `voxcpm_tok.xu`, `safetensors_io.xu`, `whisper_ggml.xu`)**:
   - Division-by-zero-free and NaN/Inf-sanitized radix-2 FFT/iSTFT (`is_pow2_fft`, `istft_vocos_f32`), 80-band log-Mel extraction (`log_mel_f32`), and bounded linear resampling (`resample_linear_f32`, `MAX_AUDIO_SAMPLES = 52920000`).
   - Bounded `os/mmap` SafeTensors (`MAX_ST_HEADER_BYTES = 67108864`, `MAX_ST_TENSOR_ELEMS = 536870912`) and Whisper GGML (`MAX_WHISPER_VOCAB = 524288`, `MAX_WHISPER_TENSORS = 16384`) readers with `is_closed()`, idempotent `close()`, and `drop()` automatic unmapping.
3. **GPU Inference Engines, O(1) Streaming Window & Deterministic Constrained-VRAM Rollback**:
   - `mod.xu`, `speaker_encoder.xu`, `vocoder.xu`, `vocoder_vocos.xu`, `vocoder_hifi.xu`: ECAPA-TDNN speaker enrollment (`MAX_VOCODER_TOKENS = 32768`) + Vocos and HiFi-GAN vocoders (`validate_vocoder_config`).
   - `voxcpm_engine.xu`, `voxcpm_stream.xu`, `voxcpm_tfm.xu`, `voxcpm_tfm_ops.xu`, `voxcpm_dit.xu`, `voxcpm_cfm.xu`, `voxcpm_vae_load.xu`, `voxcpm_vae.xu`: VoxCPM 1.5 causal AudioVAE + MiniCPM4 + LocDiT CFM streaming speech synthesis (`MAX_SYNTH_STEPS = 4096`), keeping `VoxCpmStream` latent patch history strictly bounded to a 2-patch sliding window for constant-memory long-form streaming, with `is_closed()`, `close()`, and `drop()`.
   - `whisper_mel.xu`, `whisper_asr.xu`, `whisper_decode.xu`: Whisper GGML encoder-decoder speech transcription (`WhisperAsrEngine.is_closed()`, `close()`, `drop()`).
   - Every multi-matrix scratch workspace (`MiniCpmScratch`, `MiniCpmPairWorkspace`, `LinearWorkspace`, `WhisperWork`), engine placeholder init, partial weight load, or mid-inference failure deterministically releases all allocated `metal.Device`, `F32Matrix`/`F16Matrix`, `Batch`, `Fence`, KV cache, and `mmap.Mapping` handles (`metal.live_handles()` leak delta = 0).

- **`v1.48.0` Whisper 尾部掉电截断拦截、非有限权重防护与并发音频环形队列**：修复 `open_whisper_ggml_file` 对尾部残缺半截张量静默放行的掉电漏洞，在 SafeTensors 与 Whisper GGML 读取路径统一强制 `check_finite_st_f32` 拦截 `NaN`/`Inf` 损坏权重；`VoxCpmStream.next_chunk` 在中途推理异常时自动关闭双 KV 缓存并清空堆切片；新增跨协程安全 `SharedAudioRingBuffer`（`new_shared_audio_ring_buffer`）。

- **`v1.62.0` 双段连续环形拷贝与稳态零堆分配 `read_into_f32`**：将 `AudioRingBuffer.write_f32` 在容量充裕（`n <= free_n`）时的逐样本取模循环升级为至多两段连续环形切片拷贝，并在 `AudioRingBuffer` 与跨协程安全的 `SharedAudioRingBuffer` 上同步导出直接写入调用方预分配缓冲区的稳态零堆分配方法 `read_into_f32(dst $&[]f32, max_samples int) int`。
