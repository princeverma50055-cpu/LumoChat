# LUMO Unified Multimodal Perception & 3D-RoPE Fusion Architecture

**Reference Implementation:** `services/multimodal/`

## 1. Modality-Specific Perception Engines
- **High-Resolution Vision (`image_understanding.py`)**: Parses PNG/JPEG/WEBP binary headers and applies **AnyRes Dynamic Grid Tiling** (`336x336` tiles + global thumbnail) with $2\times 2$ pixel-shuffle token compression.
- **Spatial OCR & Document Intelligence (`image_ocr.py`, `document_understanding.py`)**: Reconstructs multi-column reading order via recursive **XY-Cut projection** and assembles 2D spatial `table_cell` bounding boxes into Markdown tables.
- **Region-Grounded VQA (`visual_question_answering.py`)**: Returns answers anchored to normalized `[x_min, y_min, x_max, y_max]` coordinates.
- **Acoustic Prosody & Timestamped ASR (`audio_understanding.py`, `speech_emotion_features.py`, `audio_transcription.py`)**: Extracts Energy/ZCR VAD segments, SNR (dB), Autocorrelation $F_0$ pitch, Teager Energy Operator (TEO) vocal stress, speaker diarization (`SPEAKER_00`/`01`), and WebVTT subtitles.
- **Shot-Boundary Video Understanding (`frame_extractor.py`, `video_understanding.py`)**: Selects sharp keyframes using Chi-Square ($\chi^2$) histogram distance and synchronizes visual shots with spoken audio transcripts.

## 2. Cross-Modal Fusion & 3D-RoPE Context Packing
`CrossModalFusionEngine` combines modality embeddings via reliability-gated scaled dot-product attention and Hadamard Low-Rank Multimodal Fusion, while `MultimodalContextAssembler` assigns 3D Rotary Position indices `(temporal_id, height_id, width_id)`.
