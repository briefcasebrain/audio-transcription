# audio-transcription

🎙️ **AI-powered audio transcription and meeting summarization toolkit**

Transform your audio recordings and Zoom meetings into clean transcripts and intelligent summaries using state-of-the-art AI models including Whisper, Claude, and GPT.

## ✨ Features

- 🚀 **Fast Audio Transcription** - Process MP4/audio files with Whisper and VAD optimization
- 🧠 **AI-Powered Summaries** - Generate intelligent summaries using Claude, GPT, or other LLMs
- 📹 **Zoom VTT Cleaning** - Clean and summarize Zoom meeting transcripts
- ⚡ **Voice Activity Detection** - Skip silent portions for faster processing
- 🎯 **Multiple Summary Types** - Executive, bullet points, action items, and more
- 🔧 **Flexible AI Backends** - Support for Claude, OpenAI, local models via LiteLLM
- 📁 **Multiple Output Formats** - TXT, SRT, VTT subtitle formats

## 🚀 Quick Start

### Installation

```bash
# Basic installation
pip install audio-transcription

# With AI features
pip install audio-transcription[ai]

# Development version
pip install audio-transcription[dev]
```

### System Dependencies

Install ffmpeg for audio processing:
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# Windows
# Download from https://ffmpeg.org/
```

### Basic Usage

**Transcribe an MP4 recording:**
```bash
transcribe meeting.mp4 --model base --output transcripts/
```

**Clean and summarize a Zoom VTT file:**
```bash
vtt-clean meeting.vtt --ai-model "claude-3-sonnet-20240229" -o summaries/
```

**Quick summary to screen:**
```bash
vtt-clean meeting.vtt --ai-model "gpt-4" --summary-type "executive" --print-only
```

## 🎯 Use Cases

### 📹 Zoom Meeting Processing
```bash
# Download VTT from Zoom, then:
vtt-clean zoom_meeting.vtt \
    --ai-model "claude-3-haiku-20240307" \
    --summary-type "action_items" \
    -o meeting_summaries/
```

### 🎙️ Podcast/Interview Transcription
```bash
transcribe interview.mp4 \
    --model medium \
    --language en \
    --format srt \
    -o transcripts/
```

### 💼 Executive Meeting Summaries
```bash
vtt-clean board_meeting.vtt \
    --ai-model "gpt-4" \
    --summary-type "executive" \
    -o executive_reports/
```

## 🤖 AI Integration

### Supported Models

**Claude (Anthropic):**
- `claude-3-opus-20240229` (Most capable)
- `claude-3-sonnet-20240229` (Balanced)
- `claude-3-haiku-20240307` (Fast & cost-effective)

**OpenAI:**
- `gpt-4` (High quality)
- `gpt-4-turbo` (Faster GPT-4)
- `gpt-3.5-turbo` (Cost-effective)

**Local Models:**
- Any model supported by LiteLLM (Ollama, VLLM, etc.)

### API Setup

Set your API keys:
```bash
export ANTHROPIC_API_KEY="your-claude-key"
export OPENAI_API_KEY="your-openai-key"
```

Or use a `.env` file:
```bash
# .env
ANTHROPIC_API_KEY=your-claude-key
OPENAI_API_KEY=your-openai-key
```

## 📊 Summary Types

- **`comprehensive`** - Complete meeting overview with all key points
- **`bullet_points`** - Clean, scannable bullet-point format  
- **`action_items`** - Extract tasks, assignments, and follow-ups
- **`executive`** - Business-focused summary for leadership
- **`key_topics`** - Main discussion themes and topics
- **`all`** - Generate all summary types (default)

## 🛠️ Advanced Usage

### Custom Whisper Models
```bash
transcribe audio.mp4 \
    --model large-v3 \
    --device cuda \
    --compute-type float16
```

### Custom AI Endpoints
```bash
vtt-clean meeting.vtt \
    --ai-model "your-model" \
    --api-base "http://localhost:8000/v1" \
    --api-key "your-key"
```

### Python API
```python
from audio_transcription import AudioTranscriptionPipeline, VTTProcessor

# Transcribe audio
pipeline = AudioTranscriptionPipeline(whisper_model_size="base")
transcript = pipeline.process_file("meeting.mp4")

# Process VTT with AI
processor = VTTProcessor(ai_model="claude-3-sonnet-20240229")
summaries = processor.process_vtt_file("meeting.vtt", create_summary=True)
```

## 📁 Project Structure

```
audio-transcription/
├── src/audio_transcription/
│   ├── __init__.py
│   ├── pipeline.py          # Audio transcription pipeline
│   ├── vtt_cleaner.py       # VTT processing and AI summarization
│   └── cli.py              # Command-line interfaces
├── tests/
├── examples/
└── docs/
```

## 🔧 Development

### Setup Development Environment

```bash
# Clone repository
git clone https://github.com/aanshshah/audio-transcription
cd audio-transcription

# Install with Hatch
hatch shell

# Run tests
hatch run test

# Format and lint
hatch run lint:fmt
hatch run lint:all
```

### Running Tests
```bash
# Run all tests
hatch run test

# With coverage
hatch run cov

# Type checking
hatch run types:check
```

## 🎉 Example Outputs

### Generated Files
```
output/
├── meeting_clean_transcript.txt      # Clean readable transcript
├── meeting_summary.txt               # Combined summary report
├── meeting_executive_summary.txt     # Executive summary
├── meeting_action_items_summary.txt  # Action items only
└── meeting_bullet_points_summary.txt # Bullet point format
```

### Sample Executive Summary
```
EXECUTIVE SUMMARY
=================
Generated by: claude-3-sonnet-20240229

Purpose: Q4 planning meeting for product roadmap
Key Outcomes: 
- Approved budget increase of 15% for engineering
- Decided to prioritize mobile app development
- Set launch target for March 2024

Critical Decisions:
- Hiring 3 additional engineers
- Partnering with external design agency
- Implementing new project management framework

Next Steps:
- John to draft job descriptions by Friday
- Sarah to contact design agencies next week
- Team to evaluate PM tools by month-end
```

## 💡 Tips & Best Practices

**Model Selection:**
- Use **Claude Haiku** for fast, cost-effective summaries
- Use **Claude Sonnet** for balanced quality and speed  
- Use **GPT-4** for maximum detail and accuracy

**Performance:**
- VAD preprocessing reduces processing time by ~50%
- Use smaller Whisper models (base/small) for faster transcription
- Process VTT files directly when available instead of re-transcribing

**Quality:**
- Remove filler words for cleaner transcripts
- Use executive summaries for leadership reports
- Generate action items for follow-up tracking

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for speech recognition
- [faster-whisper](https://github.com/guillaumekln/faster-whisper) for optimized inference
- [Silero VAD](https://github.com/snakers4/silero-vad) for voice activity detection
- [LiteLLM](https://github.com/BerriAI/litellm) for unified LLM API access
