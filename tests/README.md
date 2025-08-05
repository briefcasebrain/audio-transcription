# Audio Transcription Tests

This directory contains unit and integration tests for the audio transcription package.

## Test Structure

- `conftest.py` - Test fixtures and shared test utilities
- `test_transcribe.py` - Unit tests for audio transcription functionality
- `test_vtt_cleaner.py` - Unit tests for VTT cleaning and AI summarization
- `test_integration.py` - Integration tests for complete workflows

## Running Tests

### Run all tests
```bash
pytest
```

### Run only unit tests (exclude integration tests)
```bash
pytest -m "not integration"
```

### Run with coverage report
```bash
pytest --cov=audio_transcription --cov-report=html
```

### Run specific test file
```bash
pytest tests/test_transcribe.py
```

### Run tests in verbose mode
```bash
pytest -v
```

## Test Categories

### Unit Tests
- **AudioTranscriptionPipeline**: Tests for initialization, audio extraction, speech detection, transcription, and file saving
- **VTTProcessor**: Tests for VTT parsing, text cleaning, and AI summarization
- All unit tests use mocks to avoid dependencies on external services

### Integration Tests
- **End-to-end transcription**: Tests complete pipeline from MP4 to transcript
- **VTT processing**: Tests VTT processing with and without AI features
- **Complete workflow**: Tests MP4 → Transcription → VTT → AI Summary workflow
- **Error handling**: Tests error scenarios and edge cases

## Mocking Strategy

The tests use extensive mocking to avoid dependencies on:
- Whisper models (faster-whisper)
- Silero VAD models
- FFmpeg processing
- LiteLLM/AI services
- File I/O operations (where appropriate)

## Test Fixtures

Key fixtures provided by `conftest.py`:
- `temp_dir`: Temporary directory for test files
- `sample_audio_data`: Generated audio data for testing
- `sample_wav_file`: Sample WAV file
- `sample_vtt_content`: Sample VTT file content
- `mock_whisper_segments`: Mock Whisper transcription segments
- `mock_vad_timestamps`: Mock VAD timestamps
- `mock_litellm_response`: Mock AI response

## Coverage Goals

The test suite aims for high coverage of:
- Core transcription functionality
- VTT parsing and cleaning
- AI integration points
- Error handling paths
- File I/O operations

## Adding New Tests

When adding new tests:
1. Use appropriate mocks to avoid external dependencies
2. Add integration tests for new workflows
3. Include both success and failure scenarios
4. Use descriptive test names that explain what is being tested
5. Group related tests in classes
6. Add appropriate markers (@pytest.mark.integration, etc.)