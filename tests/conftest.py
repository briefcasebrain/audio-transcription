"""Test configuration and fixtures for audio transcription tests"""

import pytest
import tempfile
import os
from pathlib import Path
import torch
import numpy as np
import wave


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_audio_data():
    """Generate sample audio data for testing"""
    sample_rate = 16000
    duration = 3  # seconds
    frequency = 440  # A4 note
    
    # Generate a sine wave
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio_data = np.sin(2 * np.pi * frequency * t) * 0.5
    
    return {
        'data': audio_data.astype(np.float32),
        'sample_rate': sample_rate,
        'duration': duration
    }


@pytest.fixture
def sample_wav_file(temp_dir, sample_audio_data):
    """Create a sample WAV file for testing"""
    wav_path = temp_dir / "test_audio.wav"
    
    # Convert float32 to int16 for WAV file
    audio_int16 = (sample_audio_data['data'] * 32767).astype(np.int16)
    
    with wave.open(str(wav_path), 'wb') as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_audio_data['sample_rate'])
        wav_file.writeframes(audio_int16.tobytes())
    
    return wav_path


@pytest.fixture
def sample_vtt_content():
    """Sample VTT file content for testing"""
    return """WEBVTT

1
00:00:00.000 --> 00:00:03.000
Hello, welcome to our meeting today.

2
00:00:03.500 --> 00:00:07.000
We'll be discussing the project updates.

3
00:00:07.500 --> 00:00:10.000
First, let's talk about the timeline.

4
00:00:10.500 --> 00:00:13.000
Um, so basically, we need to finish by next week.

5
00:00:13.500 --> 00:00:16.000
Any questions? Please feel free to ask.
"""


@pytest.fixture
def sample_vtt_file(temp_dir, sample_vtt_content):
    """Create a sample VTT file for testing"""
    vtt_path = temp_dir / "test_transcript.vtt"
    vtt_path.write_text(sample_vtt_content, encoding='utf-8')
    return vtt_path


@pytest.fixture
def mock_whisper_segments():
    """Mock segments that would be returned by Whisper"""
    class MockSegment:
        def __init__(self, start, end, text, avg_logprob=-0.5):
            self.start = start
            self.end = end
            self.text = text
            self.avg_logprob = avg_logprob
    
    return [
        MockSegment(0.0, 3.0, "Hello, welcome to our meeting today."),
        MockSegment(3.5, 7.0, "We'll be discussing the project updates."),
        MockSegment(7.5, 10.0, "First, let's talk about the timeline.")
    ]


@pytest.fixture
def mock_vad_timestamps():
    """Mock timestamps that would be returned by VAD"""
    return [
        {'start': 0, 'end': 48000},  # 0-3 seconds at 16kHz
        {'start': 56000, 'end': 112000},  # 3.5-7 seconds
        {'start': 120000, 'end': 160000}  # 7.5-10 seconds
    ]


@pytest.fixture
def mock_litellm_response():
    """Mock response from litellm for AI summarization"""
    class MockChoice:
        def __init__(self, content):
            self.message = type('obj', (object,), {'content': content})
    
    class MockResponse:
        def __init__(self, content):
            self.choices = [MockChoice(content)]
    
    return MockResponse("This is a summary of the meeting discussing project timeline and updates.")