"""Unit tests for audio transcription functionality"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import torch
import numpy as np
from pathlib import Path
import os

from audio_transcription.transcribe import AudioTranscriptionPipeline


class TestAudioTranscriptionPipelineInit:
    """Tests for AudioTranscriptionPipeline initialization"""
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_init_default_parameters(self, mock_torch_hub, mock_whisper):
        """Test initialization with default parameters"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        pipeline = AudioTranscriptionPipeline()
        
        # Check Whisper model initialization
        mock_whisper.assert_called_once_with(
            "base",
            device="cpu",
            compute_type="float16"
        )
        
        # Check VAD model loading
        mock_torch_hub.assert_called_once_with(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        
        # Check default attributes
        assert pipeline.vad_threshold == 0.5
        assert pipeline.min_speech_duration == 0.25
        assert pipeline.min_silence_duration == 0.1
        assert pipeline.window_size == 512
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    @patch('torch.cuda.is_available', return_value=True)
    def test_init_with_cuda(self, mock_cuda, mock_torch_hub, mock_whisper):
        """Test initialization with CUDA device"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        pipeline = AudioTranscriptionPipeline(device="auto")
        
        # Should use CUDA when available
        mock_whisper.assert_called_once_with(
            "base",
            device="cuda",
            compute_type="float16"
        )
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_init_custom_parameters(self, mock_torch_hub, mock_whisper):
        """Test initialization with custom parameters"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        pipeline = AudioTranscriptionPipeline(
            whisper_model_size="large-v3",
            device="cpu",
            compute_type="int8"
        )
        
        mock_whisper.assert_called_once_with(
            "large-v3",
            device="cpu",
            compute_type="int8"
        )


class TestAudioExtraction:
    """Tests for audio extraction functionality"""
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_extract_audio_from_mp4(self, mock_torch_hub, mock_whisper, temp_dir):
        """Test extracting audio from MP4 file"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        pipeline = AudioTranscriptionPipeline()
        
        # Create a dummy MP4 file
        mp4_path = str(temp_dir / "test_video.mp4")
        Path(mp4_path).touch()
        
        with patch('ffmpeg.input') as mock_ffmpeg_input:
            mock_stream = Mock()
            mock_ffmpeg_input.return_value = mock_stream
            mock_stream.output.return_value = mock_stream
            mock_stream.overwrite_output.return_value = mock_stream
            mock_stream.run.return_value = None
            
            output_path = pipeline.extract_audio_from_mp4(mp4_path)
            
            # Check ffmpeg was called correctly
            mock_ffmpeg_input.assert_called_once_with(mp4_path)
            mock_stream.output.assert_called_once_with(
                "test_video_audio.wav",
                acodec='pcm_s16le',
                ac=1,
                ar=16000
            )
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_extract_audio_custom_output(self, mock_torch_hub, mock_whisper, temp_dir):
        """Test extracting audio with custom output path"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        pipeline = AudioTranscriptionPipeline()
        
        mp4_path = str(temp_dir / "test_video.mp4")
        custom_output = str(temp_dir / "custom_audio.wav")
        Path(mp4_path).touch()
        
        with patch('ffmpeg.input') as mock_ffmpeg_input:
            mock_stream = Mock()
            mock_ffmpeg_input.return_value = mock_stream
            mock_stream.output.return_value = mock_stream
            mock_stream.overwrite_output.return_value = mock_stream
            mock_stream.run.return_value = None
            
            output_path = pipeline.extract_audio_from_mp4(mp4_path, custom_output)
            
            assert output_path == custom_output
            mock_stream.output.assert_called_once_with(
                custom_output,
                acodec='pcm_s16le',
                ac=1,
                ar=16000
            )


class TestSpeechSegmentDetection:
    """Tests for speech segment detection"""
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_detect_speech_segments(self, mock_torch_hub, mock_whisper, sample_wav_file, mock_vad_timestamps):
        """Test speech segment detection"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        # Mock VAD model's get_speech_timestamps method
        mock_vad_model.get_speech_timestamps.return_value = mock_vad_timestamps
        
        pipeline = AudioTranscriptionPipeline()
        
        with patch('torchaudio.load') as mock_load:
            # Mock audio loading
            waveform = torch.randn(1, 48000)  # 3 seconds at 16kHz
            mock_load.return_value = (waveform, 16000)
            
            segments = pipeline.detect_speech_segments(str(sample_wav_file))
            
            # Check segments are converted to seconds correctly
            assert len(segments) == 3
            assert segments[0] == (0.0, 3.0)
            assert segments[1] == (3.5, 7.0)
            assert segments[2] == (7.5, 10.0)
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_detect_speech_segments_with_resampling(self, mock_torch_hub, mock_whisper, sample_wav_file):
        """Test speech segment detection with audio resampling"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        mock_vad_model.get_speech_timestamps.return_value = []
        
        pipeline = AudioTranscriptionPipeline()
        
        with patch('torchaudio.load') as mock_load:
            # Mock audio at different sample rate
            waveform = torch.randn(1, 96000)  # 3 seconds at 32kHz
            mock_load.return_value = (waveform, 32000)
            
            with patch('torchaudio.transforms.Resample') as mock_resample_class:
                mock_resampler = Mock()
                mock_resample_class.return_value = mock_resampler
                mock_resampler.return_value = torch.randn(1, 48000)
                
                segments = pipeline.detect_speech_segments(str(sample_wav_file))
                
                # Check resampling was called
                mock_resample_class.assert_called_once_with(32000, 16000)


class TestTranscription:
    """Tests for transcription functionality"""
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_transcribe_segments(self, mock_torch_hub, mock_whisper, sample_wav_file, mock_whisper_segments):
        """Test transcribing speech segments"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        # Mock Whisper model
        mock_whisper_instance = Mock()
        mock_whisper.return_value = mock_whisper_instance
        mock_whisper_instance.transcribe.return_value = (mock_whisper_segments, {})
        
        pipeline = AudioTranscriptionPipeline()
        
        speech_segments = [(0.0, 3.0), (3.5, 7.0), (7.5, 10.0)]
        transcriptions = pipeline.transcribe_segments(str(sample_wav_file), speech_segments)
        
        # Check transcription results
        assert len(transcriptions) == 3
        assert transcriptions[0]['text'] == "Hello, welcome to our meeting today."
        assert transcriptions[0]['start'] == 0.0
        assert transcriptions[0]['end'] == 3.0
        
        # Check Whisper was called correctly
        assert mock_whisper_instance.transcribe.call_count == 3
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_transcribe_segments_with_language(self, mock_torch_hub, mock_whisper, sample_wav_file):
        """Test transcribing with specific language"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        mock_whisper_instance = Mock()
        mock_whisper.return_value = mock_whisper_instance
        mock_whisper_instance.transcribe.return_value = ([], {})
        
        pipeline = AudioTranscriptionPipeline()
        
        speech_segments = [(0.0, 3.0)]
        pipeline.transcribe_segments(str(sample_wav_file), speech_segments, language="en")
        
        # Check language parameter was passed
        mock_whisper_instance.transcribe.assert_called_with(
            str(sample_wav_file),
            beam_size=5,
            language="en",
            initial_prompt=None,
            condition_on_previous_text=True,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            word_timestamps=True,
            clip_timestamps=[0.0, 3.0]
        )


class TestFileSaving:
    """Tests for file saving functionality"""
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_save_transcription_txt(self, mock_torch_hub, mock_whisper, temp_dir):
        """Test saving transcription as TXT"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        pipeline = AudioTranscriptionPipeline()
        
        transcriptions = [
            {'start': 0.0, 'end': 3.0, 'text': 'Hello world', 'confidence': -0.5},
            {'start': 3.5, 'end': 7.0, 'text': 'This is a test', 'confidence': -0.3}
        ]
        
        output_path = temp_dir / "output.txt"
        pipeline.save_transcription(transcriptions, str(output_path), "txt")
        
        # Check file was created and contains expected content
        assert output_path.exists()
        content = output_path.read_text()
        assert "Transcription Results" in content
        assert "[00:00.00 - 00:03.00] Hello world" in content
        assert "[00:03.50 - 00:07.00] This is a test" in content
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_save_transcription_srt(self, mock_torch_hub, mock_whisper, temp_dir):
        """Test saving transcription as SRT"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        pipeline = AudioTranscriptionPipeline()
        
        transcriptions = [
            {'start': 0.0, 'end': 3.0, 'text': 'Hello world', 'confidence': -0.5}
        ]
        
        output_path = temp_dir / "output.srt"
        pipeline.save_transcription(transcriptions, str(output_path), "srt")
        
        content = output_path.read_text()
        assert "1\n" in content
        assert "00:00:00,000 --> 00:00:03,000\n" in content
        assert "Hello world\n" in content
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_save_transcription_vtt(self, mock_torch_hub, mock_whisper, temp_dir):
        """Test saving transcription as VTT"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        pipeline = AudioTranscriptionPipeline()
        
        transcriptions = [
            {'start': 0.0, 'end': 3.0, 'text': 'Hello world', 'confidence': -0.5}
        ]
        
        output_path = temp_dir / "output.vtt"
        pipeline.save_transcription(transcriptions, str(output_path), "vtt")
        
        content = output_path.read_text()
        assert "WEBVTT\n" in content
        assert "00:00:00.000 --> 00:00:03.000\n" in content
        assert "Hello world\n" in content


class TestCompletePipeline:
    """Tests for complete pipeline functionality"""
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_process_file_not_found(self, mock_torch_hub, mock_whisper):
        """Test processing non-existent file"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        pipeline = AudioTranscriptionPipeline()
        
        with pytest.raises(FileNotFoundError):
            pipeline.process_file("non_existent_file.mp4")
    
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_process_file_complete_pipeline(self, mock_torch_hub, mock_whisper, temp_dir):
        """Test complete processing pipeline"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        # Create pipeline
        pipeline = AudioTranscriptionPipeline()
        
        # Create test MP4 file
        mp4_path = temp_dir / "test.mp4"
        mp4_path.touch()
        
        # Mock all the methods
        with patch.object(pipeline, 'extract_audio_from_mp4') as mock_extract:
            with patch.object(pipeline, 'detect_speech_segments') as mock_detect:
                with patch.object(pipeline, 'transcribe_segments') as mock_transcribe:
                    with patch.object(pipeline, 'save_transcription') as mock_save:
                        # Setup mocks
                        audio_path = str(temp_dir / "audio.wav")
                        mock_extract.return_value = audio_path
                        mock_detect.return_value = [(0.0, 3.0)]
                        mock_transcribe.return_value = [
                            {'start': 0.0, 'end': 3.0, 'text': 'Test', 'confidence': -0.5}
                        ]
                        
                        # Create dummy audio file
                        Path(audio_path).touch()
                        
                        # Process file
                        output_path = pipeline.process_file(str(mp4_path))
                        
                        # Verify calls
                        mock_extract.assert_called_once_with(str(mp4_path))
                        mock_detect.assert_called_once_with(audio_path)
                        mock_transcribe.assert_called_once()
                        mock_save.assert_called_once()
                        
                        # Audio file should be removed
                        assert not Path(audio_path).exists()