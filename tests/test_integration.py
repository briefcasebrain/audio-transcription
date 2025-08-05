"""Integration tests for the complete audio transcription pipeline"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import tempfile
from pathlib import Path
import wave
import numpy as np

from audio_transcription.transcribe import AudioTranscriptionPipeline
from audio_transcription.vtt_cleaner import VTTProcessor


class TestEndToEndTranscription:
    """End-to-end integration tests for transcription pipeline"""
    
    @pytest.mark.integration
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    @patch('ffmpeg.input')
    def test_mp4_to_transcript_pipeline(self, mock_ffmpeg, mock_torch_hub, mock_whisper, temp_dir):
        """Test complete pipeline from MP4 to transcript"""
        # Setup mocks
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        mock_whisper_instance = Mock()
        mock_whisper.return_value = mock_whisper_instance
        
        # Mock ffmpeg
        mock_stream = Mock()
        mock_ffmpeg.return_value = mock_stream
        mock_stream.output.return_value = mock_stream
        mock_stream.overwrite_output.return_value = mock_stream
        mock_stream.run.return_value = None
        
        # Create test MP4 file
        mp4_path = temp_dir / "test_video.mp4"
        mp4_path.touch()
        
        # Create test audio file that would be extracted
        audio_path = temp_dir / "test_video_audio.wav"
        sample_rate = 16000
        duration = 5
        audio_data = np.sin(2 * np.pi * 440 * np.linspace(0, duration, sample_rate * duration))
        audio_int16 = (audio_data * 32767).astype(np.int16)
        
        with wave.open(str(audio_path), 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio_int16.tobytes())
        
        # Mock VAD timestamps
        mock_vad_model.get_speech_timestamps.return_value = [
            {'start': 0, 'end': 48000},
            {'start': 56000, 'end': 112000}
        ]
        
        # Mock Whisper segments
        class MockSegment:
            def __init__(self, start, end, text):
                self.start = start
                self.end = end
                self.text = text
                self.avg_logprob = -0.5
        
        mock_segments = [
            MockSegment(0.0, 3.0, "Hello, this is a test."),
            MockSegment(3.5, 7.0, "Integration testing is important.")
        ]
        mock_whisper_instance.transcribe.return_value = (mock_segments, {})
        
        # Run pipeline
        pipeline = AudioTranscriptionPipeline()
        output_path = pipeline.process_file(
            str(mp4_path),
            format_type="txt",
            keep_audio=False
        )
        
        # Verify output
        assert Path(output_path).exists()
        content = Path(output_path).read_text()
        assert "Hello, this is a test." in content
        assert "Integration testing is important." in content
        
        # Audio file should be removed
        assert not audio_path.exists()


class TestVTTProcessingIntegration:
    """Integration tests for VTT processing with AI"""
    
    @pytest.mark.integration
    def test_vtt_processing_without_ai(self, temp_dir):
        """Test VTT processing without AI features"""
        # Create sample VTT file
        vtt_content = """WEBVTT

00:00:00.000 --> 00:00:05.000
Um, hello everyone. This meeting is being recorded.

00:00:05.500 --> 00:00:10.000
So basically, we need to discuss the project timeline.

00:00:10.500 --> 00:00:15.000
John joined the meeting. Let's get started.

00:00:15.500 --> 00:00:20.000
The first topic is about our deliverables.
"""
        vtt_path = temp_dir / "meeting.vtt"
        vtt_path.write_text(vtt_content)
        
        # Process VTT file
        processor = VTTProcessor()
        results = processor.process_vtt_file(
            str(vtt_path),
            output_dir=str(temp_dir),
            create_summary=False,
            remove_fillers=True
        )
        
        # Verify results
        assert 'transcript' in results
        assert 'transcript_file' in results
        
        # Check transcript content
        transcript = results['transcript']
        assert "hello everyone." in transcript
        assert "Um" not in transcript  # Filler removed
        assert "basically" not in transcript  # Filler removed
        assert "John joined the meeting" not in transcript  # Zoom artifact removed
        
        # Check file was created
        transcript_file = Path(results['transcript_file'])
        assert transcript_file.exists()
    
    @pytest.mark.integration
    @patch('audio_transcription.vtt_cleaner.LITELLM_AVAILABLE', True)
    @patch('audio_transcription.vtt_cleaner.litellm.completion')
    def test_vtt_processing_with_ai(self, mock_completion, temp_dir):
        """Test VTT processing with AI summarization"""
        # Mock AI responses
        class MockChoice:
            def __init__(self, content):
                self.message = type('obj', (object,), {'content': content})
        
        class MockResponse:
            def __init__(self, content):
                self.choices = [MockChoice(content)]
        
        mock_completion.side_effect = [
            MockResponse("Comprehensive summary: Meeting about project deliverables and timeline."),
            MockResponse("• Project timeline discussion\n• Deliverables review"),
            MockResponse("1. Finalize project timeline by next week\n2. Review deliverables list"),
            MockResponse("Executive Summary: Critical project planning meeting focused on timeline and deliverables.")
        ]
        
        # Create VTT file
        vtt_content = """WEBVTT

00:00:00.000 --> 00:00:10.000
Hello everyone. Today we'll discuss the project timeline and deliverables.

00:00:10.500 --> 00:00:20.000
The timeline needs to be finalized by next week. 

00:00:20.500 --> 00:00:30.000
We also need to review our deliverables list and make sure everything is on track.
"""
        vtt_path = temp_dir / "meeting.vtt"
        vtt_path.write_text(vtt_content)
        
        # Process with AI
        processor = VTTProcessor(ai_model="gpt-3.5-turbo", api_key="test_key")
        
        # Mock create_summary_sections to return expected structure
        with patch.object(processor, 'create_summary_sections') as mock_summary_sections:
            mock_summary_sections.return_value = {
                'meeting_info': 'Project planning meeting',
                'key_topics': 'Timeline, Deliverables',
                'full_content': 'Full transcript content',
                'ai_summaries': processor.generate_multiple_summaries("test content")
            }
            
            results = processor.process_vtt_file(
                str(vtt_path),
                output_dir=str(temp_dir),
                create_summary=True
            )
        
        # Verify all files were created
        assert 'transcript_file' in results
        assert 'summary_file' in results
        assert 'comprehensive_file' in results
        assert 'bullet_points_file' in results
        assert 'action_items_file' in results
        assert 'executive_file' in results
        
        # Check summary file content
        summary_file = Path(results['summary_file'])
        assert summary_file.exists()
        summary_content = summary_file.read_text()
        assert "AI-GENERATED SUMMARIES" in summary_content


class TestCompleteWorkflow:
    """Test complete workflow from MP4 to AI summary"""
    
    @pytest.mark.integration
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    @patch('ffmpeg.input')
    @patch('audio_transcription.vtt_cleaner.LITELLM_AVAILABLE', True)
    @patch('audio_transcription.vtt_cleaner.litellm.completion')
    def test_mp4_to_ai_summary_workflow(self, mock_completion, mock_ffmpeg, mock_torch_hub, mock_whisper, temp_dir):
        """Test complete workflow: MP4 -> Transcription -> VTT -> AI Summary"""
        # Setup transcription mocks
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        mock_whisper_instance = Mock()
        mock_whisper.return_value = mock_whisper_instance
        
        # Mock ffmpeg
        mock_stream = Mock()
        mock_ffmpeg.return_value = mock_stream
        mock_stream.output.return_value = mock_stream
        mock_stream.overwrite_output.return_value = mock_stream
        mock_stream.run.return_value = None
        
        # Setup AI mock
        class MockChoice:
            def __init__(self, content):
                self.message = type('obj', (object,), {'content': content})
        
        class MockResponse:
            def __init__(self, content):
                self.choices = [MockChoice(content)]
        
        mock_completion.return_value = MockResponse("AI Summary: Important meeting about project.")
        
        # Create test files
        mp4_path = temp_dir / "meeting.mp4"
        mp4_path.touch()
        
        audio_path = temp_dir / "meeting_audio.wav"
        # Create minimal wav file
        with wave.open(str(audio_path), 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(b'\x00' * 32000)  # 2 seconds of silence
        
        # Mock VAD and Whisper
        mock_vad_model.get_speech_timestamps.return_value = [
            {'start': 0, 'end': 32000}
        ]
        
        class MockSegment:
            def __init__(self, start, end, text):
                self.start = start
                self.end = end
                self.text = text
                self.avg_logprob = -0.5
        
        mock_segments = [
            MockSegment(0.0, 2.0, "Important meeting about the project.")
        ]
        mock_whisper_instance.transcribe.return_value = (mock_segments, {})
        
        # Step 1: Transcribe MP4 to VTT
        transcription_pipeline = AudioTranscriptionPipeline()
        vtt_path = transcription_pipeline.process_file(
            str(mp4_path),
            format_type="vtt",
            keep_audio=True  # Keep for next step
        )
        
        # Verify VTT was created
        assert Path(vtt_path).exists()
        vtt_content = Path(vtt_path).read_text()
        assert "WEBVTT" in vtt_content
        assert "Important meeting about the project." in vtt_content
        
        # Step 2: Process VTT with AI
        vtt_processor = VTTProcessor(ai_model="gpt-3.5-turbo")
        
        # Process the VTT file
        results = vtt_processor.process_vtt_file(
            vtt_path,
            output_dir=str(temp_dir),
            create_summary=True
        )
        
        # Verify final outputs
        assert 'transcript_file' in results
        assert 'summary_file' in results
        
        # Clean up
        if audio_path.exists():
            audio_path.unlink()


class TestErrorHandling:
    """Test error handling in integration scenarios"""
    
    @pytest.mark.integration
    def test_invalid_file_handling(self):
        """Test handling of invalid files"""
        pipeline = AudioTranscriptionPipeline()
        
        with pytest.raises(FileNotFoundError):
            pipeline.process_file("non_existent.mp4")
    
    @pytest.mark.integration
    def test_empty_vtt_handling(self, temp_dir):
        """Test handling of empty VTT files"""
        empty_vtt = temp_dir / "empty.vtt"
        empty_vtt.write_text("WEBVTT\n\n")
        
        processor = VTTProcessor()
        results = processor.process_vtt_file(str(empty_vtt))
        
        # Should handle gracefully
        assert results == {}
    
    @pytest.mark.integration
    @patch('audio_transcription.transcribe.WhisperModel')
    @patch('torch.hub.load')
    def test_transcription_failure_handling(self, mock_torch_hub, mock_whisper, temp_dir):
        """Test handling of transcription failures"""
        mock_vad_model = Mock()
        mock_torch_hub.return_value = (mock_vad_model, None)
        
        mock_whisper_instance = Mock()
        mock_whisper.return_value = mock_whisper_instance
        mock_whisper_instance.transcribe.side_effect = Exception("Transcription failed")
        
        pipeline = AudioTranscriptionPipeline()
        
        # Create dummy audio file
        audio_path = temp_dir / "test.wav"
        with wave.open(str(audio_path), 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(b'\x00' * 16000)
        
        # Mock VAD to return segments
        mock_vad_model.get_speech_timestamps.return_value = [
            {'start': 0, 'end': 16000}
        ]
        
        # Should handle transcription failure gracefully
        segments = [(0.0, 1.0)]
        transcriptions = pipeline.transcribe_segments(str(audio_path), segments)
        
        # Should return empty list on failure
        assert transcriptions == []