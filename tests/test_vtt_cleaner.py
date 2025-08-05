"""Unit tests for VTT cleaner functionality"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import os

from audio_transcription.vtt_cleaner import VTTProcessor


class TestVTTProcessorInit:
    """Tests for VTTProcessor initialization"""
    
    def test_init_without_ai(self):
        """Test initialization without AI model"""
        processor = VTTProcessor()
        
        assert processor.ai_model is None
        assert processor.use_ai is False
        assert 'um' in processor.filler_words
        assert len(processor.zoom_artifacts) > 0
    
    @patch('audio_transcription.vtt_cleaner.LITELLM_AVAILABLE', True)
    def test_init_with_ai_model(self):
        """Test initialization with AI model"""
        processor = VTTProcessor(ai_model="gpt-3.5-turbo", api_key="test_key")
        
        assert processor.ai_model == "gpt-3.5-turbo"
        assert processor.use_ai is True
    
    def test_get_provider_from_model(self):
        """Test provider detection from model name"""
        processor = VTTProcessor()
        
        assert processor._get_provider_from_model("claude-3-sonnet") == "anthropic"
        assert processor._get_provider_from_model("gpt-4") == "openai"
        assert processor._get_provider_from_model("gemini-pro") == "google"
        assert processor._get_provider_from_model("unknown") == "openai"


class TestVTTParsing:
    """Tests for VTT parsing functionality"""
    
    def test_parse_vtt_basic(self, sample_vtt_content):
        """Test basic VTT parsing"""
        processor = VTTProcessor()
        segments = processor.parse_vtt(sample_vtt_content)
        
        assert len(segments) == 5
        assert segments[0]['text'] == "Hello, welcome to our meeting today."
        assert segments[0]['start'] == 0.0
        assert segments[0]['end'] == 3.0
        
        assert segments[4]['text'] == "Any questions? Please feel free to ask."
        assert segments[4]['start'] == 13.5
        assert segments[4]['end'] == 16.0
    
    def test_parse_vtt_empty(self):
        """Test parsing empty VTT content"""
        processor = VTTProcessor()
        segments = processor.parse_vtt("WEBVTT\n\n")
        
        assert len(segments) == 0
    
    def test_parse_vtt_with_html_tags(self):
        """Test parsing VTT with HTML tags"""
        vtt_content = """WEBVTT

00:00:00.000 --> 00:00:03.000
<v Speaker1>Hello, this is a test</v>

00:00:03.000 --> 00:00:06.000
<b>Bold text</b> and <i>italic text</i>
"""
        processor = VTTProcessor()
        segments = processor.parse_vtt(vtt_content)
        
        assert len(segments) == 2
        assert segments[0]['text'] == "<v Speaker1>Hello, this is a test</v>"
        assert segments[1]['text'] == "<b>Bold text</b> and <i>italic text</i>"
    
    def test_parse_timestamp(self):
        """Test timestamp parsing"""
        processor = VTTProcessor()
        
        # Valid timestamp
        start, end = processor._parse_timestamp("00:00:10.500 --> 00:00:15.750")
        assert start == 10.5
        assert end == 15.75
        
        # Invalid timestamp
        start, end = processor._parse_timestamp("invalid timestamp")
        assert start is None
        assert end is None


class TestTextCleaning:
    """Tests for text cleaning functionality"""
    
    def test_clean_text_remove_fillers(self):
        """Test removing filler words"""
        processor = VTTProcessor()
        segments = [
            {'start': 0, 'end': 3, 'text': 'Um, so basically, we need to finish this.'},
            {'start': 3, 'end': 6, 'text': 'You know, like, it is important.'}
        ]
        
        cleaned = processor.clean_text(segments, remove_fillers=True)
        
        assert cleaned[0]['text'] == 'we need to finish this.'
        assert cleaned[1]['text'] == 'it is important.'
    
    def test_clean_text_keep_fillers(self):
        """Test keeping filler words"""
        processor = VTTProcessor()
        segments = [
            {'start': 0, 'end': 3, 'text': 'Um, so basically, we need to finish this.'}
        ]
        
        cleaned = processor.clean_text(segments, remove_fillers=False)
        
        assert 'Um' in cleaned[0]['text']
        assert 'basically' in cleaned[0]['text']
    
    def test_clean_text_remove_html(self):
        """Test removing HTML tags"""
        processor = VTTProcessor()
        segments = [
            {'start': 0, 'end': 3, 'text': '<v Speaker>Hello</v> everyone'}
        ]
        
        cleaned = processor.clean_text(segments)
        
        assert cleaned[0]['text'] == 'Hello everyone'
    
    def test_clean_text_remove_zoom_artifacts(self):
        """Test removing Zoom artifacts"""
        processor = VTTProcessor()
        segments = [
            {'start': 0, 'end': 3, 'text': 'Hello, this meeting is being recorded'},
            {'start': 3, 'end': 6, 'text': 'John joined the meeting'}
        ]
        
        cleaned = processor.clean_text(segments)
        
        # These segments should be cleaned up
        assert len(cleaned) == 1
        assert cleaned[0]['text'] == 'Hello,'
    
    def test_remove_repetitive_segments(self):
        """Test removing repetitive segments"""
        processor = VTTProcessor()
        segments = [
            {'start': 0, 'end': 3, 'text': 'This is a test'},
            {'start': 3, 'end': 6, 'text': 'This is a test'},
            {'start': 6, 'end': 9, 'text': 'Something different'}
        ]
        
        filtered = processor._remove_repetitive_segments(segments)
        
        assert len(filtered) == 2
        assert filtered[0]['text'] == 'This is a test'
        assert filtered[1]['text'] == 'Something different'
    
    def test_merge_short_gaps(self):
        """Test merging segments with short gaps"""
        processor = VTTProcessor()
        segments = [
            {'start': 0, 'end': 3, 'text': 'First part'},
            {'start': 3.5, 'end': 6, 'text': 'second part'},
            {'start': 10, 'end': 13, 'text': 'Third part'}
        ]
        
        merged = processor._merge_short_gaps(segments, max_gap=2.0)
        
        assert len(merged) == 2
        assert merged[0]['text'] == 'First part second part'
        assert merged[0]['end'] == 6
        assert merged[1]['text'] == 'Third part'


class TestTranscriptCreation:
    """Tests for transcript creation"""
    
    def test_create_clean_transcript(self):
        """Test creating clean transcript"""
        processor = VTTProcessor()
        segments = [
            {'start': 0, 'end': 3, 'text': 'Hello everyone.'},
            {'start': 3.5, 'end': 6, 'text': 'Welcome to the meeting.'},
            {'start': 12, 'end': 15, 'text': 'Let us begin.'}
        ]
        
        transcript = processor.create_clean_transcript(segments)
        
        assert "TRANSCRIPT" in transcript
        assert "Hello everyone. Welcome to the meeting." in transcript
        assert "Let us begin." in transcript
        # Should have paragraph break due to gap
        assert transcript.count('\n\n') >= 2


class TestAISummarization:
    """Tests for AI summarization functionality"""
    
    @patch('audio_transcription.vtt_cleaner.LITELLM_AVAILABLE', True)
    @patch('audio_transcription.vtt_cleaner.litellm.completion')
    def test_ai_summarize_comprehensive(self, mock_completion, mock_litellm_response):
        """Test comprehensive AI summarization"""
        mock_completion.return_value = mock_litellm_response
        
        processor = VTTProcessor(ai_model="gpt-3.5-turbo")
        result = processor.ai_summarize("Test transcript content", "comprehensive")
        
        assert result['success'] is True
        assert result['type'] == "comprehensive"
        assert result['content'] == "This is a summary of the meeting discussing project timeline and updates."
        assert result['model'] == "gpt-3.5-turbo"
        
        # Check API was called correctly
        mock_completion.assert_called_once()
        call_args = mock_completion.call_args
        assert call_args.kwargs['model'] == "gpt-3.5-turbo"
        assert call_args.kwargs['max_tokens'] == 2000
        assert call_args.kwargs['temperature'] == 0.3
    
    @patch('audio_transcription.vtt_cleaner.LITELLM_AVAILABLE', True)
    @patch('audio_transcription.vtt_cleaner.litellm.completion')
    def test_ai_summarize_different_types(self, mock_completion, mock_litellm_response):
        """Test different summary types"""
        mock_completion.return_value = mock_litellm_response
        
        processor = VTTProcessor(ai_model="gpt-3.5-turbo")
        
        summary_types = ["bullet_points", "action_items", "key_topics", "executive"]
        
        for summary_type in summary_types:
            result = processor.ai_summarize("Test content", summary_type)
            assert result['type'] == summary_type
            assert result['success'] is True
    
    @patch('audio_transcription.vtt_cleaner.LITELLM_AVAILABLE', True)
    @patch('audio_transcription.vtt_cleaner.litellm.completion')
    def test_ai_summarize_failure(self, mock_completion):
        """Test AI summarization failure"""
        mock_completion.side_effect = Exception("API Error")
        
        processor = VTTProcessor(ai_model="gpt-3.5-turbo")
        result = processor.ai_summarize("Test content", "comprehensive")
        
        assert result['success'] is False
        assert 'error' in result
        assert "API Error" in result['error']
    
    def test_ai_summarize_without_ai(self):
        """Test summarization when AI is not configured"""
        processor = VTTProcessor()  # No AI model
        result = processor.ai_summarize("Test content", "comprehensive")
        
        assert 'error' in result
        assert result['error'] == "AI not configured"
    
    @patch('audio_transcription.vtt_cleaner.LITELLM_AVAILABLE', True)
    @patch('audio_transcription.vtt_cleaner.litellm.completion')
    def test_generate_multiple_summaries(self, mock_completion, mock_litellm_response):
        """Test generating multiple summary types"""
        mock_completion.return_value = mock_litellm_response
        
        processor = VTTProcessor(ai_model="gpt-3.5-turbo")
        summaries = processor.generate_multiple_summaries("Test content")
        
        assert len(summaries) == 4
        assert "comprehensive" in summaries
        assert "bullet_points" in summaries
        assert "action_items" in summaries
        assert "executive" in summaries
        
        for summary_type, summary_data in summaries.items():
            assert summary_data['success'] is True


class TestFileProcessing:
    """Tests for complete file processing"""
    
    def test_process_vtt_file_basic(self, sample_vtt_file, temp_dir):
        """Test basic VTT file processing"""
        processor = VTTProcessor()
        
        results = processor.process_vtt_file(
            str(sample_vtt_file),
            output_dir=str(temp_dir),
            create_summary=False
        )
        
        # Check transcript was created
        assert 'transcript' in results
        assert 'Hello, welcome to our meeting today.' in results['transcript']
        
        # Check file was saved
        assert 'transcript_file' in results
        transcript_path = Path(results['transcript_file'])
        assert transcript_path.exists()
        assert transcript_path.name == "test_transcript_clean_transcript.txt"
    
    def test_process_vtt_file_no_segments(self, temp_dir):
        """Test processing VTT file with no segments"""
        empty_vtt = temp_dir / "empty.vtt"
        empty_vtt.write_text("WEBVTT\n\n")
        
        processor = VTTProcessor()
        results = processor.process_vtt_file(str(empty_vtt))
        
        assert results == {}
    
    @patch('audio_transcription.vtt_cleaner.LITELLM_AVAILABLE', True)
    @patch('audio_transcription.vtt_cleaner.litellm.completion')
    def test_process_vtt_file_with_ai_summary(self, mock_completion, mock_litellm_response, sample_vtt_file, temp_dir):
        """Test processing with AI summary generation"""
        mock_completion.return_value = mock_litellm_response
        
        processor = VTTProcessor(ai_model="gpt-3.5-turbo")
        
        # Mock the create_summary_sections method to include AI summaries
        with patch.object(processor, 'create_summary_sections') as mock_summary:
            mock_summary.return_value = {
                'meeting_info': 'Test meeting',
                'key_topics': 'Test topics',
                'full_content': 'Full transcript',
                'ai_summaries': {
                    'comprehensive': {
                        'success': True,
                        'content': 'AI generated summary',
                        'model': 'gpt-3.5-turbo'
                    }
                }
            }
            
            results = processor.process_vtt_file(
                str(sample_vtt_file),
                output_dir=str(temp_dir),
                create_summary=True
            )
            
            # Check summary file was created
            assert 'summary_file' in results
            summary_path = Path(results['summary_file'])
            assert summary_path.exists()
            
            # Check AI summary file was created
            assert 'comprehensive_file' in results
            ai_summary_path = Path(results['comprehensive_file'])
            assert ai_summary_path.exists()
    
    def test_process_vtt_file_print_only(self, sample_vtt_file):
        """Test processing with print only mode"""
        processor = VTTProcessor()
        
        results = processor.process_vtt_file(
            str(sample_vtt_file),
            output_dir=None,  # No output directory
            create_summary=False
        )
        
        # Should have transcript but no file paths
        assert 'transcript' in results
        assert 'transcript_file' not in results
        assert 'summary_file' not in results