#!/usr/bin/env python3
"""
VTT File Cleaner and Summarizer with AI Integration
Processes Zoom .vtt files to create clean transcripts and AI-powered summaries
"""

import re
import os
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from datetime import timedelta
import logging
import json
from textwrap import dedent

try:
    import litellm
    LITELLM_AVAILABLE = True
except ImportError:
    LITELLM_AVAILABLE = False
    print("Warning: litellm not installed. AI features will be disabled.")
    print("Install with: pip install litellm")

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VTTProcessor:
    def __init__(self, ai_model: str = None, api_key: str = None, custom_base_url: str = None):
        """
        Initialize VTT processor with optional AI capabilities
        
        Args:
            ai_model: AI model to use (e.g., "claude-3-sonnet-20240229", "gpt-4", "gpt-3.5-turbo")
            api_key: API key for the AI service
            custom_base_url: Custom base URL for API (for local models, etc.)
        """
        self.filler_words = {
            'um', 'uh', 'er', 'ah', 'like', 'you know', 'so', 'well', 
            'actually', 'basically', 'literally', 'right', 'okay', 'ok'
        }
        
        # Common Zoom meeting patterns to clean
        self.zoom_artifacts = [
            r'\b(recording|this meeting is being recorded)\b',
            r'\b(joined the meeting|left the meeting)\b',
            r'\b(muted|unmuted)\b',
            r'\b(screen sharing|stop sharing)\b',
            r'\b(chat|chatting)\b',
            r'\b(thank you for|thanks for)\s+(joining|coming)\b'
        ]
        
        # AI configuration
        self.ai_model = ai_model
        self.use_ai = LITELLM_AVAILABLE and ai_model is not None
        
        if self.use_ai:
            # Set up litellm configuration
            if api_key:
                os.environ[f"{self._get_provider_from_model(ai_model).upper()}_API_KEY"] = api_key
            
            if custom_base_url:
                litellm.api_base = custom_base_url
            
            # Configure litellm logging
            litellm.set_verbose = False
        
        logger.info(f"VTT Processor initialized with AI: {self.use_ai}, Model: {ai_model}")
    
    def _get_provider_from_model(self, model: str) -> str:
        """Determine provider from model name"""
        if "claude" in model.lower():
            return "anthropic"
        elif "gpt" in model.lower():
            return "openai"
        elif "gemini" in model.lower():
            return "google"
        else:
            return "openai"  # default
    
    def parse_vtt(self, vtt_content: str) -> List[Dict]:
        """Parse VTT file content into structured data"""
        logger.info("Parsing VTT file content")
        
        # Split into blocks
        blocks = re.split(r'\n\s*\n', vtt_content.strip())
        segments = []
        
        for block in blocks:
            if not block.strip() or block.strip() == 'WEBVTT':
                continue
            
            lines = block.strip().split('\n')
            
            # Look for timestamp line
            timestamp_line = None
            text_lines = []
            
            for line in lines:
                if '-->' in line:
                    timestamp_line = line
                elif line.strip() and not line.strip().isdigit():
                    # Skip sequence numbers, keep actual text
                    text_lines.append(line.strip())
            
            if timestamp_line and text_lines:
                start_time, end_time = self._parse_timestamp(timestamp_line)
                if start_time is not None and end_time is not None:
                    segments.append({
                        'start': start_time,
                        'end': end_time,
                        'text': ' '.join(text_lines),
                        'raw_text': ' '.join(text_lines)
                    })
        
        logger.info(f"Parsed {len(segments)} segments")
        return segments
    
    def _parse_timestamp(self, timestamp_line: str) -> Tuple[Optional[float], Optional[float]]:
        """Parse VTT timestamp format (HH:MM:SS.mmm --> HH:MM:SS.mmm)"""
        try:
            # Remove any speaker labels or extra formatting
            timestamp_line = re.sub(r'<[^>]*>', '', timestamp_line)
            
            # Extract timestamps
            match = re.search(r'(\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}\.\d{3})', timestamp_line)
            if not match:
                return None, None
            
            start_str, end_str = match.groups()
            
            def time_to_seconds(time_str):
                h, m, s = time_str.split(':')
                s_parts = s.split('.')
                return int(h) * 3600 + int(m) * 60 + int(s_parts[0]) + int(s_parts[1]) / 1000
            
            return time_to_seconds(start_str), time_to_seconds(end_str)
        
        except Exception as e:
            logger.warning(f"Failed to parse timestamp: {timestamp_line} - {e}")
            return None, None
    
    def clean_text(self, segments: List[Dict], 
                   remove_fillers: bool = True,
                   remove_repetition: bool = True,
                   merge_short_gaps: bool = True) -> List[Dict]:
        """Clean transcript text"""
        logger.info("Cleaning transcript text")
        
        cleaned_segments = []
        
        for segment in segments:
            text = segment['text']
            
            # Remove HTML tags and formatting
            text = re.sub(r'<[^>]*>', '', text)
            
            # Remove Zoom-specific artifacts
            for pattern in self.zoom_artifacts:
                text = re.sub(pattern, '', text, flags=re.IGNORECASE)
            
            # Remove excessive punctuation
            text = re.sub(r'[.]{2,}', '.', text)
            text = re.sub(r'[,]{2,}', ',', text)
            
            # Remove filler words if requested
            if remove_fillers:
                words = text.split()
                words = [w for w in words if w.lower() not in self.filler_words]
                text = ' '.join(words)
            
            # Clean up spacing
            text = re.sub(r'\s+', ' ', text).strip()
            
            # Skip very short or empty segments
            if len(text) < 3:
                continue
            
            segment_copy = segment.copy()
            segment_copy['text'] = text
            cleaned_segments.append(segment_copy)
        
        # Remove repetitive segments if requested
        if remove_repetition:
            cleaned_segments = self._remove_repetitive_segments(cleaned_segments)
        
        # Merge segments with short gaps if requested
        if merge_short_gaps:
            cleaned_segments = self._merge_short_gaps(cleaned_segments)
        
        logger.info(f"Cleaned to {len(cleaned_segments)} segments")
        return cleaned_segments
    
    def _remove_repetitive_segments(self, segments: List[Dict], similarity_threshold: float = 0.8) -> List[Dict]:
        """Remove segments that are very similar to previous ones"""
        if not segments:
            return segments
        
        filtered = [segments[0]]
        
        for segment in segments[1:]:
            current_text = segment['text'].lower()
            prev_text = filtered[-1]['text'].lower()
            
            # Simple similarity check based on word overlap
            current_words = set(current_text.split())
            prev_words = set(prev_text.split())
            
            if current_words and prev_words:
                overlap = len(current_words & prev_words)
                similarity = overlap / max(len(current_words), len(prev_words))
                
                if similarity < similarity_threshold:
                    filtered.append(segment)
            else:
                filtered.append(segment)
        
        return filtered
    
    def _merge_short_gaps(self, segments: List[Dict], max_gap: float = 2.0) -> List[Dict]:
        """Merge segments separated by short gaps"""
        if not segments:
            return segments
        
        merged = []
        current_segment = segments[0].copy()
        
        for next_segment in segments[1:]:
            gap = next_segment['start'] - current_segment['end']
            
            if gap <= max_gap:
                # Merge segments
                current_segment['end'] = next_segment['end']
                current_segment['text'] += ' ' + next_segment['text']
            else:
                # Save current and start new
                merged.append(current_segment)
                current_segment = next_segment.copy()
        
        # Don't forget the last segment
        merged.append(current_segment)
        
        return merged
    
    def create_clean_transcript(self, segments: List[Dict]) -> str:
        """Create a clean, readable transcript"""
        logger.info("Creating clean transcript")
        
        transcript_lines = []
        transcript_lines.append("TRANSCRIPT")
        transcript_lines.append("=" * 50)
        transcript_lines.append("")
        
        current_paragraph = []
        last_end_time = 0
        
        for segment in segments:
            # Start new paragraph if there's a significant gap
            if segment['start'] - last_end_time > 5.0 and current_paragraph:
                transcript_lines.append(' '.join(current_paragraph))
                transcript_lines.append("")
                current_paragraph = []
            
            current_paragraph.append(segment['text'])
            last_end_time = segment['end']
        
        # Add the final paragraph
        if current_paragraph:
            transcript_lines.append(' '.join(current_paragraph))
        
        return '\n'.join(transcript_lines)
    
    def extract_speakers(self, segments: List[Dict]) -> Dict[str, List[str]]:
        """Attempt to identify different speakers (basic heuristic)"""
        # This is a simple approach - for better speaker identification,
        # you'd need more sophisticated techniques or speaker diarization
        
        speakers = {'Speaker': []}
        
        for segment in segments:
            speakers['Speaker'].append(segment['text'])
        
        return speakers
    
    def ai_summarize(self, text: str, summary_type: str = "comprehensive") -> Dict[str, str]:
        """
        Generate AI-powered summary using litellm
        
        Args:
            text: Input text to summarize
            summary_type: Type of summary (comprehensive, bullet_points, action_items, key_topics)
        
        Returns:
            Dictionary with summary content
        """
        if not self.use_ai:
            logger.warning("AI summarization not available")
            return {"error": "AI not configured"}
        
        # Chunk text if it's too long (rough estimate for token limits)
        max_chunk_size = 12000  # Conservative estimate
        if len(text) > max_chunk_size:
            text = text[:max_chunk_size] + "... [truncated]"
        
        try:
            # Define prompts for different summary types
            prompts = {
                "comprehensive": dedent("""
                    Please provide a comprehensive summary of this meeting transcript. Include:
                    1. Main topics discussed
                    2. Key decisions made
                    3. Action items (if any)
                    4. Important points raised
                    5. Overall meeting outcome
                    
                    Transcript:
                    {text}
                """),
                
                "bullet_points": dedent("""
                    Summarize this meeting transcript in clear bullet points. Focus on:
                    • Main topics and themes
                    • Key decisions
                    • Important statements
                    • Action items
                    
                    Transcript:
                    {text}
                """),
                
                "action_items": dedent("""
                    Extract all action items, tasks, and follow-ups from this meeting transcript.
                    Format as a clear list with who is responsible (if mentioned) and deadlines (if mentioned).
                    
                    Transcript:
                    {text}
                """),
                
                "key_topics": dedent("""
                    Identify and summarize the key topics discussed in this meeting.
                    For each topic, provide a brief explanation of what was discussed.
                    
                    Transcript:
                    {text}
                """),
                
                "executive": dedent("""
                    Create an executive summary of this meeting for leadership. Include:
                    - Purpose of the meeting
                    - Key outcomes
                    - Critical decisions
                    - Business impact
                    - Next steps
                    
                    Keep it concise and business-focused.
                    
                    Transcript:
                    {text}
                """)
            }
            
            prompt = prompts.get(summary_type, prompts["comprehensive"]).format(text=text)
            
            logger.info(f"Generating {summary_type} summary using {self.ai_model}")
            
            response = litellm.completion(
                model=self.ai_model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=2000,
                temperature=0.3
            )
            
            summary = response.choices[0].message.content
            
            return {
                "type": summary_type,
                "content": summary,
                "model": self.ai_model,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"AI summarization failed: {e}")
            return {
                "type": summary_type,
                "error": str(e),
                "success": False
            }
    
    def generate_multiple_summaries(self, text: str) -> Dict[str, Dict]:
        """Generate multiple types of summaries"""
        if not self.use_ai:
            return {"error": "AI not configured"}
        
        summary_types = ["comprehensive", "bullet_points", "action_items", "executive"]
        summaries = {}
        
        for summary_type in summary_types:
            logger.info(f"Generating {summary_type} summary...")
            summaries[summary_type] = self.ai_summarize(text, summary_type)
        
        return summaries
    
    def create_summary_sections(self, segments: List[Dict]) -> Dict[str, any]:
        """Create summary sections from transcript segments"""
        # Extract basic information
        total_duration = segments[-1]['end'] if segments else 0
        minutes = int(total_duration // 60)
        seconds = int(total_duration % 60)
        
        # Create full content
        full_content = self.create_clean_transcript(segments)
        
        # Extract key topics (simple version - just get unique longer phrases)
        all_text = ' '.join(seg['text'] for seg in segments)
        words = all_text.split()
        
        # Simple topic extraction - look for capitalized phrases
        topics = []
        for i, word in enumerate(words):
            if word[0].isupper() and i < len(words) - 1:
                if words[i + 1][0].isupper():
                    topics.append(f"{word} {words[i + 1]}")
        
        # Deduplicate and limit topics
        unique_topics = list(dict.fromkeys(topics))[:5]
        key_topics = ', '.join(unique_topics) if unique_topics else 'General discussion'
        
        summary_sections = {
            'meeting_info': f"Duration: {minutes:02d}:{seconds:02d}",
            'key_topics': key_topics,
            'full_content': full_content
        }
        
        # Add AI summaries if available
        if self.use_ai and len(all_text) > 50:  # Only summarize if there's enough content
            ai_summaries = self.generate_multiple_summaries(all_text)
            if 'error' not in ai_summaries:
                summary_sections['ai_summaries'] = ai_summaries
        
        return summary_sections
    
    def process_vtt_file(self, vtt_file_path: str, 
                        output_dir: str = None,
                        create_summary: bool = True,
                        remove_fillers: bool = True) -> Dict[str, str]:
        """Complete processing pipeline for VTT file"""
        
        # Read VTT file
        logger.info(f"Processing VTT file: {vtt_file_path}")
        
        with open(vtt_file_path, 'r', encoding='utf-8') as f:
            vtt_content = f.read()
        
        # Parse VTT
        segments = self.parse_vtt(vtt_content)
        
        if not segments:
            logger.warning("No segments found in VTT file")
            return {}
        
        # Clean segments
        cleaned_segments = self.clean_text(
            segments, 
            remove_fillers=remove_fillers,
            remove_repetition=True,
            merge_short_gaps=True
        )
        
        # Create outputs
        results = {}
        
        # Clean transcript
        clean_transcript = self.create_clean_transcript(cleaned_segments)
        results['transcript'] = clean_transcript
        
        # Summary sections if requested
        if create_summary:
            summary_sections = self.create_summary_sections(cleaned_segments)
            results.update(summary_sections)
        
        # Save files if output directory specified
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True)
            
            base_name = Path(vtt_file_path).stem
            
            # Save clean transcript
            transcript_file = output_path / f"{base_name}_clean_transcript.txt"
            with open(transcript_file, 'w', encoding='utf-8') as f:
                f.write(clean_transcript)
            results['transcript_file'] = str(transcript_file)
            
            # Save summary
            if create_summary:
                summary_file = output_path / f"{base_name}_summary.txt"
                with open(summary_file, 'w', encoding='utf-8') as f:
                    f.write("MEETING SUMMARY\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(f"Meeting Information:\n{summary_sections['meeting_info']}\n\n")
                    f.write(f"Key Topics:\n{summary_sections['key_topics']}\n\n")
                    
                    # Add AI summaries if available
                    if 'ai_summaries' in summary_sections:
                        f.write("AI-GENERATED SUMMARIES\n")
                        f.write("=" * 30 + "\n\n")
                        
                        for summary_type, summary_data in summary_sections['ai_summaries'].items():
                            if summary_data.get('success', False):
                                f.write(f"{summary_type.upper().replace('_', ' ')} SUMMARY:\n")
                                f.write("-" * 40 + "\n")
                                f.write(f"{summary_data['content']}\n\n")
                            else:
                                f.write(f"{summary_type.upper().replace('_', ' ')} SUMMARY: Failed\n")
                                f.write(f"Error: {summary_data.get('error', 'Unknown error')}\n\n")
                    
                    f.write("FULL TRANSCRIPT:\n")
                    f.write("=" * 20 + "\n")
                    f.write(summary_sections['full_content'])
                
                results['summary_file'] = str(summary_file)
                
                # Save individual AI summaries as separate files
                if 'ai_summaries' in summary_sections:
                    for summary_type, summary_data in summary_sections['ai_summaries'].items():
                        if summary_data.get('success', False):
                            ai_file = output_path / f"{base_name}_{summary_type}_summary.txt"
                            with open(ai_file, 'w', encoding='utf-8') as f:
                                f.write(f"{summary_type.upper().replace('_', ' ')} SUMMARY\n")
                                f.write("=" * 50 + "\n")
                                f.write(f"Generated by: {summary_data.get('model', 'Unknown')}\n\n")
                                f.write(summary_data['content'])
                            results[f'{summary_type}_file'] = str(ai_file)
        
        logger.info("Processing completed successfully")
        return results


def main():
    parser = argparse.ArgumentParser(description="Clean and summarize Zoom VTT files with AI")
    parser.add_argument("vtt_file", help="Input VTT file path")
    parser.add_argument("-o", "--output", help="Output directory (optional)")
    parser.add_argument("--no-summary", action="store_true", help="Skip summary generation")
    parser.add_argument("--keep-fillers", action="store_true", help="Keep filler words")
    parser.add_argument("--print-only", action="store_true", help="Print to stdout only")
    
    # AI-related arguments
    parser.add_argument("--ai-model", help="AI model to use (e.g., claude-3-sonnet-20240229, gpt-4, gpt-3.5-turbo)")
    parser.add_argument("--api-key", help="API key for AI service")
    parser.add_argument("--api-base", help="Custom API base URL")
    parser.add_argument("--summary-type", 
                       choices=["comprehensive", "bullet_points", "action_items", "key_topics", "executive", "all"],
                       default="all",
                       help="Type of AI summary to generate")
    
    args = parser.parse_args()
    
    try:
        # Initialize processor with AI if specified
        processor = VTTProcessor(
            ai_model=args.ai_model,
            api_key=args.api_key,
            custom_base_url=args.api_base
        )
        
        results = processor.process_vtt_file(
            args.vtt_file,
            output_dir=args.output if not args.print_only else None,
            create_summary=not args.no_summary,
            remove_fillers=not args.keep_fillers
        )
        
        if args.print_only:
            print(results.get('transcript', 'No transcript generated'))
            
            if 'ai_summaries' in results:
                print("\n" + "="*50)
                print("AI SUMMARIES")
                print("="*50)
                
                for summary_type, summary_data in results['ai_summaries'].items():
                    if args.summary_type == "all" or args.summary_type == summary_type:
                        if summary_data.get('success', False):
                            print(f"\n{summary_type.upper().replace('_', ' ')} SUMMARY:")
                            print("-" * 40)
                            print(summary_data['content'])
                        else:
                            print(f"\n{summary_type.upper().replace('_', ' ')} SUMMARY: Failed")
                            print(f"Error: {summary_data.get('error', 'Unknown error')}")
            
            elif 'full_content' in results:
                print("\n" + "="*50)
                print("BASIC SUMMARY")
                print("="*50)
                print(f"Key Topics: {results.get('key_topics', 'None found')}")
                print(f"Meeting Info: {results.get('meeting_info', 'Unknown')}")
        else:
            if 'transcript_file' in results:
                print(f"Clean transcript saved to: {results['transcript_file']}")
            if 'summary_file' in results:
                print(f"Summary saved to: {results['summary_file']}")
            
            # Print AI summary file locations
            summary_types = ["comprehensive", "bullet_points", "action_items", "executive"]
            for summary_type in summary_types:
                file_key = f"{summary_type}_file"
                if file_key in results:
                    print(f"{summary_type.replace('_', ' ').title()} summary saved to: {results[file_key]}")
    
    except Exception as e:
        logger.error(f"Error processing VTT file: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())