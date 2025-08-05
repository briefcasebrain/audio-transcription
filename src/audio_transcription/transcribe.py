#!/usr/bin/env python3
"""
Audio Processing Pipeline for Zoom Recording Transcription
Uses faster-whisper and silero-vad for efficient transcription
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Tuple, Optional
import argparse
from datetime import datetime

import torch
import torchaudio
import numpy as np
from faster_whisper import WhisperModel
import ffmpeg

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AudioTranscriptionPipeline:
    def __init__(self, 
                 whisper_model_size: str = "base",
                 device: str = "auto",
                 compute_type: str = "float16"):
        """
        Initialize the transcription pipeline
        
        Args:
            whisper_model_size: Whisper model size (tiny, base, small, medium, large-v2, large-v3)
            device: Device to use (auto, cpu, cuda)
            compute_type: Compute type (float16, int8_float16, int8)
        """
        self.device = self._get_device(device)
        self.compute_type = compute_type
        
        # Initialize Whisper model
        logger.info(f"Loading Whisper model: {whisper_model_size}")
        self.whisper_model = WhisperModel(
            whisper_model_size, 
            device=self.device, 
            compute_type=compute_type
        )
        
        # Initialize Silero VAD
        logger.info("Loading Silero VAD model")
        self.vad_model, _ = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        
        # VAD parameters
        self.vad_threshold = 0.5
        self.min_speech_duration = 0.25  # seconds
        self.min_silence_duration = 0.1  # seconds
        self.window_size = 512  # samples for VAD (16ms at 16kHz)
        
    def _get_device(self, device: str) -> str:
        """Determine the best device to use"""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        return device
    
    def extract_audio_from_mp4(self, input_path: str, output_path: str = None) -> str:
        """
        Extract audio from MP4 file using ffmpeg
        
        Args:
            input_path: Path to input MP4 file
            output_path: Path for output WAV file (optional)
            
        Returns:
            Path to extracted audio file
        """
        if output_path is None:
            base_name = Path(input_path).stem
            output_path = f"{base_name}_audio.wav"
        
        logger.info(f"Extracting audio from {input_path}")
        
        try:
            # Extract audio using ffmpeg-python
            (
                ffmpeg
                .input(input_path)
                .output(output_path, 
                       acodec='pcm_s16le',  # 16-bit PCM
                       ac=1,                # Mono
                       ar=16000)            # 16kHz sample rate
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True)
            )
            
            logger.info(f"Audio extracted to {output_path}")
            return output_path
            
        except ffmpeg.Error as e:
            logger.error(f"FFmpeg error: {e.stderr.decode()}")
            raise
    
    def detect_speech_segments(self, audio_path: str) -> List[Tuple[float, float]]:
        """
        Detect speech segments using Silero VAD
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            List of (start_time, end_time) tuples in seconds
        """
        logger.info("Detecting speech segments with Silero VAD")
        
        # Load audio
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Ensure mono and correct sample rate
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000
        
        # Prepare audio for VAD (squeeze to 1D)
        audio = waveform.squeeze()
        
        # Get speech timestamps using Silero VAD
        speech_timestamps = self._get_speech_timestamps(audio, sample_rate)
        
        # Convert to seconds
        speech_segments = [
            (ts['start'] / sample_rate, ts['end'] / sample_rate) 
            for ts in speech_timestamps
        ]
        
        logger.info(f"Found {len(speech_segments)} speech segments")
        return speech_segments
    
    def _get_speech_timestamps(self, audio: torch.Tensor, sample_rate: int) -> List[dict]:
        """Get speech timestamps using Silero VAD"""
        # Use Silero VAD's get_speech_timestamps function
        speech_timestamps = self.vad_model.get_speech_timestamps(
            audio,
            model=self.vad_model,
            threshold=self.vad_threshold,
            sampling_rate=sample_rate,
            min_speech_duration_ms=int(self.min_speech_duration * 1000),
            min_silence_duration_ms=int(self.min_silence_duration * 1000),
            window_size_samples=self.window_size,
        )
        
        return speech_timestamps
    
    def transcribe_segments(self, audio_path: str, 
                          speech_segments: List[Tuple[float, float]],
                          language: str = None) -> List[dict]:
        """
        Transcribe speech segments using faster-whisper
        
        Args:
            audio_path: Path to audio file
            speech_segments: List of (start_time, end_time) tuples
            language: Language code (optional, auto-detect if None)
            
        Returns:
            List of transcription results with timestamps
        """
        logger.info("Transcribing speech segments with Whisper")
        
        transcriptions = []
        
        for i, (start_time, end_time) in enumerate(speech_segments):
            logger.info(f"Transcribing segment {i+1}/{len(speech_segments)}: {start_time:.2f}s - {end_time:.2f}s")
            
            try:
                # Transcribe segment
                segments, info = self.whisper_model.transcribe(
                    audio_path,
                    beam_size=5,
                    language=language,
                    initial_prompt=None,
                    condition_on_previous_text=True,
                    compression_ratio_threshold=2.4,
                    log_prob_threshold=-1.0,
                    no_speech_threshold=0.6,
                    word_timestamps=True,
                    # Seek to the specific time range
                    clip_timestamps=[start_time, end_time]
                )
                
                # Process segments
                for segment in segments:
                    transcriptions.append({
                        'start': segment.start + start_time,
                        'end': segment.end + start_time,
                        'text': segment.text.strip(),
                        'confidence': getattr(segment, 'avg_logprob', 0.0)
                    })
                    
            except Exception as e:
                logger.warning(f"Failed to transcribe segment {i+1}: {e}")
                continue
        
        return transcriptions
    
    def save_transcription(self, transcriptions: List[dict], 
                          output_path: str,
                          format_type: str = "txt") -> None:
        """
        Save transcription to file
        
        Args:
            transcriptions: List of transcription results
            output_path: Output file path
            format_type: Output format (txt, srt, vtt)
        """
        logger.info(f"Saving transcription to {output_path}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            if format_type == "txt":
                self._save_as_txt(transcriptions, f)
            elif format_type == "srt":
                self._save_as_srt(transcriptions, f)
            elif format_type == "vtt":
                self._save_as_vtt(transcriptions, f)
            else:
                raise ValueError(f"Unsupported format: {format_type}")
    
    def _save_as_txt(self, transcriptions: List[dict], file) -> None:
        """Save as plain text with timestamps"""
        file.write("Transcription Results\n")
        file.write("=" * 50 + "\n\n")
        
        for trans in transcriptions:
            timestamp = f"[{self._format_timestamp(trans['start'])} - {self._format_timestamp(trans['end'])}]"
            file.write(f"{timestamp} {trans['text']}\n")
    
    def _save_as_srt(self, transcriptions: List[dict], file) -> None:
        """Save as SRT subtitle format"""
        for i, trans in enumerate(transcriptions, 1):
            start_time = self._format_srt_timestamp(trans['start'])
            end_time = self._format_srt_timestamp(trans['end'])
            
            file.write(f"{i}\n")
            file.write(f"{start_time} --> {end_time}\n")
            file.write(f"{trans['text']}\n\n")
    
    def _save_as_vtt(self, transcriptions: List[dict], file) -> None:
        """Save as WebVTT format"""
        file.write("WEBVTT\n\n")
        
        for trans in transcriptions:
            start_time = self._format_vtt_timestamp(trans['start'])
            end_time = self._format_vtt_timestamp(trans['end'])
            
            file.write(f"{start_time} --> {end_time}\n")
            file.write(f"{trans['text']}\n\n")
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format timestamp as MM:SS"""
        minutes = int(seconds // 60)
        seconds = seconds % 60
        return f"{minutes:02d}:{seconds:05.2f}"
    
    def _format_srt_timestamp(self, seconds: float) -> str:
        """Format timestamp for SRT format"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        millisecs = int((secs % 1) * 1000)
        secs = int(secs)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millisecs:03d}"
    
    def _format_vtt_timestamp(self, seconds: float) -> str:
        """Format timestamp for VTT format"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        millisecs = int((secs % 1) * 1000)
        secs = int(secs)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millisecs:03d}"
    
    def process_file(self, input_mp4: str, 
                    output_txt: str = None,
                    language: str = None,
                    format_type: str = "txt",
                    keep_audio: bool = False) -> str:
        """
        Complete pipeline to process MP4 file and generate transcription
        
        Args:
            input_mp4: Path to input MP4 file
            output_txt: Path to output text file (optional)
            language: Language code for transcription (optional)
            format_type: Output format (txt, srt, vtt)
            keep_audio: Whether to keep extracted audio file
            
        Returns:
            Path to output transcription file
        """
        # Validate input file
        if not os.path.exists(input_mp4):
            raise FileNotFoundError(f"Input file not found: {input_mp4}")
        
        # Generate output filename if not provided
        if output_txt is None:
            base_name = Path(input_mp4).stem
            output_txt = f"{base_name}_transcription.{format_type}"
        
        logger.info(f"Starting transcription pipeline for {input_mp4}")
        
        try:
            # Step 1: Extract audio from MP4
            audio_path = self.extract_audio_from_mp4(input_mp4)
            
            # Step 2: Detect speech segments
            speech_segments = self.detect_speech_segments(audio_path)
            
            if not speech_segments:
                logger.warning("No speech segments detected")
                return output_txt
            
            # Step 3: Transcribe segments
            transcriptions = self.transcribe_segments(audio_path, speech_segments, language)
            
            # Step 4: Save transcription
            self.save_transcription(transcriptions, output_txt, format_type)
            
            # Clean up audio file if not keeping it
            if not keep_audio and os.path.exists(audio_path):
                os.remove(audio_path)
                logger.info(f"Removed temporary audio file: {audio_path}")
            
            logger.info(f"Transcription completed successfully: {output_txt}")
            return output_txt
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise


def main():
    parser = argparse.ArgumentParser(description="Transcribe Zoom audio recordings")
    parser.add_argument("input", help="Input MP4 file path")
    parser.add_argument("-o", "--output", help="Output transcription file path")
    parser.add_argument("-m", "--model", default="base", 
                       choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
                       help="Whisper model size")
    parser.add_argument("-l", "--language", help="Language code (e.g., 'en', 'es', 'fr')")
    parser.add_argument("-f", "--format", default="txt", choices=["txt", "srt", "vtt"],
                       help="Output format")
    parser.add_argument("-d", "--device", default="auto", choices=["auto", "cpu", "cuda"],
                       help="Device to use for inference")
    parser.add_argument("--keep-audio", action="store_true",
                       help="Keep extracted audio file")
    parser.add_argument("--compute-type", default="float16", 
                       choices=["float16", "int8_float16", "int8"],
                       help="Compute type for Whisper model")
    
    args = parser.parse_args()
    
    try:
        # Initialize pipeline
        pipeline = AudioTranscriptionPipeline(
            whisper_model_size=args.model,
            device=args.device,
            compute_type=args.compute_type
        )
        
        # Process file
        output_path = pipeline.process_file(
            input_mp4=args.input,
            output_txt=args.output,
            language=args.language,
            format_type=args.format,
            keep_audio=args.keep_audio
        )
        
        print(f"Transcription saved to: {output_path}")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()