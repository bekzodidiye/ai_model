"""
AI Dubbing Pipeline
===================
Kinodagi aktyor ovozlarini saqlab, boshqa tilga tarjima qiladi.

O'rnatish:
    pip install moviepy openai-whisper pyannote.audio TTS deep-translator torch torchaudio

Kerak bo'lgan tokenlar:
    - HuggingFace token (pyannote uchun): https://huggingface.co/settings/tokens
    - pyannote modelni qabul qiling: https://huggingface.co/pyannote/speaker-diarization-3.1
"""

import os
import json
import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict


# ─────────────────────────────────────────────
# 0. SOZLAMALAR
# ─────────────────────────────────────────────

HF_TOKEN = "hf_YOUR_TOKEN_HERE"        # HuggingFace token
SOURCE_LANG = "en"                      # Original til
TARGET_LANG = "uz"                      # Maqsad til (uz, ru, de, fr, ...)
VIDEO_PATH = "input_movie.mp4"          # Kino fayli
OUTPUT_PATH = "output_dubbed.mp4"       # Natija fayli
WORK_DIR = Path("dubbing_workspace")    # Ish papkasi
WORK_DIR.mkdir(exist_ok=True)


@dataclass
class Segment:
    """Bitta gapirish segmenti"""
    speaker: str          # "SPEAKER_00", "SPEAKER_01", ...
    start: float          # boshlanish vaqti (soniya)
    end: float            # tugash vaqti (soniya)
    text: str             # original matn
    translated: str       # tarjima
    audio_path: str       # klonlangan ovoz fayli
    original_audio: str   # original ovoz namunasi


# ─────────────────────────────────────────────
# 1. VIDEODАН AUDIO AJRATISH
# ─────────────────────────────────────────────

def extract_audio(video_path: str) -> str:
    """Videodan audio ajratib oladi (WAV formatda)"""
    from moviepy.editor import VideoFileClip

    print("▶ Audio ajratilmoqda...")
    audio_path = str(WORK_DIR / "original_audio.wav")

    clip = VideoFileClip(video_path)
    clip.audio.write_audiofile(
        audio_path,
        fps=16000,       # 16kHz - Whisper uchun optimal
        nbytes=2,        # 16-bit
        codec="pcm_s16le"
    )
    clip.close()
    print(f"  ✓ Audio saqlandi: {audio_path}")
    return audio_path


# ─────────────────────────────────────────────
# 2. KIM GAPIRGANINI ANIQLASH (DIARIZATION)
# ─────────────────────────────────────────────

def diarize_speakers(audio_path: str) -> List[Dict]:
    """
    Har bir so'zlayotgan kishini va vaqtini aniqlaydi.
    Natija: [{"speaker": "SPEAKER_00", "start": 1.2, "end": 3.8}, ...]
    """
    from pyannote.audio import Pipeline

    print("▶ So'zlovchilar aniqlanmoqda (diarization)...")

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=HF_TOKEN
    )

    # GPU bo'lsa ishlatamiz
    if torch.cuda.is_available():
        pipeline = pipeline.to(torch.device("cuda"))

    diarization = pipeline(audio_path)

    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            "speaker": speaker,
            "start": round(turn.start, 3),
            "end": round(turn.end, 3)
        })

    print(f"  ✓ {len(set(s['speaker'] for s in segments))} so'zlovchi topildi")
    print(f"  ✓ {len(segments)} segment topildi")
    return segments


# ─────────────────────────────────────────────
# 3. NUTQNI MAТNGA AYLANTIRISH (WHISPER)
# ─────────────────────────────────────────────

def transcribe_segments(audio_path: str, segments: List[Dict]) -> List[Segment]:
    """
    Har bir segment uchun Whisper orqali matn chiqaradi.
    Shu bilan birga original ovoz namunasini ham saqlaydi.
    """
    import whisper
    import soundfile as sf

    print("▶ Matn chiqarilmoqda (Whisper)...")

    # Modelni yuklash: tiny/base/small/medium/large
    # Sifat: large eng yaxshi, lekin sekin; small tez va yaxshi
    model = whisper.load_model("medium")

    # To'liq audio yuklash (segmentlarga kesish uchun)
    import librosa
    full_audio, sr = librosa.load(audio_path, sr=16000)

    result_segments = []

    for i, seg in enumerate(segments):
        start_sample = int(seg["start"] * sr)
        end_sample = int(seg["end"] * sr)
        chunk = full_audio[start_sample:end_sample]

        # Juda qisqa segmentlarni o'tkazib yuboramiz
        if len(chunk) < sr * 0.5:  # 0.5 soniyadan qisqa
            continue

        # Segment audiosini saqlash (TTS uchun namuna sifatida kerak)
        original_audio_path = str(WORK_DIR / f"orig_seg_{i}_{seg['speaker']}.wav")
        sf.write(original_audio_path, chunk, sr)

        # Whisper bilan matnga aylantirish
        result = model.transcribe(
            original_audio_path,
            language=SOURCE_LANG,
            word_timestamps=False
        )
        text = result["text"].strip()

        if text:
            result_segments.append(Segment(
                speaker=seg["speaker"],
                start=seg["start"],
                end=seg["end"],
                text=text,
                translated="",
                audio_path="",
                original_audio=original_audio_path
            ))

    print(f"  ✓ {len(result_segments)} segment transcribe qilindi")
    return result_segments


# ─────────────────────────────────────────────
# 4. TARJIMA QILISH
# ─────────────────────────────────────────────

def translate_segments(segments: List[Segment]) -> List[Segment]:
    """
    Har bir segmentni maqsad tilga tarjima qiladi.
    deep-translator kutubxonasi ishlatiladi (bepul, Google Translate API).
    """
    from deep_translator import GoogleTranslator

    print(f"▶ {SOURCE_LANG} → {TARGET_LANG} tarjima qilinmoqda...")

    # Barchani bitta so'rovda tarjima qilish (tezroq)
    translator = GoogleTranslator(source=SOURCE_LANG, target=TARGET_LANG)

    for i, seg in enumerate(segments):
        try:
            seg.translated = translator.translate(seg.text)
        except Exception as e:
            print(f"  ! Segment {i} tarjima xatosi: {e}")
            seg.translated = seg.text  # xato bo'lsa original saqlaydi

        if i % 20 == 0:
            print(f"  ... {i}/{len(segments)}")

    print(f"  ✓ {len(segments)} segment tarjima qilindi")
    return segments


# ─────────────────────────────────────────────
# 5. OVOZ KLONLASH (COQUI XTTS-v2)
# ─────────────────────────────────────────────

def clone_voices(segments: List[Segment]) -> List[Segment]:
    """
    Har bir so'zlovchi uchun:
    1. Uning barcha original audiosini birlashtiradi (yaxshi namuna)
    2. Tarjimani o'sha ovozda o'qitadi (XTTS-v2)
    """
    from TTS.api import TTS
    import soundfile as sf
    import librosa

    print("▶ Ovozlar klonlanmoqda (XTTS-v2)...")

    # XTTS-v2 modelni yuklash
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    # Har bir so'zlovchi uchun namuna audiosini tayyorlash
    speakers = {}
    for seg in segments:
        if seg.speaker not in speakers:
            speakers[seg.speaker] = []
        speakers[seg.speaker].append(seg.original_audio)

    # Har bir so'zlovchining namuna audiosini birlashtirish
    speaker_samples = {}
    for speaker, audio_files in speakers.items():
        # Eng yaxshi 3-5 ta namuna olish (o'rtacha uzunlikdagilar)
        sample_path = str(WORK_DIR / f"sample_{speaker}.wav")

        chunks = []
        for f in audio_files[:5]:
            audio, sr = librosa.load(f, sr=22050)
            if len(audio) > sr * 1.0:  # 1 soniyadan uzun
                chunks.append(audio)

        if chunks:
            combined = np.concatenate(chunks)
            sf.write(sample_path, combined, 22050)
            speaker_samples[speaker] = sample_path
            print(f"  ✓ {speaker} uchun namuna tayyorlandi")

    # Har bir segmentni klonlangan ovozda o'qitish
    for i, seg in enumerate(segments):
        if seg.speaker not in speaker_samples:
            continue

        output_audio = str(WORK_DIR / f"dubbed_seg_{i}.wav")

        try:
            tts.tts_to_file(
                text=seg.translated,
                speaker_wav=speaker_samples[seg.speaker],
                language=TARGET_LANG,
                file_path=output_audio
            )
            seg.audio_path = output_audio
        except Exception as e:
            print(f"  ! Segment {i} TTS xatosi: {e}")

        if i % 10 == 0:
            print(f"  ... {i}/{len(segments)}")

    print(f"  ✓ Ovoz klonlash tugadi")
    return segments


# ─────────────────────────────────────────────
# 6. AUDIO VA VIDEONI BIRLASHTIRISH
# ─────────────────────────────────────────────

def merge_to_video(
    video_path: str,
    segments: List[Segment],
    output_path: str
):
    """
    Klonlangan ovozlarni video bilan birlashtiradi.
    - Original audio o'chirilib, yangi ovozlar qo'yiladi
    - Timing moslashtiriladi (stretch/squeeze)
    """
    from moviepy.editor import (
        VideoFileClip, AudioFileClip,
        CompositeAudioClip, AudioClip
    )
    import librosa
    import soundfile as sf

    print("▶ Video yaratilmoqda...")

    clip = VideoFileClip(video_path)
    total_duration = clip.duration

    # Bo'sh audio yaratish (butun video uzunligida)
    silence = np.zeros(int(total_duration * 22050))

    # Har bir segmentni to'g'ri vaqtga joylash
    audio_clips = []
    for seg in segments:
        if not seg.audio_path or not os.path.exists(seg.audio_path):
            continue

        original_duration = seg.end - seg.start

        # Klonlangan audio uzunligini o'lchash
        dubbed_audio, sr = librosa.load(seg.audio_path, sr=22050)
        dubbed_duration = len(dubbed_audio) / sr

        # Vaqtni moslashtirish: uzunroq bo'lsa tezlashtirish
        if dubbed_duration > original_duration * 1.1:
            speed_factor = dubbed_duration / original_duration
            # Librosa bilan tezlashtirish (ovoz balandligi o'zgarmaydi)
            dubbed_audio = librosa.effects.time_stretch(
                dubbed_audio,
                rate=speed_factor
            )
            # Qayta saqlash
            stretched_path = seg.audio_path.replace(".wav", "_stretched.wav")
            sf.write(stretched_path, dubbed_audio, sr)
            seg.audio_path = stretched_path

        # AudioClip yaratish
        audio_clip = AudioFileClip(seg.audio_path).set_start(seg.start)
        audio_clips.append(audio_clip)

    # Barcha ovozlarni birlashtirish
    if audio_clips:
        final_audio = CompositeAudioClip(audio_clips)
        final_clip = clip.set_audio(final_audio)
    else:
        final_clip = clip

    # Saqlash
    final_clip.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        temp_audiofile="temp_audio.m4a",
        remove_temp=True,
        fps=clip.fps
    )

    clip.close()
    print(f"  ✓ Video saqlandi: {output_path}")


# ─────────────────────────────────────────────
# 7. NATIJANI SAQLASH (davom ettirish uchun)
# ─────────────────────────────────────────────

def save_progress(segments: List[Segment], path: str = "progress.json"):
    """Oraliq natijani saqlab qo'yish (xatolik bo'lsa qaytadan boshlamaslik uchun)"""
    data = [vars(s) for s in segments]
    with open(WORK_DIR / path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Progress saqlandi: {path}")


def load_progress(path: str = "progress.json") -> List[Segment]:
    """Saqlangan natijani yuklash"""
    full_path = WORK_DIR / path
    if not full_path.exists():
        return []
    with open(full_path, encoding="utf-8") as f:
        data = json.load(f)
    return [Segment(**d) for d in data]


# ─────────────────────────────────────────────
# 8. ASOSIY PIPELINE
# ─────────────────────────────────────────────

def run_pipeline(video_path: str, output_path: str):
    """
    To'liq dublyaj pipeline'ni ishga tushiradi.
    Har bir bosqich natijasi saqlanadi — xatolik bo'lsa qaytadan o'sha joydan davom ettiradi.
    """
    print("=" * 50)
    print("   AI DUBBING PIPELINE BOSHLANDI")
    print("=" * 50)

    # Mavjud progressni yuklash
    segments = load_progress()

    if not segments:
        # BOSQICH 1: Audio ajratish
        audio_path = extract_audio(video_path)

        # BOSQICH 2: Speaker diarization
        speaker_segments = diarize_speakers(audio_path)

        # BOSQICH 3: Speech-to-Text
        segments = transcribe_segments(audio_path, speaker_segments)
        save_progress(segments, "after_transcribe.json")
    else:
        print("  ↩ Mavjud progress topildi, davom ettirilmoqda...")

    # BOSQICH 4: Tarjima
    if not segments[0].translated:
        segments = translate_segments(segments)
        save_progress(segments, "after_translate.json")

    # BOSQICH 5: Ovoz klonlash
    if not segments[0].audio_path:
        segments = clone_voices(segments)
        save_progress(segments, "after_tts.json")

    # BOSQICH 6: Video birlashtirish
    merge_to_video(video_path, segments, output_path)

    print("\n" + "=" * 50)
    print(f"   TAYYOR! → {output_path}")
    print("=" * 50)


# ─────────────────────────────────────────────
# ISHGA TUSHIRISH
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_pipeline(VIDEO_PATH, OUTPUT_PATH)
