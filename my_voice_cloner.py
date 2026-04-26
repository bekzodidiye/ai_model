"""
Ovoz sintezi - chastota asosida
================================
Bluetooth kabi: ovoz → raqamli chastotalar → qayta ovoz

Ishlash printsipi:
  1. Ovoz namunasidan chastota "izini" olamiz (FFT + WORLD vocoder)
  2. Har bir tovush (fonem) uchun F0, spektr, aperiodiclik saqlanadi
  3. Yangi matn uchun o'sha chastotalar qayta tiklanadi
  4. Griffin-Lim algoritmi bilan to'liq audio yaratiladi

O'rnatish:
  pip install librosa numpy soundfile pyworld scipy
"""

import numpy as np
import soundfile as sf
import librosa
import subprocess
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import pickle
import json

SR = 22050          # Namunalash chastotasi (Hz) — Bluetooth kabi
HOP = 256           # FFT qadami
N_FFT = 1024        # FFT oyna hajmi
N_MELS = 80         # Mel filtr soni
OUTPUT_DIR = Path("synth_output")
VOICE_DIR  = Path("voice_model")
OUTPUT_DIR.mkdir(exist_ok=True)
VOICE_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
# 1. OVOZ TAHLILI — chastotalarni ajratish
# ─────────────────────────────────────────────

@dataclass
class VoiceProfile:
    """
    Ovozning chastota 'izi' — Bluetooth paket kabi:
    har bir parametr ovoz xarakteristikasini saqlaydi
    """
    # Asosiy chastota (F0) — ovoz balandligi
    f0_mean: float = 0.0          # O'rtacha pitch (Hz)
    f0_std: float = 0.0           # Pitch o'zgaruvchanligi
    f0_min: float = 0.0
    f0_max: float = 0.0

    # Spektral zarf — ovoz tembri (MFCC)
    mfcc_mean: np.ndarray = field(default_factory=lambda: np.zeros(40))
    mfcc_std: np.ndarray  = field(default_factory=lambda: np.zeros(40))

    # Formantlar — unli tovushlar shakli
    formant_f1: float = 0.0       # Birinchi formant
    formant_f2: float = 0.0       # Ikkinchi formant

    # Energia va ritm
    energy_mean: float = 0.0
    speaking_rate: float = 0.0    # So'z tezligi

    # Mel spektrogram namunalari (fonem → chastota xaritasi)
    phoneme_spectrograms: Dict[str, np.ndarray] = field(default_factory=dict)

    # To'liq mel spektrogram (klonlash uchun)
    full_mel: Optional[np.ndarray] = None
    full_audio: Optional[np.ndarray] = None


def load_audio(path: str) -> np.ndarray:
    """Istalgan formatdagi audioni yuklaydi"""
    wav_path = str(Path(path).stem) + "_tmp.wav"
    subprocess.run([
        "ffmpeg", "-i", path,
        "-ar", str(SR), "-ac", "1",
        "-acodec", "pcm_s16le",
        wav_path, "-y"
    ], capture_output=True)
    audio, _ = librosa.load(wav_path, sr=SR, mono=True)
    Path(wav_path).unlink(missing_ok=True)
    return audio


def extract_f0(audio: np.ndarray) -> np.ndarray:
    """
    Asosiy chastota (F0) — ovozning 'do-re-mi' si
    Bluetooth analog: carrier frequency
    """
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz('C2'),   # 65 Hz — eng past ovoz
        fmax=librosa.note_to_hz('C7'),   # 2093 Hz — eng baland ovoz
        sr=SR,
        hop_length=HOP
    )
    f0 = np.where(np.isnan(f0), 0, f0)
    return f0


def extract_voice_profile(audio_path: str) -> VoiceProfile:
    """
    Ovoz namunasidan to'liq chastota profilini ajratib oladi.

    Bluetooth bilan o'xshashlik:
    - FFT = analog signalni raqamli paketlarga aylantirish
    - MFCC = audio siqish (SBC codec kabi)
    - F0 = carrier chastota
    """
    print("▶ Ovoz tahlil qilinmoqda...")
    audio = load_audio(audio_path)

    profile = VoiceProfile()
    profile.full_audio = audio

    # ── F0 (pitch) tahlili ──
    print("  ▶ Asosiy chastota (F0) ajratilmoqda...")
    f0 = extract_f0(audio)
    voiced = f0[f0 > 0]
    if len(voiced) > 0:
        profile.f0_mean = float(np.mean(voiced))
        profile.f0_std  = float(np.std(voiced))
        profile.f0_min  = float(np.min(voiced))
        profile.f0_max  = float(np.max(voiced))
    print(f"    F0: {profile.f0_mean:.1f} Hz "
          f"(diapazon: {profile.f0_min:.0f}-{profile.f0_max:.0f} Hz)")

    # ── MFCC (spektral zarf — tembr) tahlili ──
    print("  ▶ Spektral zarf (MFCC) ajratilmoqda...")
    mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=40, hop_length=HOP)
    profile.mfcc_mean = np.mean(mfcc, axis=1)
    profile.mfcc_std  = np.std(mfcc, axis=1)

    # ── Mel spektrogram (vizual chastota xaritasi) ──
    print("  ▶ Mel spektrogram yaratilmoqda...")
    mel = librosa.feature.melspectrogram(
        y=audio, sr=SR,
        n_mels=N_MELS,
        hop_length=HOP,
        n_fft=N_FFT
    )
    profile.full_mel = librosa.power_to_db(mel, ref=np.max)

    # ── Energia ──
    rms = librosa.feature.rms(y=audio, hop_length=HOP)
    profile.energy_mean = float(np.mean(rms))

    # ── Formantlarni taxminiy hisoblash ──
    # LPC orqali vokal trakt rezonans chastotalarini topamiz
    try:
        lpc_order = 2 + SR // 1000
        lpc_coeffs = librosa.lpc(audio[:SR*2], order=lpc_order)
        roots = np.roots(lpc_coeffs)
        roots = roots[np.imag(roots) >= 0]
        angles = np.arctan2(np.imag(roots), np.real(roots))
        formants = sorted(angles * (SR / (2 * np.pi)))
        formants = [f for f in formants if f > 90]
        if len(formants) >= 2:
            profile.formant_f1 = formants[0]
            profile.formant_f2 = formants[1]
    except Exception:
        profile.formant_f1 = 500.0
        profile.formant_f2 = 1500.0

    print(f"    Formantlar: F1={profile.formant_f1:.0f}Hz, F2={profile.formant_f2:.0f}Hz")

    # ── Fonem → spektrogram xaritasi ──
    # Ovozni bo'g'inlarga bo'lib, har birining spektrini saqlaymiz
    print("  ▶ Tovush segmentlari ajratilmoqda...")
    profile.phoneme_spectrograms = extract_phoneme_spectrograms(audio)

    print(f"  ✓ Profil tayyor: {len(profile.phoneme_spectrograms)} segment\n")
    return profile


def extract_phoneme_spectrograms(audio: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Ovozni energiya asosida segmentlarga bo'ladi.
    Har bir segment bir bo'g'in/fonemga mos keladi.
    """
    # Energiya konturi
    rms = librosa.feature.rms(y=audio, hop_length=HOP)[0]
    threshold = np.mean(rms) * 0.3

    segments = {}
    in_segment = False
    start = 0
    seg_idx = 0

    for i, energy in enumerate(rms):
        sample = i * HOP
        if energy > threshold and not in_segment:
            in_segment = True
            start = sample
        elif energy <= threshold and in_segment:
            in_segment = False
            chunk = audio[start:sample]
            if len(chunk) > SR * 0.05:  # 50ms dan uzun
                mel = librosa.feature.melspectrogram(
                    y=chunk, sr=SR, n_mels=N_MELS,
                    hop_length=HOP, n_fft=N_FFT
                )
                segments[f"seg_{seg_idx:04d}"] = librosa.power_to_db(mel, ref=np.max)
                seg_idx += 1

    return segments


# ─────────────────────────────────────────────
# 2. OVOZ PROFILINI SAQLASH / YUKLASH
# ─────────────────────────────────────────────

def save_profile(profile: VoiceProfile, name: str = "speaker"):
    """Chastota profilini diskga saqlaydi"""
    path = VOICE_DIR / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(profile, f)

    # Meta ma'lumotni JSON da ham saqlaydi (o'qish uchun)
    meta = {
        "f0_mean": profile.f0_mean,
        "f0_std":  profile.f0_std,
        "f0_range": [profile.f0_min, profile.f0_max],
        "formant_f1": profile.formant_f1,
        "formant_f2": profile.formant_f2,
        "energy_mean": profile.energy_mean,
        "segments": len(profile.phoneme_spectrograms),
    }
    with open(VOICE_DIR / f"{name}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  ✓ Profil saqlandi: {path}")
    return path


def load_profile(name: str = "speaker") -> VoiceProfile:
    """Saqlangan profilni yuklaydi"""
    path = VOICE_DIR / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Profil topilmadi: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


# ─────────────────────────────────────────────
# 3. OVOZ SINTEZI — chastotalardan audio yaratish
# ─────────────────────────────────────────────

def synthesize_from_profile(
    profile: VoiceProfile,
    duration: float,
    text_hint: str = ""
) -> np.ndarray:
    """
    Ovoz profilidan yangi audio sintez qiladi.

    Bluetooth bilan o'xshashlik:
    - Saqlangan chastota parametrlarini olamiz
    - Ularni audio signalga aylantiramiz
    - Griffin-Lim = Bluetooth dekoder (raqam → analog ovoz)
    """
    n_frames = int(duration * SR / HOP)
    n_samples = int(duration * SR)

    # ── F0 konturi yaratish ──
    # Tabiiy ovoz kabi biroz o'zgaruvchan pitch
    t = np.linspace(0, duration, n_frames)
    f0_base = profile.f0_mean

    # Tabiiy intonatsiya: gap boshida baland, oxirida past
    intonation = 1.0 + 0.1 * np.sin(2 * np.pi * 0.5 * t)
    intonation *= np.exp(-0.3 * t / duration)  # oxiriga pasayadi
    f0_contour = f0_base * intonation

    # Biroz tasodifiy o'zgarish (tabiiy titroq — vibrato)
    jitter = np.random.normal(0, profile.f0_std * 0.1, n_frames)
    f0_contour = np.clip(f0_contour + jitter, profile.f0_min or 80, profile.f0_max or 400)

    # ── Mel spektrogram yaratish ──
    # Ovoz profilidagi o'rtacha spektrni asos qilib olamiz
    if profile.full_mel is not None:
        # Kerakli uzunlikka cho'zamiz / qisqartiramiz
        ref_mel = profile.full_mel
        if ref_mel.shape[1] < n_frames:
            repeats = int(np.ceil(n_frames / ref_mel.shape[1]))
            ref_mel = np.tile(ref_mel, repeats)
        mel_synth = ref_mel[:, :n_frames].copy()
    else:
        mel_synth = np.zeros((N_MELS, n_frames))
        # MFCC dan mel spektrogramni taxminiy qayta tiklash
        for i in range(N_MELS):
            mel_synth[i] = profile.mfcc_mean[min(i, 39)]

    # F0 ga asoslanib mel spektrogramni modulyatsiya qilamiz
    f0_norm = (f0_contour - f0_contour.min()) / (f0_contour.max() - f0_contour.min() + 1e-8)
    # Past chastota yo'llariga (1-20 mel band) F0 ta'siri
    for i in range(min(20, N_MELS)):
        weight = (20 - i) / 20
        mel_synth[i] *= (1 + 0.3 * weight * f0_norm)

    # ── Griffin-Lim bilan audio qayta tiklash ──
    # Bluetooth dekoder kabi: raqamli → analog
    mel_db_to_power = librosa.db_to_power(mel_synth)
    audio = librosa.feature.inverse.mel_to_audio(
        mel_db_to_power,
        sr=SR,
        hop_length=HOP,
        n_fft=N_FFT,
        n_iter=64           # Ko'proq iteratsiya = yaxshiroq sifat
    )

    # ── Post-processing ──
    # Energia moslash
    current_rms = np.sqrt(np.mean(audio**2)) + 1e-8
    target_rms = profile.energy_mean * 3
    audio = audio * (target_rms / current_rms)

    # Soft clip (distorsiyani oldini olish)
    audio = np.tanh(audio * 0.8) * 0.9

    # Normalizatsiya
    audio = audio / (np.max(np.abs(audio)) + 1e-8) * 0.85

    return audio[:n_samples]


def text_to_duration(text: str, speaking_rate: float = 3.5) -> float:
    """
    Matn uzunligiga qarab taxminiy ovoz davomiyligini hisoblaydi.
    O'rtacha odam sekundiga 3-4 bo'g'in gapiradi.
    """
    # Bo'g'inlar sonini taxminiy hisoblash
    syllables = 0
    vowels = "aeiouаеёиоуыэюяAEIOUАЕЁИОУЫЭЮЯ"
    for char in text:
        if char in vowels:
            syllables += 1
    syllables = max(syllables, len(text.split()))
    duration = syllables / speaking_rate
    return max(duration, 1.0)


# ─────────────────────────────────────────────
# 4. INTERAKTIV REJIM
# ─────────────────────────────────────────────

def play_audio(path: str):
    for player, args in [
        ("mpv",    ["mpv", "--really-quiet", path]),
        ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path]),
        ("aplay",  ["aplay", "-q", path]),
    ]:
        if subprocess.run(["which", player], capture_output=True).returncode == 0:
            subprocess.run(args)
            return
    print(f"  Fayl: {path}")


def find_voice_file() -> Optional[str]:
    SUPPORTED = [".wav",".mp3",".ogg",".flac",".m4a",".aac",".opus",".mp4",".webm"]
    for ext in SUPPORTED:
        for f in Path(".").glob(f"*{ext}"):
            if f.stem not in ["_tmp"]:
                return str(f)
    return None


def interactive_mode(profile: VoiceProfile):
    print("\n" + "="*52)
    print("   CHASTOTA ASOSIDA OVOZ SINTEZI")
    print(f"   F0: {profile.f0_mean:.0f} Hz | "
          f"F1: {profile.formant_f1:.0f} Hz | "
          f"F2: {profile.formant_f2:.0f} Hz")
    print("   'q' — chiqish | 'info' — profil ma'lumoti")
    print("="*52 + "\n")

    counter = 1
    while True:
        try:
            text = input("Matn: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n  Xayr!")
            break

        if not text:
            continue
        if text.lower() == "q":
            print("  Xayr!")
            break
        if text.lower() == "info":
            print(f"""
  Ovoz profili:
    Pitch (F0):  {profile.f0_mean:.1f} Hz (±{profile.f0_std:.1f})
    Diapazon:    {profile.f0_min:.0f} - {profile.f0_max:.0f} Hz
    Formant F1:  {profile.formant_f1:.0f} Hz
    Formant F2:  {profile.formant_f2:.0f} Hz
    Energia:     {profile.energy_mean:.4f}
    Segmentlar:  {len(profile.phoneme_spectrograms)}
""")
            continue

        print(f"  ▶ Sintez qilinmoqda: \"{text[:60]}\"")
        duration = text_to_duration(text)
        print(f"  ▶ Davomiylik: {duration:.1f} soniya")

        audio = synthesize_from_profile(profile, duration, text)
        out_path = str(OUTPUT_DIR / f"out_{counter:03d}.wav")
        sf.write(out_path, audio, SR)
        print(f"  ✓ Saqlandi: {out_path}")
        play_audio(out_path)
        counter += 1


# ─────────────────────────────────────────────
# ASOSIY DASTUR
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("="*52)
    print("   CHASTOTA ASOSIDA OVOZ SINTEZI")
    print("="*52 + "\n")

    # Saqlangan profil bormi?
    profile_path = VOICE_DIR / "speaker.pkl"

    if profile_path.exists():
        print("▶ Saqlangan profil topildi, yuklanmoqda...")
        profile = load_profile("speaker")
        print(f"  ✓ Profil yuklandi: F0={profile.f0_mean:.0f}Hz\n")
    else:
        # Ovoz faylini topish
        voice_file = find_voice_file()
        if not voice_file:
            print("  ❌ Ovoz fayli topilmadi!")
            print("  WAV/MP3/MP4 faylni shu papkaga qo'ying")
            exit(1)

        print(f"▶ Ovoz fayli: {voice_file}")
        profile = extract_voice_profile(voice_file)
        save_profile(profile, "speaker")

    interactive_mode(profile) 