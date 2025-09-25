from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
import librosa
import soundfile as sf
import whisper
from gtts import gTTS
import os
import uuid

# Création de l'application FastAPI
app = FastAPI(title="Voice Processing App")

# Charger le modèle Whisper une seule fois (speech-to-text)
stt_model = whisper.load_model("base")

# Répertoire temporaire pour stocker les fichiers
os.makedirs("temp_audio", exist_ok=True)


# 1️⃣ Route : Changer la voix (pitch shift)
@app.post("/change-voice/")
async def change_voice(file: UploadFile = File(...), n_steps: int = 4):
    """
    Change la voix en appliquant un effet (ex: +4 = plus aigu, -4 = plus grave).
    """
    input_path = f"temp_audio/{uuid.uuid4()}_{file.filename}"
    output_path = input_path.replace(".wav", "_changed.wav")

    # Sauvegarder le fichier uploadé
    with open(input_path, "wb") as f:
        f.write(await file.read())

    # Charger et appliquer effet
    y, sr = librosa.load(input_path, sr=None)
    y_changed = librosa.effects.pitch_shift(y, sr, n_steps=n_steps)

    # Sauvegarder le résultat
    sf.write(output_path, y_changed, sr)

    return FileResponse(output_path, media_type="audio/wav")


# 2️⃣ Route : Remplacer la voix (STT → TTS)
@app.post("/replace-voice/")
async def replace_voice(file: UploadFile = File(...), language: str = "en"):
    """
    Remplace une voix par une voix synthétique (TTS).
    - Transcrit l'audio en texte
    - Re-génère avec gTTS
    """
    input_path = f"temp_audio/{uuid.uuid4()}_{file.filename}"
    output_path = input_path.replace(".wav", "_tts.wav")

    with open(input_path, "wb") as f:
        f.write(await file.read())

    # Étape 1 : Transcrire
    result = stt_model.transcribe(input_path)
    text = result["text"]

    # Étape 2 : Synthèse vocale
    tts = gTTS(text=text, lang=language)
    tts.save(output_path)

    return FileResponse(output_path, media_type="audio/wav")


# 3️⃣ Route : Transcrire en texte uniquement
@app.post("/transcribe/")
async def transcribe(file: UploadFile = File(...)):
    """
    Convertit la voix en texte avec Whisper.
    """
    input_path = f"temp_audio/{uuid.uuid4()}_{file.filename}"

    with open(input_path, "wb") as f:
        f.write(await file.read())

    result = stt_model.transcribe(input_path)
    return JSONResponse({"text": result["text"]})

@app.post("/text-to-voice/")
async def text_to_voice(text: str = Form(...), language: str = Form("en")):
    """
    Convertit un texte directement en audio avec gTTS
    """
    output_path = f"temp_audio/{uuid.uuid4()}_tts.wav"
    tts = gTTS(text=text, lang=language)
    tts.save(output_path)
    return FileResponse(output_path, media_type="audio/wav")
