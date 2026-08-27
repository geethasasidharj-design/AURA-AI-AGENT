from groq import Groq
#from tools.speech_to_text import transcribe_audio


def transcribe_audio(
    client: Groq,
    audio_file
):
    """
    Convert recorded audio into text using Groq Whisper.
    """

    transcription = client.audio.transcriptions.create(
        file=audio_file,
        model="whisper-large-v3-turbo"
    )

    return transcription.text