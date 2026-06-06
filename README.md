# yt-single-video-transcriber-v1

Scarica un singolo video YouTube come MP4, estrae l'audio in MP3, lo converte in WAV e lo trascrive con whisper.cpp.

## Prerequisiti

- [uv](https://github.com/astral-sh/uv) — gestore pacchetti Python
- [ffmpeg](https://ffmpeg.org/) — installabile con `brew install ffmpeg`
- [whisper.cpp](https://github.com/ggerganov/whisper.cpp) — compilato localmente con il modello desiderato

## Configurazione

Modifica `config.json` prima del primo utilizzo:

```json
{
  "output_dir": "output",
  "whisper_dir": "/percorso/a/whisper.cpp",
  "whisper_model": "models/ggml-large-v3-turbo.bin",
  "language": "it",
  "output_mp4": false,
  "output_mp3": false,
  "output_wav": false,
  "output_txt": true
}
```

| Campo | Descrizione |
|-------|-------------|
| `output_dir` | Cartella di output (relativa allo script o percorso assoluto) |
| `whisper_dir` | Percorso alla directory radice di whisper.cpp |
| `whisper_model` | Percorso del modello relativo a `whisper_dir` |
| `language` | Lingua per la trascrizione (es. `it`, `en`) |
| `output_mp4` | Se `true`, conserva il file MP4 scaricato |
| `output_mp3` | Se `true`, conserva il file MP3 estratto |
| `output_wav` | Se `true`, conserva il file WAV convertito |
| `output_txt` | Se `true`, salva la trascrizione in `.txt` |

## Utilizzo

```bash
uv run main.py <youtube-url>
```

### Opzioni

```
uv run main.py <url> [--output-dir PATH] [--language LANG]
```

| Opzione | Descrizione |
|---------|-------------|
| `--output-dir` | Sovrascrive `output_dir` da config.json |
| `--language` | Sovrascrive `language` da config.json |

### Esempi

```bash
# Trascrivi un video in italiano
uv run main.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

# Forza la lingua inglese e salva in una cartella specifica
uv run main.py "https://youtu.be/dQw4w9WgXcQ" --language en --output-dir ~/Desktop/trascrizioni
```

## Output

Per ogni video viene creata una sottocartella in `output_dir` con il nome `<slug-titolo>-<video-id>/`. Al suo interno troverai il file `.txt` con la trascrizione e, se abilitati nella config, i file MP4/MP3/WAV.
