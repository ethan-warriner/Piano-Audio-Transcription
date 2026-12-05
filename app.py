import os
import sys
import subprocess
import tempfile
from pathlib import Path

import gradio as gr


# Configuration

MAGENTA_TRANSCRIBE = "/content/magenta-env/bin/onsets_frames_transcription_transcribe"
MAESTRO_CHECKPOINT_DIR = "/content/onsets-frames/maestro/train"
SOUNDFONT = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
MAX_AUDIO_SECONDS = 120
SYNTH_GAIN = 0.6

DEMO_FOLDER_URL = "https://drive.google.com/drive/folders/1r7bnIeZxBMdCTXTE2dF0K-pmCSdrmui3?usp=drive_link"
DEMO_DIR = Path("/content/amt_demo_samples")


# Download demo recordings

DEMO_DIR.mkdir(parents=True, exist_ok=True)

DOWNLOAD_COMPLETE = DEMO_DIR / ".download_complete"

if not DOWNLOAD_COMPLETE.exists():
    print("Downloading demo recordings...", flush=True)

    try:
        subprocess.run([
            sys.executable, "-m", "gdown",
            "--folder", DEMO_FOLDER_URL,
            "-O", str(DEMO_DIR) + "/",
            "--no-cookies"
        ], check=True, timeout=180)

        DOWNLOAD_COMPLETE.touch()

        print("Demo recordings downloaded.", flush=True)
        
    except (subprocess.Subprocesserror, OSError) as error:
        print("Could not download demo recordings:", error, flush=True)
else:
    print("Using previously downloaded demo recordings.", flush=True)
    

demo_samples = {
    str(p.relative_to(DEMO_DIR)): str(p)
    for p in sorted(DEMO_DIR.rglob("*"))
    if p.is_file()
    and p.suffix.lower() in {".wav", ".mp3", ".flac"}
}

print(f"Found {len(demo_samples)} demo recordings.", flush=True)


# Transcribe selected audio

def transcribe(source, uploaded_audio, demo_name):
  if source == "Demo recording":
     audio_path = demo_samples.get(demo_name)
  else:
     audio_path = uploaded_audio

  if not audio_path or not Path(audio_path).is_file():
     raise gr.Error("Please upload or select a recording.")

  # Check the recording length
  try:
    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path
    ], text=True, timeout=30))
  except (ValueError, subprocess.SubprocessError) as error:
    raise gr.Error("Could not read this audio file.") from error

  if not 0 < duration <= MAX_AUDIO_SECONDS:
    raise gr.Error(f"Audio must be at most {MAX_AUDIO_SECONDS} seconds.")

  # Create a separate working directory for each request
  folder = Path(tempfile.mkdtemp(prefix="amt_"))
  wav_path = str(folder / "input.wav")
  midi_path = wav_path + ".midi"
  predicted_path = str(folder / "predicted.wav")

  # Convert input to 16 kHz mono WAV
  subprocess.run([
      "ffmpeg", "-y", "-loglevel", "error",
      "-i", audio_path,
      "-ac", "1", "-ar", "16000", wav_path
  ], check=True, timeout=120)

  # Run pretrained Onsets and Frames on CPU
  subprocess.run([
      MAGENTA_TRANSCRIBE,
      f"--model_dir={MAESTRO_CHECKPOINT_DIR}",
      "--config=onsets_frames",
      "--hparams=use_cudnn=false",
      "--load_audio_with_librosa=true",
      wav_path
  ], check=True, timeout=600, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})

  if not Path(midi_path).is_file():
     raise gr.Error("Magenta did not generate a MIDI file.")
  
  # Synthesize predicted MIDI into audible piano audio
  subprocess.run([
      "fluidsynth", "-ni", "-q",
      "-g", str(SYNTH_GAIN),
      "-F", predicted_path,
      "-r", "44100",
      SOUNDFONT, midi_path
  ], check=True, timeout=120)

  return audio_path, predicted_path, midi_path


# Build Gradio interface
with gr.Blocks(title="Automatic Music Transcription") as app:
  gr.Markdown("# Automatic Music Transcription")
  gr.Markdown("Google Magenta | Onsets and Frames | MAESTRO")

  with gr.Row():
    # Left side: audio input
    with gr.Column(scale=1):
      source = gr.Radio(
         ["Upload recording", "Demo recording"],
         value="Upload recording",
         label="Input source"
      )
      audio = gr.Audio(
          sources=["upload"],
          type="filepath",
          label="Upload piano recording"
      )
      demo = gr.Dropdown(
          choices=list(demo_samples),
          label="Choose a provided demo recording",
          visible=False
      )
      gr.Markdown(f"Maximum recording length: {MAX_AUDIO_SECONDS} seconds.")
      button = gr.Button("Transcribe", variant="primary")

    # Right side: transcription results
    with gr.Column(scale=2):
      original = gr.Audio(label="Original audio", interactive=False)
      predicted = gr.Audio(label="Predicted audio", interactive=False)
      midi = gr.File(label="Download predicted MIDI", interactive=False)

  # Display the appropriate input control
  source.change(
     fn=lambda mode: (
        gr.update(visible=mode == "Upload recording"),
        gr.update(visible=mode == "Demo recording")
     ),
     inputs=source,
     outputs=[audio, demo],
     queue=False
  )

  # Run inference and display the results
  button.click(
      fn=transcribe,
      inputs=[source, audio, demo],
      outputs=[original, predicted, midi],
      concurrency_limit=1
  )


# Launch in a separate browser tab
if __name__ == "__main__":
    print("Launching Gradio interface...", flush=True)
    app.queue(max_size=8).launch(
        share=True,
        inline=False,
        debug=True,
        quiet=False,
        show_error=True,
        max_file_size="50mb",
        allowed_paths=[str(DEMO_DIR)]
    )
