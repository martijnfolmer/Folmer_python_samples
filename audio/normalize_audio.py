"""
    This script will do peak normalization for sound files in a directory we pass to it, and stores them with the
    extra name _normalized

    As far as I can tell, it works like this:
    - Measures peak amplitude
    - finds out how many decibels below dBFS that sound sits (dBFS = digital full scale)
    - applies uniform gain : boosts every sample in the file by the amount calculated before, so the peak will land
    around 0 dBFS

    TODO: So this is kind of sensitive to 1 single loud noise, going to have to think on that later. Maybe do it per segment? Outlier detection? Normalize based on several audio files?

    WARNING: this requires ffmpeg installed on your machine

    created by : Martijn Folmer
    on 13-12-26
"""

from pathlib import Path
from pydub import AudioSegment, effects

# TODO: test for each audio type if it works
AUDIO_EXTENSIONS = {
    ".mp3", ".aac", ".m4a", ".ogg", ".oga", ".opus", ".wma",
    ".mp2", ".amr", ".ac3", ".flac", ".alac", ".ape", ".wv",
    ".tta", ".wav", ".aiff", ".aif", ".aifc", ".au", ".caf",
}


def normalize_sound(audio_path: Path, format_output: str = "wav") -> None:
    raw_sound = AudioSegment.from_file(audio_path)
    normalized_sound = effects.normalize(raw_sound)

    output_path = audio_path.with_name(f"{audio_path.stem}_normalized.{format_output}")
    normalized_sound.export(output_path, format=format_output)


def normalize_sounds_in_directory(dir_path: str | Path, format_output : str = "wav") -> None:
    directory = Path(dir_path)
    if not directory.is_dir():
        print(f"ERROR: {directory} does not exist or is not a directory")
        return

    for i_file, file_path in enumerate(directory.iterdir()):
        print(f"We are at file number : {i_file} : {file_path}")
        if (
            file_path.is_file()
            and file_path.suffix.lower() in AUDIO_EXTENSIONS
            and not file_path.stem.endswith("_normalized")
        ):
            try:
                normalize_sound(file_path, format_output)
            except Exception as e:
                print(f"Failed to process {file_path.name}: {e}")


if __name__ == "__main__":
    normalize_sounds_in_directory("C:/Users/marti/Downloads/test_sfx") # optionally add the format_output for a type of output.