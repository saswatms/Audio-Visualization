import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt
import librosa
import librosa.display

def readAudio(file_path):
    sample_rate, audio_data = wavfile.read(file_path)
    y, sr = librosa.load(file_path)
    return sample_rate, audio_data, y, sr

def plotWaveform(sample_rate, audio_data):
    plt.figure(figsize=(10, 4))
    plt.plot(np.arange(len(audio_data)) / sample_rate, audio_data)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title('Audio Waveform')
    plt.show()

def plotMFCCs(y, sr):
    mfccs = librosa.feature.mfcc(y=y, sr=sr)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfccs, x_axis='time')
    plt.colorbar(format='%+2.0f dB')
    plt.title('MFCCs')
    plt.show()

def tempo(y, sr):
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    return tempo, beats

def plotBeat(y, sr, beats):
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, aggregate=np.median)
    hop_length = 512
    fig, ax = plt.subplots(nrows=2, sharex=True)
    times = librosa.times_like(onset_env, sr=sr, hop_length=hop_length)
    M = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop_length)
    librosa.display.specshow(librosa.power_to_db(M, ref=np.max), y_axis='mel', x_axis='time', hop_length=hop_length, ax=ax[0])
    ax[0].label_outer()
    ax[0].set(title='Mel spectrogram')
    ax[1].plot(times, librosa.util.normalize(onset_env), label='Onset strength')
    ax[1].vlines(times[beats], 0, 1, alpha=0.5, color='r', linestyle='--', label='Beats')
    ax[1].legend()
    plt.show()

def main():
    print("Hello from audio!")
    sample_rate, audio_data, y, sr = readAudio("./output.wav")
    t, beats = tempo(y, sr)
    plotWaveform(sample_rate, audio_data)
    plotMFCCs(y, sr)
    print(f"Tempo of music: {t} BPM")
    plotBeat(y, sr, beats)

if __name__ == "__main__":
    main()
