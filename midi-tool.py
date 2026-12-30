import librosa
import soundfile as sf

import separate_func

y, sr = librosa.load("in/subeana.wav", sr=None)

y_h, y_p = separate_func.separate(y, multi_p=True)

sf.write("out/h.wav", y_h.T, sr)
sf.write("out/p.wav", y_p.T, sr)
