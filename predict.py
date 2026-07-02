import librosa
import numpy as np

from tensorflow.keras.models import load_model

model = load_model("emotion_model.h5")

classes = np.load(
    "emotion_classes.npy",
    allow_pickle=True
)


def extract_features(file_path):

    audio, sr = librosa.load(
        file_path,
        duration=3,
        offset=0.5
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    mfcc = np.mean(mfcc.T, axis=0)

    return mfcc


audio_file = input("Enter audio file path: ")

features = extract_features(audio_file)

features = features.reshape(1, 40, 1)

prediction = model.predict(features)

emotion = classes[np.argmax(prediction)]

print("\nPredicted Emotion:", emotion)