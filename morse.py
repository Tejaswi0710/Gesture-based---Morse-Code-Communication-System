import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.preprocessing import LabelEncoder

# ---------------- DATASET ----------------
data = [
    ('A', '.-'), ('B', '-...'), ('C', '-.-.'), ('D', '-..'),
    ('E', '.'), ('F', '..-.'), ('G', '--.'), ('H', '....'),
    ('I', '..'), ('J', '.---'), ('K', '-.-'), ('L', '.-..'),
    ('M', '--'), ('N', '-.'), ('O', '---'), ('P', '.--.'),
    ('Q', '--.-'), ('R', '.-.'), ('S', '...'), ('T', '-'),
    ('U', '..-'), ('V', '...-'), ('W', '.--'), ('X', '-..-'),
    ('Y', '-.--'), ('Z', '--..'),
    ('0', '-----'), ('1', '.----'), ('2', '..---'),
    ('3', '...--'), ('4', '....-'), ('5', '.....'),
    ('6', '-....'), ('7', '--...'), ('8', '---..'),
    ('9', '----.')
]

# ---------------- ENCODING ----------------
def encode(morse, max_len=6):
    mapping = {'.': 1, '-': 2}
    arr = [mapping[c] for c in morse]
    arr += [0] * (max_len - len(arr))
    return arr[:max_len]

X = np.array([encode(m) for _, m in data])
y_labels = [l for l, _ in data]

le = LabelEncoder()
y = le.fit_transform(y_labels)

# ---------------- MODEL ----------------
model = Sequential([
    Input(shape=(6,)),
    Dense(16, activation='relu'),
    Dense(16, activation='relu'),
    Dense(len(set(y)), activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X, y, epochs=200, verbose=1)

# ---------------- SAVE TFLITE ----------------
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("../model/morse_model.tflite", "wb") as f:
    f.write(tflite_model)

print("Model saved!")