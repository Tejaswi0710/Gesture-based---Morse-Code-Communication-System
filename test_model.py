import numpy as np
import tensorflow as tf

def encode(morse, max_len=6):
    mapping = {'.': 1, '-': 2}
    arr = [mapping[c] for c in morse]
    arr += [0] * (max_len - len(arr))
    return np.array(arr[:max_len])

interpreter = tf.lite.Interpreter(model_path="model/morse_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

test = encode("...-")  # V

interpreter.set_tensor(input_details[0]['index'], [test])
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]['index'])

print("Prediction:", np.argmax(output))