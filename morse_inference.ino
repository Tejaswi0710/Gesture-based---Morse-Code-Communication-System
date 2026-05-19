#include "model.h"  // converted TFLite model
#include <TensorFlowLite.h>

void setup() {
  Serial.begin(9600);
}

void loop() {

  float input[6] = {1,1,1,0,0,0}; // example Morse

  // run inference
  interpreter->Invoke();

  float* output = output_tensor->data.f;

  int best = 0;
  for(int i=0;i<36;i++){
    if(output[i] > output[best]) best = i;
  }

  char result = 'A' + best;

  Serial.println(result);
  delay(1000);
}