# Handwritten Digit Recognition (MNIST)

This project implements a Feed-Forward Neural Network to recognize handwritten digits (0-9). It serves as a deep dive into Computer Vision and Neural Network layers.

##  Approach
I used **TensorFlow/Keras** to build a multi-layer model. 
* **Flattening:** To convert 2D images into 1D arrays.
* **Dropout (0.2):** Used to prevent the model from "memorizing" the training data.
* **Softmax:** To get probability scores for all 10 digits.

##  Performance
The model reaches **~97% accuracy** after just 5 epochs. I focused on making the architecture simple enough to run on a standard laptop CPU while maintaining high accuracy.

##  Setup
`pip install tensorflow matplotlib`
Then run `main.py`.
