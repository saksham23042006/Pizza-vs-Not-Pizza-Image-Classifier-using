# Pizza-vs-Not-Pizza-Image-Classifier-using
This project builds a Convolutional Neural Network (CNN) in PyTorch that looks at a food image and decides if it is pizza or not pizza.

Data: Images from two folders (pizza and not pizza), resized to 150×150 and scaled to 0–1.
Model: 3 convolution blocks (Conv, ReLU, MaxPool) followed by 2 fully connected layers.
Training: 10 epochs using Adam optimizer and BCEWithLogitsLoss.
Testing: Accuracy score and confusion matrix on 20% held-out data.
Prediction: Takes a new image and prints PIZZA or NOT PIZZA.
Tools: Python, PyTorch, OpenCV, NumPy, scikit-learn, Matplotlib.
