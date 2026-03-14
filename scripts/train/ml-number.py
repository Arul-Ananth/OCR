import os
#import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

mnist = tf.keras.datasets.mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()

#normalise turns the image into a numpy array of value 0-1
x_train = tf.keras.utils.normalize(x_train)
x_test = tf.keras.utils.normalize(x_test)

#print (x_train)
model = tf.keras.models.Sequential()
#flatten converts the images into row
#relu solves vanishing gradients problem
#softmax rescales the data so that they are between 0 and 1
model.add(tf.keras.layers.Flatten(input_shape=(28,28)))
model.add(tf.keras.layers.Dense(256, activation="relu"))
model.add(tf.keras.layers.Dense(256, activation="relu"))
model.add(tf.keras.layers.Dense(10, activation="softmax"))
#accuracy used to moniter loss in neural network but it not used in treaining the model
model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=['accuracy'])

#epoch - number of times the training data is passed throught the network 
model.fit(x_train,y_train, epochs=1, verbose=2,max_queue_size=5,workers=4)

model.save("handwritten.model")

loss, accuracy = model.evaluate(x_test,y_test)
print(loss)
print(accuracy)

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

#mnist = tf.keras.datasets.mnist

#(x_train, y_train), (x_test, y_test) = mnist.load_data()

model = tf.keras.models.load_model("handwritten.model")

#loss, accuracy = model.evaluate(x_test,y_test)
#print(loss)
#print(accuracy)

count = 0

#for count in 10 :
img = cv2.imread("test.png")[:,:, 0]
img = np.invert(np.array([img]))
prediction = model.predict(img)
val = np.argmax(prediction)
print(val)




