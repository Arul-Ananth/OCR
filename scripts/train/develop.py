#author - arul 
import tensorflow as tf 
import gzip
import os
import numpy as np
#from keras.utils.data_utils import get_file
#from tensorflow.python.util.tf_export import keras_export
import matplotlib.pyplot as plt



files = [
      'train-labels-idx1-ubyte.gz', 'train-images-idx3-ubyte.gz',
      't10k-labels-idx1-ubyte.gz', 't10k-images-idx3-ubyte.gz' ]

with gzip.open(files[0], 'rb') as lbpath:
    y_train = np.frombuffer(lbpath.read(), np.uint8, offset=8)

with gzip.open(files[1], 'rb') as imgpath:
    x_train = np.frombuffer(
       imgpath.read(), np.uint8, offset=16).reshape(len(y_train), 28, 28)

with gzip.open(files[2], 'rb') as lbpath:
    y_test = np.frombuffer(lbpath.read(), np.uint8, offset=8)

with gzip.open(files[3], 'rb') as imgpath:
    x_test = np.frombuffer(imgpath.read(), np.uint8, offset=16).reshape(len(y_test), 28, 28)


train_images = x_train
train_labels = y_train
test_images = x_test
test_labels = y_test


#print (y_train)

class_names = [0,1,2,3,4,5,6,7,8,9]

train_images = train_images / 255.0

test_images = test_images / 255.0

layerList = [tf.keras.layers.Flatten(input_shape=(28, 28)),
tf.keras.layers.Dense(128, activation='relu'),
tf.keras.layers.Dense(10)]


model = tf.keras.Sequential(layerList)
#adam extension to stochastic gradient decent algorithm
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

model.fit(train_images, train_labels, epochs=5)

test_loss, test_acc = model.evaluate(test_images,  test_labels, verbose=2)

predictions = model.predict(x_test)

#print('Predict', predictions)
print("number the model is most confident in ",np.argmax(predictions[0]))

model.save('numb.h5')

print('\nTest accuracy:', test_acc)


