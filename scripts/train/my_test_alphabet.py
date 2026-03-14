# -*- coding: utf-8 -*-
"""
Created on Tue Oct  3 22:23:31 2023

@author: arula_5l7a56n
"""


#import cv2
import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from keras.utils.np_utils import to_categorical
#************************
my_data = pd.read_csv("C:\Projects\Ananth\python\A_Z Handwritten Data.csv").astype('float32')
print (my_data.head())

my_frame = pd.DataFrame(my_data)
my_frame.head()
my_frame.shape
my_frame.describe()
my_frame.isnull().sum()
x = my_frame.drop('0', axis = 1)
y = my_frame['0']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2)
x_train = np.reshape(x_train.values, (x_train.shape[0], 28, 28))
x_test = np.reshape(x_test.values, (x_test.shape[0], 28, 28))

print('Train Data Shape:', x_train.shape)
print('Test Data Shape:', x_test.shape)
word_dict = {
    0:'A',1:'B',2:'C',3:'D',4:'E',5:'F',6:'G',7:'H',8:'I',9:'J',10:'K',11:'L',12:'M',13:'N',14:'O',15:'P',16:'Q',17:'R',18:'S',19:'T',20:'U',21:'V',22:'W',23:'X', 24:'Y',25:'Z'
}
x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], x_train.shape[2], 1)
print("New shape of train data:", x_train.shape)

x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], x_test.shape[2], 1)
print("New shape of test data:", x_test.shape)

categorical_train = to_categorical(y_train, num_classes = 26, dtype = 'int')
print("New shape of train labels:", categorical_train.shape)

categorical_test = to_categorical(y_test, num_classes = 26, dtype = 'int')
print("New shape of test labels:", categorical_test.shape)

image_train = x_train
label_train = y_train

image_test = x_test
label_test = y_test 


#***********************
#mnist = tf.keras.datasets.mnist

#(image_train, label_train), (image_test, label_test) = mnist.load_data()

#normalise turns the image into a numpy array of value 0-1
train = tf.keras.utils.normalize(image_train, axis=1)
test = tf.keras.utils.normalize(image_test, axis=1)


model = tf.keras.models.Sequential()
#flatten converts the images into row
#relu solves vanishing gradients problem
#softmax rescales the data so that they are between 0 and 1
#model.add(tf.keras.layers.Flatten(input_shape=(28,28)))
model.add(tf.keras.layers.Flatten(input_shape=(26,26)))
model.add(tf.keras.layers.Dense(256, activation="relu"))
model.add(tf.keras.layers.Dense(256, activation="relu"))
model.add(tf.keras.layers.Dense(10, activation="softmax"))
#accuracy used to moniter loss in neural network but it not used in treaining the model
#model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=['accuracy'])
model.compile(optimizer="adam",loss="sparse_categorical_crossentropy")

#epoch - number of times the training data is passed throught the network 
model.fit(image_train,label_train, epochs=1)

model.save("alphabet.model")

#loss, accuracy = model.evaluate(image_test,label_test)
#print(loss)
#print(accuracy)
