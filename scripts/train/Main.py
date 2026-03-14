
#import cv2
import tensorflow as tf

mnist = tf.keras.datasets.mnist

(image_train, label_train), (image_test, label_test) = mnist.load_data()

#normalise turns the image into a numpy array of value 0-1
train = tf.keras.utils.normalize(image_train, axis=1)
test = tf.keras.utils.normalize(image_test, axis=1)


model = tf.keras.models.Sequential()
#flatten converts the images into row
#relu solves vanishing gradients problem
#softmax rescales the data so that they are between 0 and 1
#model.add(tf.keras.layers.Flatten(input_shape=(28,28)))
model.add(tf.keras.layers.Flatten(input_shape=(28,28)))
model.add(tf.keras.layers.Dense(256, activation="relu"))
model.add(tf.keras.layers.Dense(256, activation="relu"))
model.add(tf.keras.layers.Dense(10, activation="softmax"))
#accuracy used to moniter loss in neural network but it not used in treaining the model
#model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=['accuracy'])
model.compile(optimizer="adam",loss="sparse_categorical_crossentropy")

#epoch - number of times the training data is passed throught the network 
model.fit(image_train,label_train, epochs=50)

model.save("handwritten.model")

#loss, accuracy = model.evaluate(image_test,label_test)
#print(loss)
#print(accuracy)
