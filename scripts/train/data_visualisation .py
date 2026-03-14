#author - arul 
import matplotlib.pyplot as plt
import tensorflow as tf
import gzip
import numpy as np 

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
class_names = [0,1,2,3,4,5,6,7,8,9]

plt.figure(figsize=(10,10))
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(train_images[i], cmap=plt.cm.binary)
    plt.xlabel(class_names[train_labels[i]])
plt.show()
