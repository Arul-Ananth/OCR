#author - arul and sarvesh 
import tensorflow as tf 

import numpy as np

import os
import gzip
import matplotlib.pyplot as plt 
import cv2
import numpy as np 


model = tf.keras.models.load_model('numb.h5')
#z = input()
#a = [z]
a = ["test1.jpg"]
img = cv2.imread(a[0],0)




b = np.random.randint(15,size = (50,28,28))
i = 0 

while i < 28 :
    b[0][i]= 255 - img[i]
    i = i + 1 
#print(b)

x_test = b
    
probability_model = tf.keras.Sequential([model])
#probability_model = tf.keras.Sequential([model, 
#                                         tf.keras.layers.Softmax()])
predictions = probability_model.predict(x_test)

print ("how confident the model is on 1-0 scale that an image is an particular number ")
print(" 0  1  2  3  4  5  6  7  8  9")

print(predictions[0])
c = []
c = predictions[0]
c= c*100
#print (c)
#print (type(c))

x = ["0","1","2","3","4","5","6","7","8","9",]
h = ["red","Orange","Yellow","blue"]


plt.imshow(img,cmap= "gray")
plt.title('handwritten')
plt.axis("on")
plt.show()
plt.bar(x,c,color=h,width=0.5,linewidth=20)
plt.xlabel("Test")
plt.ylabel("Accuracy")
plt.title("Accuracy of the HandWritting Recognition program:")
plt.show()



#print(x_test[0,0])
"""plt.figure()
plt.imshow(x_test[0])
plt.colorbar()
plt.grid(False)
plt.show()"""