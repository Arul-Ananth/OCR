import os
import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("handwritten.model")

#for i in file_list:#-can be given in for loop 
file_list = ["C:\Projects\Ananth\python\9.png"] 
ans = "y"
while ans == "y":    
    file_list = file_list +[input ("give the file path" )]
    img = cv2.imread(file_list[-1],cv2.IMREAD_GRAYSCALE )
    #invert - convert into binary format
    img = np.invert(np.array([img]))
    print (img)
    prediction = model.predict(img)
    val = np.argmax(prediction)
    print(val)    
    ans = input ("do ypu want to continue ")
    

