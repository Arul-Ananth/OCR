# -*- coding: utf-8 -*-
"""
Created on Tue Oct  3 22:21:34 2023

@author: arula_5l7a56n
"""
import tensorflow as tf 
import cv2

import numpy as np

model = tf.keras.models.load_model(r'model_hand.h5')
#file_list = file_list +[input ("give the file path" )]
img = cv2.imread(r"C:\Projects\Ananth\python\a.png",cv2.IMREAD_GRAYSCALE )
print ( img)

#invert - convert into binary format
img = np.invert(np.array([img]))
prediction = model.predict(img)
val = np.argmax(prediction)
print(val)




