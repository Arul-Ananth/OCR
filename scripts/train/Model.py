#Review to improve model accurqacy and performance 

import numpy as np
import pandas as pd
import cv2
#import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
#from sklearn.utils import shuffle
from keras.models import Sequential
from keras.layers import Dense, Flatten, Conv2D, MaxPool2D, Dropout
from keras.optimizers import Adam
#from keras.callbacks import ReduceLROnPlateau, EarlyStopping
from keras.utils import to_categorical

# Define functions for loading data, preprocessing, building model, training, etc.

 # Dictionary for getting characters from index values...
word_dict = {0:'A',1:'B',2:'C',3:'D',4:'E',5:'F',6:'G',7:'H',8:'I',9:'J',10:'K',11:'L',12:'M',13:'N',14:'O',15:'P',16:'Q',17:'R',18:'S',19:'T',20:'U',21:'V',22:'W',23:'X', 24:'Y',25:'Z'}


def load_data():
    # Load data from URL
    data = pd.read_csv(r"C:\Projects\Ananth\python\A_Z Handwritten Data.csv").astype('float32')
    # Split data the X - Our data , and y - the prdict label
    X = data.drop('0',axis = 1)
    y = data['0']
    # Reshaping the data in csv file so that it can be displayed as an image...
    #test size - take 20percent for training 
    train_x, test_x, train_y, test_y = train_test_split(X, y, test_size = 0.2)
    train_x = np.reshape(train_x.values, (train_x.shape[0], 28,28))
    test_x = np.reshape(test_x.values, (test_x.shape[0], 28,28))
    print("Train data shape: ", train_x.shape)
    print("Test data shape: ", test_x.shape)  
    #Reshaping the training & test dataset so that it can be put in the model...
    train_X = train_x.reshape(train_x.shape[0],train_x.shape[1],train_x.shape[2],1)
    #print("New shape of train data: ", train_X.shape)
    test_X = test_x.reshape(test_x.shape[0], test_x.shape[1], test_x.shape[2],1)
    #print("New shape of train data: ", test_X.shape)
    print ( "test_X",test_X)
    print ( "trainX",train_X)
    # Converting the labels to categorical values...
    #to_catorogical - convert the data to numeric values with no preference between them 
    train_label = to_categorical(train_y, num_classes = 26, dtype='int')    
    #print("New shape of train labels: ", train_label.shape)
    test_label = to_categorical(test_y, num_classes = 26, dtype='int')
    #print("New shape of test labels: ", test_label.shape)
    # Preprocess data
    return train_X, test_X, train_label, test_label

def build_model():
    # Build and compile the CNN model
    model = Sequential()
    #@@@@Why this line of code###########
    
   
    #@@@############
    model.add(Flatten(input_shape=(28,28,1)))
    model.add(Dense(256,activation ="relu"))
    model.add(Dropout(0.5))  # can adjust dropout rate as needed)
    model.add(Dense(256,activation ="relu"))
    model.add(Dropout(0.5))  
    model.add(Dense(26,activation ="softmax"))
    model.add(Dropout(0.5))  
    model.compile(optimizer = Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    #remove Dropout , risk overfitting

    return model
#why an different function , cant we do it in same function
def train_model(model, train_X, train_label, test_X, test_label):
    #normalise 
    train_X = train_X / 255.0
    test_X = test_X / 255.0

    # Train with a different batch size
    
    history = model.fit(train_X, train_label, epochs=1, validation_data=(test_X, test_label), batch_size=64)

    model.summary()
    model.save(r'HCR.model')
    
    # Displaying the accuracies & losses for train & validation set...

    #print("The validation accuracy is :", history.history['val_accuracy'])
    #print("The training accuracy is :", history.history['accuracy'])
    #print("The validation loss is :", history.history['val_loss'])
    #print("The training loss is :", history.history['loss'])

    predictions = model.predict(test_X)
    predicted_classes = np.argmax(predictions, axis=1)
    actual_classes = np.argmax(test_label, axis=1)

    #0misclassified_indices = np.where(predicted_classes != actual_classes)[0]

    # Train the model
    return history

'''def predict_external_image(model, image_path):
    # Predict characters in an external image

    img_copy = cv2.imread(image_path)
   
    img_copy = cv2.GaussianBlur(img_copy, (7,7), 0)
    img_gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)
    _, img_thresh = cv2.threshold(img_gray, 100, 255, cv2.THRESH_BINARY_INV)

    img_final = cv2.resize(img_thresh, (28,28))
    img_final =np.reshape(img_final, (1,28,28,1))


    img_pred = word_dict[np.argmax(model.predict(img_final))]



    print (img_pred)


    pass
'''
def main():
    train_X, test_X, train_label, test_label = load_data()
    model = build_model()
    history = train_model(model, train_X, train_label, test_X, test_label)
    image_path = "C:\Projects\Ananth\python\b.jpg"
    #predict_external_image(model, image_path)

if __name__ == '__main__':
    main()
