# import matplotlib.pyplot as plt
import tensorflow as tf
import warnings
import os
warnings.filterwarnings("ignore")   # Hide all warnings
from tensorflow import keras 
from keras import Sequential
from keras.callbacks import ModelCheckpoint
from keras.applications import MobileNetV2
from keras.models import Model,load_model
from keras.layers import Dense
from matplotlib import pyplot as plt
import seaborn as sns
import pathlib
import numpy as np

# batch size of image
batch_size = 16

# directory of images
data_dir = pathlib.Path("dataset")
image_count = len(list(data_dir.glob('*/*.jpg')))
print("Number of images:", image_count)

# classe present in dataset
CLASS_NAMES = np.array([item.name for item in data_dir.glob('*')])

# Data Augumentation on image
#20% val 80% Train
image_generator = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0/255, validation_split=0.2,
                                     rotation_range=20,
                                     zoom_range=0.15,
                                     width_shift_range=0.2,
                                     height_shift_range=0.2,
                                     shear_range=0.15,
                                     horizontal_flip=True,)


# extract train image data from dataset directory
trainDataset = image_generator.flow_from_directory(directory=str(data_dir), batch_size=batch_size,
                                                     classes=list(CLASS_NAMES),
                                                     target_size=(224, 224),
                                                     shuffle=True, subset="training")

# extract test image data from dataset directory
testDataset = image_generator.flow_from_directory(directory=str(data_dir), batch_size=batch_size,
                                                    classes=list(CLASS_NAMES),
                                                    target_size=(224, 224),
                                                    shuffle=True, subset="validation")

# Design CNN Model 
model = MobileNetV2(input_shape=(224, 224, 3))
model.summary()

#remove last layes
model.layers.pop()

# freeze all the weights of the model except the last 4 layers
for layer in model.layers[:-4]:
    layer.trainable = False
    
#O/p
output = Dense(2, activation="softmax")

# connect that dense layer to the model
output = output(model.layers[-1].output)
model = Model(inputs=model.inputs, outputs=output)

model.summary()
# Compile Model
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

checkpoint = ModelCheckpoint("model001.h5",
                             save_best_only=True,
                             verbose=1)

# train using the generators
history = model.fit(trainDataset,validation_data=testDataset,epochs=10, verbose=1, callbacks=[checkpoint])

# Save model
model.save("model001.h5")

# model evaluation
model.load_weights("model001.h5")
evaluation = model.evaluate(testDataset)
print("Val loss:", evaluation[0])
print("Val Accuracy:", evaluation[1]*100)

# Model Accuracy Graph
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')
plt.show()

# Model Loss Graph
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Test'], loc='upper left')
plt.show()