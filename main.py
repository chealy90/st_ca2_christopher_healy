import numpy as np
import matplotlib.pyplot as plt
import tensorflow.keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Dropout, Flatten
from tensorflow.keras.layers import Conv2D, MaxPooling2D
import cv2
import pandas as pd
import random
import os
import ntpath
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
import matplotlib.image as mpimg

if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others": [bool, object, bytes, str, np.void],
    }
from imgaug import augmenters as iaa


from models import *

data_dir = "C:\\Users\\chris\\OneDrive - Dundalk Institute of Technology\\Year 4\\Smart Technologies\\st_ca2_Christopher_Healy\\training_data"
num_bins = 25
samples_per_bin = 100

'''
if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others": [bool, object, bytes, str, np.void],
    }
'''

def main():
    #load raw data
    data = load_data()

    #explore and balance raw data distribution
    bins, centre = bin_and_plot_data(data)
    balanced_data = balance_data(data, bins)
    plot_balanced_data(balanced_data, centre)

    #split data
    X_train, X_valid, y_train, y_valid, image_paths = split_data(balanced_data)
    print(X_train.shape)
    print(y_train.shape)

    plot_validation_training_distribution(y_train, y_valid)

    #apply preprocessing
    show_original_and_preprocessed_sample_image(image_paths)
    X_train, X_valid = apply_preprocessing(X_train, X_valid)

    #models
    model1 = nvidia_model()
    train_and_test_model(model1, X_train, y_train, X_valid, y_valid)









def load_data():
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
    data = pd.read_csv(os.path.join(data_dir, 'driving_log.csv'), names=columns)
    pd.set_option('display.width', None)
    data['center'] = data['center'].apply(path_leaf)
    data['left'] = data['left'].apply(path_leaf)
    data['right'] = data['right'].apply(path_leaf)

    return data

def path_leaf(path):
    head, tail = ntpath.split(path)
    return tail


def bin_and_plot_data(data):
    hist, bins = np.histogram(data['steering'], num_bins)
    print("Bins:")
    print(bins)
    centre = (bins[:-1] + bins[1:])*0.5
    plt.bar(centre, hist, width=0.05)
    plt.show()
    return bins, centre

def balance_data(data, bins):
    remove_list = []
    for i in range(num_bins):
        list_ = []
        for j in range(len(data['steering'])):
            if bins[i] <= data['steering'][j] <= bins[i+1]:
                list_.append(j)
        list_ = shuffle(list_)
        list_ = list_[samples_per_bin:]
        remove_list.extend(list_)

    print("Remove: ", len(remove_list))
    data = data.drop(data.index[remove_list])
    print("Remaining: ", len(data))
    return data

def plot_balanced_data(balanced_data, centre):
    hist, _ = np.histogram(balanced_data['steering'], num_bins)
    plt.bar(centre, hist, width=0.05)
    plt.plot((np.min(balanced_data['steering']), np.max(balanced_data['steering'])), (samples_per_bin, samples_per_bin))
    plt.show()

def split_data(data):
    image_paths, steerings = load_steering_img(data_dir + '\\IMG', data)
    X_train, X_valid, y_train, y_valid = train_test_split(image_paths, steerings, test_size=0.2, random_state=77)
    print(f"Training samples {len(X_train)}, Validation samples {len(X_valid)}")
    return X_train, X_valid, y_train, y_valid, image_paths

def load_steering_img(data_dir, data):
    image_path = []
    steerings = []
    correction = 0.2

    for i in range(len(data)):
        indexed_data = data.iloc[i]
        center, left, right = indexed_data['center'], indexed_data['left'], indexed_data['right']
        steering = float(indexed_data['steering'])

        image_path.append(os.path.join(data_dir, center.strip()))
        steerings.append(steering)
        image_path.append(os.path.join(data_dir, left.strip()))
        steerings.append(steering + correction)
        image_path.append(os.path.join(data_dir, right.strip()))
        steerings.append(steering - correction)

    image_paths = np.asarray(image_path)
    steerings = np.asarray(steerings)
    
    return image_paths, steerings

def plot_validation_training_distribution(y_train, y_valid):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(y_train, bins=num_bins, width=0.05, color='blue')
    axes[0].set_title('Training data')
    axes[1].hist(y_valid, bins=num_bins, width=0.05, color='red')
    axes[1].set_title('Validation data')
    plt.show()

def show_original_and_preprocessed_sample_image(image_paths):
    image = image_paths[100]
    original_image = mpimg.imread(image)
    preprocessed_image = image_preprocess(image)

    fig, axes = plt.subplots(1, 2, figsize=(15, 10))
    fig.tight_layout()
    axes[0].imshow(original_image)
    axes[0].set_title("Original Image")
    axes[1].imshow(preprocessed_image)
    axes[1].set_title("Preprocessed Image")
    plt.show()


def apply_preprocessing(X_train, X_valid):
    X_train = np.array(list(map(image_preprocess, X_train)))
    X_valid = np.array(list(map(image_preprocess, X_valid)))   
    return X_train, X_valid


def image_preprocess(img):
    img = mpimg.imread(img)
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255
    return img

def image_preprocess_no_imread(img):
     # Convert image to uint8 if it is float64/float32 (fix from chatgpt)
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = img * 255.0
        img = img.astype(np.uint8)

    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255
    return img

def train_and_test_model(model, X_train, y_train, X_valid, y_valid):
    print(model.summary)
    #history = model.fit(batch_generator(X_train, y_train, 100, 1), steps_per_epoch=100, epochs=20, validation_data=batch_generator(X_valid, y_valid, 100, 0), validation_steps = 100, verbose=1, shuffle=1)
    history = model.fit(batch_generator(X_train, y_train, 100, 1), steps_per_epoch=100, epochs=20, validation_data=batch_generator(X_valid, y_valid, 100, 0), validation_steps = 100, verbose=1, shuffle=1)
    model.save('basic_augmented_nvidia_model.keras')
    
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.legend(['training', 'validation'])
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.show()

def zoom(image_to_zoom):
    zoom_func = iaa.Affine(scale=(1, 1.3))
    z_image = zoom_func.augment_image(image_to_zoom)
    return z_image

def pan(image_to_pan):
    pan_func = iaa.Affine(translate_percent={"y":(-0.1, 0.1)})
    pan_image = pan_func.augment_image(image_to_pan)
    return pan_image

def img_random_brightness(image_to_brighten):
    image_to_brighten = image_to_brighten.astype(np.uint8)
    bright_func = iaa.Multiply((0.2, 1.2))
    bright_image = bright_func.augment_image(image_to_brighten)
    return bright_image

def img_random_flip(image_to_flip, steering_angle):
    #1 - flip horizontal, 0, vertical, -1 combo of both
    flipped_image = cv2.flip(image_to_flip, 1)
    steering_angle = - steering_angle
    return flipped_image, steering_angle

def random_augment(image_to_augment, steering_angle):
    #augment_image = mpimg.imread(image_to_augment)
    augment_image = image_to_augment
    if np.random.rand() < 0.5:
        augment_image = zoom(augment_image)
    if np.random.rand() < 0.5:
        augment_image = pan(augment_image)
    if np.random.rand() < 0.5:
        augment_image = img_random_brightness(augment_image)
    if np.random.rand() < 0.5:
        augment_image, steering_angle = img_random_flip(augment_image, steering_angle)  
    return augment_image, steering_angle  

# corrected with ChatGPT
def batch_generator(image_paths, steering_angles, batch_size, is_training):
    while True:
        batch_img = []
        batch_steering = []

        for i in range(batch_size):
            random_index = random.randint(0, len(image_paths) - 1)

            image = image_paths[random_index]
            steering = steering_angles[random_index]

            if is_training:
                im, steering = random_augment(image, steering)
            else:
                if isinstance(image, str):
                    im = mpimg.imread(image)
                else:
                    im = image

            img = image_preprocess_no_imread(im)

            batch_img.append(img)
            batch_steering.append(steering)

        yield np.asarray(batch_img), np.asarray(batch_steering)
    

if __name__ == "__main__":
    main()
