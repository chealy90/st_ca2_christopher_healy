import os
import pandas as pd
import numpy as np
import ntpath
import matplotlib.pyplot as plt

from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

data_dir = "C:\\Users\\chris\\OneDrive - Dundalk Institute of Technology\\Year 4\\Smart Technologies\\st_ca2_Christopher_Healy\\training_data"
num_bins = 25
samples_per_bin = 100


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
    image_paths, steerings = load_steering_img(data_dir + 'IMG', data)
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

if __name__ == "__main__":
    main()
