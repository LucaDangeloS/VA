#!/usr/bin/python3
import numpy as np
import cv2
import sys
import matplotlib.pyplot as plt


def adjustIntensity(inImage, inRange=[], outRange=[0, 1]):
    if ((inRange and len(inRange) != 2) or (len(outRange) != 2)):
        raise ValueError();



    return


def read_image_gray(filename):
    return cv2.imread(filename, cv2.IMREAD_GRAYSCALE)

def build_histogram(image, bins):
    bin_range = 256 / bins
    resolution = 0
    bins_array = np.asfarray(np.arange(bins))
    for i in image:
        for j in i:
            resolution += 1
            curr_bin = int(j / bin_range)
            bins_array[curr_bin] += 1

    for i in range(len(bins_array)):
        bins_array[i] = bins_array[i] / resolution
    
    return bins_array

# def build_histogram(image, bins):
#     return np.histogram(image, bins=bins, range=(0,1))

def plot_histogram(histogram, bins):
    plt.bar(np.arange(bins), histogram)
    plt.show()
    

if __name__ == '__main__':
    image = read_image_gray(sys.argv[1])
    print(image)
    hist = build_histogram(image, bins=10)
    plot_histogram(hist, bins=10)
    print(hist)
