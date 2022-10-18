#!/usr/bin/python3
import numpy as np
import cv2
import sys
import matplotlib.pyplot as plt


def adjustIntensity(inImage, inRange=[], outRange=[0, 1]):
    if ((inRange and len(inRange) != 2) or (len(outRange) != 2)):
        raise ValueError();

    if (not inRange):
        inRange = [np.min(inImage), np.max(inImage)]

    outImage = np.zeros(inImage.shape)
    for i in range(inImage.shape[0]):
        for j in range(inImage.shape[1]):
            outImage[i][j] = (inImage[i][j] - inRange[0]) * (outRange[1] - outRange[0]) / (inRange[1] - inRange[0]) + outRange[0]

    return outImage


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

##### Auxiliary methods #####

def plot_histogram(histogram, bins):
    plt.bar(np.arange(bins), histogram)
    plt.show()

def compare_images(pre_image, post_image):
    plt.subplot(121), plt.imshow(pre_image, cmap='gray')
    plt.title('Pre'), plt.xticks([]), plt.yticks([])
    plt.subplot(122), plt.imshow(post_image, cmap='gray')
    plt.title('Post'), plt.xticks([]), plt.yticks([])
    plt.show()

if __name__ == '__main__':
    image = read_image_gray(sys.argv[1])
    print(image)
    hist = build_histogram(image, bins=10)
    outImage = adjustIntensity(image, inRange=[0, 255], outRange=[0, 1])
    # plot_histogram(hist, bins=10)
    compare_images(image, outImage)
    print(hist)
