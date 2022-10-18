#!/usr/bin/python3
import numpy as np
import cv2
import sys
import matplotlib.pyplot as plt

GRAYSCALE_RANGE = 256

def adjustIntensity(inImage, inRange=[], outRange=[0, 1]):
    if ((inRange and len(inRange) != 2) or (len(outRange) != 2)):
        raise ValueError();

    if (not inRange):
        inRange = [np.min(inImage), np.max(inImage)]

    outImage = np.zeros(inImage.shape)
    for row in inImage:
        for pixel in row:
            # TODO: Fix this
            pixel = (pixel - inRange[0]) * (outRange[1] - outRange[0]) / (inRange[1] - inRange[0]) + outRange[0]

    return outImage


def read_image_gray(filename):
    return cv2.imread(filename, cv2.IMREAD_GRAYSCALE)

def build_histogram(image, bins):
    bin_range = GRAYSCALE_RANGE / bins
    resolution = 0
    bins_array = np.asfarray(np.arange(bins))

    for row in image:
        for pixel in row:
            resolution += 1
            curr_bin = int(pixel / bin_range)
            bins_array[curr_bin] += 1

    for row in range(len(bins_array)):
        bins_array[row] = bins_array[row] / resolution
    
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
    bins = int(sys.argv[2])
    
    image = read_image_gray(sys.argv[1])
    hist = build_histogram(image, bins=bins)

    outImage = adjustIntensity(image, inRange=[0, 255], outRange=[0, 1])
    plot_histogram(hist, bins=bins)
    # compare_images(image, outImage)