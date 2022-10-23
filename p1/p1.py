#!/usr/bin/python3
from cgi import print_environ
import numpy as np
import cv2
import sys
import matplotlib.pyplot as plt

GRAYSCALE_RANGE = 256

### Apartados 3.1
# Adjust Intensity
def adjustIntensity(inImage, inRange=[], outRange=[0, 1]):
    if ((inRange and len(inRange) != 2) or (len(outRange) != 2)):
        raise ValueError();

    curr_min = np.min(inImage)
    curr_max = np.max(inImage)

    if (not inRange):
        inRange = [curr_min, curr_max]

    outImage = np.zeros(inImage.shape)
    for index_1, row in enumerate(inImage):
        for index_2, pixel in enumerate(row):
            pixel_relative = (pixel - curr_min) / (curr_max - curr_min)
            outImage[index_1][index_2] = (pixel_relative * (outRange[1] - outRange[0])) + outRange[0]

    return outImage

# Equalize intensity
def equalizeIntensity(inImage, nbins=256):
    hist = build_histogram(inImage, nbins)
    bin_range = GRAYSCALE_RANGE / nbins
    res = inImage.shape[0] * inImage.shape[1]
    accum_hist = np.cumsum(hist)
    outImage = np.zeros(inImage.shape, dtype=float)
    # Normalize 

    
    for index_1, row in enumerate(inImage):
        for index_2, pixel in enumerate(row):
            outImage[index_1][index_2] = accum_hist[int(pixel / bin_range)] / res
    print(outImage)
    return outImage


##########################################################################
def read_image_gray(filename):
    return np.divide(cv2.imread(filename, cv2.IMREAD_GRAYSCALE), 255.0)

def build_histogram(image, bins):
    bin_range = GRAYSCALE_RANGE / bins
    resolution = 0
    bins_array = np.asfarray(np.arange(bins))

    for row in image:
        for pixel in row:
            resolution += 1
            curr_bin = int(pixel*255 / bin_range)
            bins_array[curr_bin] += 1

    for row in range(len(bins_array)):
        bins_array[row] = bins_array[row] / resolution
    
    return bins_array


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

def show_image(image):
    plt.imshow(image, cmap='gray')
    plt.show()

if __name__ == '__main__':
    bins = int(sys.argv[2])
    image = read_image_gray(sys.argv[1])

    outImage = image

    for i in range(len(sys.argv) - 2):
        match sys.argv[i + 2]:
            case 'adjust':
                outImage = adjustIntensity(outImage, inRange=[0, 255], outRange=[0, 1])
            case 'histogram':
                hist = build_histogram(outImage, bins=bins)
                plot_histogram(hist, bins=bins)
            case 'equalize':
                outImage = equalizeIntensity(outImage, nbins=bins)
            case 'compare':
                compare_images(image, outImage)
            case _:
                pass