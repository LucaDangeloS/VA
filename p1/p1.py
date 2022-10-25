#!/usr/bin/python3
from cgi import print_environ
from copy import copy
import math
from turtle import reset
import numpy as np
import cv2
import sys
import matplotlib.pyplot as plt

GRAYSCALE_RANGE = 256

#####################################################################
########################### Apartados 3.1 ###########################

def adjustIntensity(inImage, inRange=[], outRange=[0, 1]):
    if ((inRange and len(inRange) != 2) or (len(outRange) != 2)):
        raise ValueError();

    curr_min = inImage.min()
    curr_max = inImage.max()

    if (not inRange):
        inRange = [curr_min, curr_max]

    outImage = np.zeros(inImage.shape)
    for index_1, row in enumerate(inImage):
        for index_2, pixel in enumerate(row):
            pixel_relative = (pixel - curr_min) / (curr_max - curr_min)
            outImage[index_1][index_2] = (pixel_relative * (outRange[1] - outRange[0])) + outRange[0]

    return outImage


def equalizeIntensity(inImage, nbins=256):
    hist = build_histogram(inImage, nbins)
    bin_range = GRAYSCALE_RANGE / nbins
    outImage = np.zeros(inImage.shape, dtype=float)
    
    n_accum_hist = hist.cumsum()
    interval = n_accum_hist.max() - n_accum_hist.min()
    n_accum_hist = (n_accum_hist - n_accum_hist.min()) / interval

    n_accum_hist = (n_accum_hist / n_accum_hist.max()) * (nbins - 1)

    # plt.plot(hist / hist.max())
    # plt.plot(n_accum_hist)
    # plt.show()
    for index_1, row in enumerate(inImage):
        for index_2, pixel in enumerate(row):
            curr_bin = int((pixel*255 / bin_range))
            outImage[index_1][index_2] = bin_array[curr_bin]

    hist = build_histogram(outImage, nbins)
    plt.plot(hist / hist.max())
    n_accum_hist = hist.cumsum()
    plt.plot(n_accum_hist / n_accum_hist.max())
    plt.show()
    return outImage

########################### Apartados 3.2 ###########################

def filterImage(inImage, kernel):
    np_kernel = np.matrix(kernel)
    outImage = np.zeros(inImage.shape)
    kernel_size = int((len(kernel) - 1 if (len(kernel) % 2 != 0) else len(kernel)) / 2)
    # Later handle even sized kernels...
    expanded_image = expandImage(inImage, int(kernel_size))

    for i1, row in enumerate(inImage):
        for i2 in range(len(row)):
            outImage[i1][i2] = mean_kernel(expanded_image, np_kernel, i1, i2, kernel_size)
    return outImage


def gaussKernel1D(sigma):
    kernel_limits = 3*sigma
    N = 2*(kernel_limits) + 1
    kernel = np.zeros(N)
    for x in range(-kernel_limits, kernel_limits + 1):
        kernel[x + kernel_limits] = (math.exp(-(x**2) / (2*sigma**2))) / (sigma * math.sqrt(2 * math.pi))
    return kernel


def gaussianFilter(inImage, sigma):
    kernel = gaussKernel1D(sigma)
    outImage = apply_1d_kernel(inImage, kernel)
    outImage = apply_1d_kernel(outImage.T, kernel)
    return outImage.T


def medianFilter(inImage, filterSize):
    outImage = np.zeros(inImage.shape)
    offset = filterSize // 2
    expandedImage = (expandImage(inImage, offset) * 255).astype(int)
    for i1, row in enumerate(inImage):
        for i2 in range(len(row)):
            outImage[i1][i2] = np.median(expandedImage[i1:i1+filterSize, i2:i2+filterSize])
    return np.divide(outImage, 255.0)

###########################################################################
########################### Auxiliary Functions ###########################
def mean_kernel(inImage, kernel, row, col, kernel_size):
    window = inImage[row:row+kernel_size, col:col+kernel_size]
    kernelSum = kernel.sum()
    return np.divide(np.multiply(window, kernel).sum(), kernelSum)


def apply_1d_kernel(inImage, kernel):
    kernel_size = len(kernel) // 2
    expandedImage = expandImage(inImage, kernel_size)
    outImage = np.zeros(inImage.shape)
    for i1, row in enumerate(inImage):
        for i2 in range(len(row)):
            outImage[i1][i2] = (expandedImage[i1+kernel_size][i2:i2+2*kernel_size+1] * kernel).sum()
    return outImage

# Expands image by x pixels on each direction by cloning the border
def expandImage(inImage, pixels):
    outImage = np.zeros((len(inImage) + pixels*2, len(inImage[0]) + pixels*2))
    for index_1, row in enumerate(inImage):
        for index_2, pixel in enumerate(row):
            outImage[index_1 + pixels][index_2 + pixels] = pixel
    copyRow_top = inImage[0][0:-1]
    copyRow_bottom = inImage[-1][0:-1]
    
    # Copy top and bottom rows
    for index in range(pixels):
        outImage[index][pixels:-pixels-1] = copyRow_top
        outImage[-index - 1][pixels:-pixels-1] = copyRow_bottom
    
    t_inImage = inImage.transpose()
    copyCol_top = t_inImage[0][0:-1]
    copyCol_bottom = t_inImage[-1][0:-1]
    outImage = outImage.transpose()
    
    # Copy side columns
    for index in range(pixels):
        outImage[index][pixels:-pixels-1] = copyCol_top
        outImage[-index - 1][pixels:-pixels-1] = copyCol_bottom

    # Copy corners
    for index_1 in range(pixels+1):
        for index_2 in range(pixels+1):
            outImage[index_1][index_2] = inImage[0][0]
            outImage[index_1][-index_2 - 1] = inImage[0][-1]
            outImage[-index_1 - 1][index_2] = inImage[-1][0]
            outImage[-index_1 - 1][-index_2 - 1] = inImage[-1][-1]

    return outImage.transpose()


def read_image_gray(filename):
    return np.divide(cv2.imread(filename, cv2.IMREAD_GRAYSCALE), 255.0)


def build_histogram(image, bins):
    bin_range = GRAYSCALE_RANGE / bins
    bins_array = np.asfarray(np.zeros(bins))

    for row in image:
        for pixel in row:
            curr_bin = int(pixel*255 / bin_range)
            bins_array[curr_bin] += 1

    return bins_array


def plot_histogram(histogram, bins):
    plt.bar(np.arange(bins), histogram)
    plt.show()


def compare_images(pre_image, post_image):
    plt.subplot(121)
    plt.imshow(pre_image, cmap='gray', vmin=0, vmax=1)
    plt.title('Pre')
    plt.xticks([])
    plt.yticks([])
    plt.subplot(122)
    plt.imshow(post_image, cmap='gray', vmin=0, vmax=1)
    plt.title('Post')
    plt.xticks([])
    plt.yticks([])
    plt.show()

def show_image(image):
    plt.imshow(image, cmap='gray', vmin=0, vmax=1)
    plt.show()

##### Methods for checking if functions were done correctly #####

def compare_equalize_hist(filename):
    img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
    return np.divide(cv2.equalizeHist(img), 255.0)

def compare_gaussian_1d(inImage, sigma):
    return cv2.GaussianBlur(inImage, (2*3*sigma + 1, 1), sigma)

def compare_gaussian_filter(inImage, sigma):
    size = 2*3*sigma + 1
    return cv2.GaussianBlur(inImage, (size, size), sigma)

def compare_median_filter(filename, size):
    img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
    return np.divide(cv2.medianBlur(img, size), 255.0)

#################################################################
#################################################################
##### Main #####

if __name__ == '__main__':
    image = read_image_gray(sys.argv[1])

    try:
        bins = int(sys.argv[2])
        args_displc = 2
    except:
        bins = GRAYSCALE_RANGE
        args_displc = 1

    outImage = image
    kernel3 = [ [1, 2, 1], 
                [2, 3, 2],
                [1, 2, 1] ]
    kernel5 = [ [1, 1, 2, 1, 2], 
                [1, 1, 3, 1, 1], 
                [2, 3, 9, 3, 1],
                [1, 1, 3, 1, 1],
                [1, 1, 2, 1, 1] ]
    kernelBase = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    kernel = kernelBase

    for i in range(len(sys.argv) - args_displc):
        j = i + args_displc
        match sys.argv[j].lower():

            # Apartados 3.1
            case 'adjust':
                outImage = adjustIntensity(outImage, inRange=[], outRange=[0, 1])
            case 'histogram':
                hist = build_histogram(outImage, bins=bins)
                plot_histogram(hist, bins=bins)
            case 'equalize':
                outImage = equalizeIntensity(outImage, nbins=bins)

            case 'compare':
                compare_images(image, outImage)
            case 'show':
                show_image(outImage)

            # Apartados 3.2
            case '1d_gaussian':
                sigma = int(sys.argv[j + 1])
                outImage = apply_1d_kernel(image, gaussKernel1D(sigma))
            case 'filterimage':
                outImage = filterImage(outImage, kernel)
            case 'gaussian_filter':
                sigma = int(sys.argv[j + 1])
                outImage = gaussianFilter(outImage, sigma)
            case 'median_filter':
                n = int(sys.argv[j + 1])
                outImage = medianFilter(outImage, n)

            # Print and debug
            case 'show_expanded':
                outImage = expandImage(outImage, int(sys.argv[j + 1]))
            case 'print_gauss_kernel_1d':
                sigma = int(sys.argv[j + 1])
                kernel = gaussKernel1D(sigma)
                print(kernel, kernel[kernel.size//2], kernel.size, kernel.sum())
                plt.plot(np.arange(-sigma*3, sigma*3+1), kernel)
                plt.show()

                
            # Compare with library functions
            case 'check_eq':
                compare_images(outImage, compare_equalize_hist(sys.argv[1]))
            case 'check_eq_histogram':
                hist = build_histogram(compare_equalize_hist(sys.argv[1]), bins=bins)
                plot_histogram(hist, bins=bins)
            case 'compare_gauss_1d':
                sigma = int(sys.argv[j + 1])
                outImage = apply_1d_kernel(image, gaussKernel1D(sigma))
                refImage = compare_gaussian_1d(image, sigma)
                compare_images(outImage, refImage)
            case 'compare_gaussian_filter':
                sigma = int(sys.argv[j + 1])
                outImage = gaussianFilter(image, sigma)
                refImage = compare_gaussian_filter(image, sigma)
                compare_images(outImage, refImage)
            case 'compare_median_filter':
                n = int(sys.argv[j + 1])
                outImage = medianFilter(image, n)
                refImage = compare_median_filter(sys.argv[1], n)
                # compare_images(outImage, refImage)
            case _:
                pass
