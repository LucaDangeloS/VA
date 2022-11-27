#!/usr/bin/python3
import math
from time import sleep
import numpy as np
import cv2
import sys
import matplotlib.pyplot as plt
from math import ceil
# P2: 7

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
    outImage = np.zeros(inImage.shape, dtype=float)
    
    n_accum_hist = hist.cumsum()
    
    n_accum_hist_m = np.ma.masked_equal(n_accum_hist, 0) 
    interval = (n_accum_hist_m.max() - n_accum_hist_m.min())
    n_accum_hist_m = (n_accum_hist_m - n_accum_hist_m.min()) / interval

    n_accum_hist = np.ma.filled(n_accum_hist_m, 0)
    outImage = n_accum_hist[(inImage * (nbins - 1)).astype(int)]

    return outImage

########################### Apartados 3.2 ###########################

def filterImage(inImage, kernel):
    np_kernel = np.matrix(kernel)
    kernel_size_x = np_kernel.shape[1]
    kernel_size_y = np_kernel.shape[0]
    rounded_kernel_size_x = kernel_size_x//2
    rounded_kernel_size_y = kernel_size_y//2

    expandedImage = expandImage(inImage, rounded_kernel_size_x, rounded_kernel_size_y)
    outImage = np.zeros(inImage.shape)

    for i1, row in enumerate(inImage):
        for i2 in range(len(row)):
            outImage[i1][i2] = np.multiply(expandedImage[i1:i1+kernel_size_y, i2:i2+kernel_size_x], np_kernel).sum()
    return outImage


def gaussKernel1D(sigma):
    kernel_limits = int(3*sigma)
    N = 2*(kernel_limits) + 1
    kernel = np.zeros(N)
    for x in range(-kernel_limits, kernel_limits + 1):
        kernel[x + kernel_limits] = (math.exp(-(x**2) / (2*sigma**2))) / (sigma * math.sqrt(2 * math.pi))
    return kernel


def gaussianFilter(inImage, sigma):
    kernel = gaussKernel1D(sigma)
    outImage = filterImage(inImage, kernel)
    outImage = filterImage(outImage.T, kernel)
    return outImage.T


def medianFilter(inImage, filterSize):
    outImage = np.zeros(inImage.shape)
    offset = filterSize // 2
    expandedImage = (expandImage(inImage, offset) * 255).astype(int)

    for i1, row in enumerate(inImage):
        for i2 in range(len(row)):
            outImage[i1][i2] = np.median(expandedImage[i1:i1+filterSize, i2:i2+filterSize])
    return np.divide(outImage, 255.0)

def highBoost(inImage, A, method, param):
    if (method == 'gaussian'):
        filtered_image = gaussianFilter(inImage, param)
    elif (method == 'median'):
        filtered_image = medianFilter(inImage, param)
    else:
        raise ValueError()
    image = inImage
    mask = image - filtered_image
    return A * image + (mask)


########################### Apartados 3.3 ###########################

def erode(inImage, SE, center=[]):
    x_size = len(SE[0])
    y_size = len(SE)
    expand_size = max(x_size, y_size) - 1
    
    if (not center):
        center = [ceil((y_size if (y_size != 1) else 0) / 2), ceil((x_size if (x_size != 1) else 0) / 2)]
    
    if (center[0] > y_size-1 or center[1] > x_size-1):
        print(center, x_size, y_size)
        raise ValueError()

    image = np.zeros(inImage.shape)
    expandedImage = expandImage((inImage), expand_size)
    comp_value = np.sum(SE)

    x_left = center[1]
    y_top = center[0]

    for i1, row in enumerate(inImage):
        ex_i1 = i1 + expand_size - y_top
        for i2, pixel in enumerate(row):
            ex_i2 = i2 + expand_size - x_left
            window = expandedImage[ex_i1:ex_i1 + y_size, ex_i2:ex_i2 + x_size]

            value = np.multiply(window, SE).sum()
            image[i1][i2] = pixel if (value == comp_value) else window.min()

    return image

def dilate(inImage, SE, center=[]):
    SE = np.matrix(SE)
    x_size = SE.shape[0]
    y_size = SE.shape[1]
    expand_size = max(x_size, y_size) + 1

    if (not center):
        center = [ceil((y_size if (y_size != 1) else 0) / 2), ceil((x_size if (x_size != 1) else 0) / 2)]
    
    if (center[0] > y_size-1 or center[1] > x_size-1):
        raise ValueError()

    image = np.zeros(inImage.shape)
    expandedImage = expandImage((inImage), expand_size)

    center = (center[0], center[1])
    x_left = center[1]
    y_top = center[0]

    for i1, row in enumerate(inImage):
        ex_i1 = i1 + expand_size - y_top
        for i2, pixel in enumerate(row):
            ex_i2 = i2 + expand_size - x_left
            window = expandedImage[ex_i1:ex_i1 + y_size, ex_i2:ex_i2 + x_size]

            value = window[center]
            image[i1][i2] = pixel if (value == window.max()) else window.max()
    return image

def opening(inImage, SE, center=[]):
    return dilate(erode(inImage, SE, center), SE, center)


def closing(inImage, SE, center=[]):
    return erode(dilate(inImage, SE, center), SE, center)

def fill(inImage, seeds, SE=[], center=[]):
    if not SE:
        SE = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    if not center:
        center = [1, 1]
    SE = np.matrix(SE)  # type: ignore
    
    try:
        SE[center]  # type: ignore
    except Exception as e:
        raise ValueError('Center out of SE bounds') from e

    # Invert seeds x and y coordinates
    seeds = [(y, x) for (x, y) in seeds]
    #center = np.array(center)  # type: ignore



    SE_pos = np.where(SE == 1)
    SE_pos = np.matrix(SE_pos)[:].T - center  # type: ignore
    image = np.zeros(inImage.shape)
    # inImage = binarize_image(inImage, 0.5)
    # Store initial seeds to keep track of their colors
    pending_seeds = []

    for seed in seeds:
        try:
            image[seed] = 1
            pending_seeds.append((seed, inImage[seed]))
        except:
            pass

    while (pending_seeds):
        seed, color = pending_seeds.pop(0)
        for pos in (SE_pos + seed):
            # Check if any element in the pos matrix is less than 0
            if (np.any(pos < 0)):
                continue
            n_pos = tuple(np.squeeze(np.asarray(pos)))
            try:
                if (image[n_pos] <= color and inImage[n_pos] <= color):
                    image[n_pos] = 1
                    pending_seeds.append((n_pos, color))
            except:
                pass

    return inImage + image


########################### Apartados 3.4 ###########################

def gradientImage(inImage, operator):
    operator = operator.lower()

    if (operator == 'roberts'):
        kernel_x = [[-1, 0], 
                    [0, 1]]
        kernel_y = [[0, -1], 
                    [1, 0]]

    elif (operator == 'prewitt'):
        kernel_x = [[-1, 0, 1], 
                    [-1, 0, 1], 
                    [-1, 0, 1]]
        kernel_y = [[-1, -1, -1], 
                    [0, 0, 0], 
                    [1, 1, 1]]

    elif (operator == 'sobel'):
        kernel_x = [[-1, 0, 1], 
                    [-2, 0, 2], 
                    [-1, 0, 1]]
        kernel_y = [[-1, -2, -1], 
                    [0, 0, 0], 
                    [1, 2, 1]]

    elif (operator == 'centraldiff'):
        kernel_x = [-1, 0, 1]
        kernel_y = [[-1], [0], [1]]

    else:
        raise ValueError('Invalid operator')

    x_component = filterImage(inImage, kernel_x)
    y_component = filterImage(inImage, kernel_y)


    return (x_component, y_component)

def edgeCanny(inImage, sigma, tlow, thigh):
    image = gaussianFilter(inImage, sigma)

    Gx, Gy = gradientImage(image, 'Sobel')
    edge_intensities = np.sqrt(Gx**2 + Gy**2)

    noMax = noMaxSuppression(Gx, Gy, edge_intensities, 4)
    show_image(noMax)
    # thresholding with hysteresis
    image = hysteresis(noMax, tlow, thigh)
    
    return image

#####################################################################
def hysteresis(inImage, tlow=0, thigh=1):
    image = inImage
    tmid = (tlow + thigh) / 2
    image[image < tlow] = 0
    image[image > thigh] = 1
    image[(image >= tlow) & (image <= thigh)] = tmid
    
    # get list of positions where value is 1
    border_seeds = np.where(image == 1)
    border_seeds = np.matrix(border_seeds)[:].T
    # Convert to list
    border_seeds = [tuple(np.squeeze(np.asarray(pos))) for pos in border_seeds]

    while(border_seeds):
        try:
            seed = border_seeds.pop(0)
            for i in range(-1, 2):
                for j in range(-1, 2):
                    pos = (seed[0] + i, seed[1] + j)
                    if (image[pos] == tmid):
                        image[pos] = 1
                        border_seeds.append(pos)
            pass
        except IndexError:
            pass
    image[image == tmid] = 0

    return image

def noMaxSuppression(Gx, Gy, intensities, vicinity):
    if vicinity not in [4, 8]:
        raise ValueError('Invalid number of directions')
    bin_range = 360 / vicinity
    
    angles = np.rad2deg(np.arctan2(Gy*100, Gx*100)) + 180
    angles = np.round((angles / bin_range) % vicinity)
    if (vicinity == 4):
        angles = angles * 2
    angles = angles % 4

    def expand(pixel_pos, orientation, y_increment, x_increment):
        try:
            pos_x = pixel_pos[1]
            pos_y = pixel_pos[0]
            border_pixels = []

            pos_x += x_increment
            pos_y += y_increment

            # Increase while the orientation is the same
            while (pos_x >= 0 and pos_y >= 0 and angles[pos_y, pos_x] == orientation):
                border_pixels.append((pos_y, pos_x))
                pos_x += x_increment
                pos_y += y_increment
            
            return border_pixels
        except IndexError:
            return border_pixels

    def segregate_max(pixel_list):
        # Get the max border pixel and return the list of the rest
        pixel_values = [intensities[pixel] for pixel in pixel_list]
        max_idx = np.argmax(pixel_values)
        image_max = pixel_list[max_idx]
        del pixel_list[max_idx]
        return (image_max, pixel_list)
    
    for i1, row in enumerate(intensities):
        for i2, pixel in enumerate(row):
            if (pixel == 0):
                continue
            if (angles[i1, i2] == 0):
                y_incr = 0
                x_incr = 1
                orientation = 0
            elif (angles[i1, i2] == 1):
                y_incr = 1
                x_incr = 1
                orientation = 1
            elif (angles[i1, i2] == 2):
                y_incr = 1
                x_incr = 0
                orientation = 2
            elif (angles[i1, i2] == 3):
                y_incr = 1
                x_incr = 1
                orientation = 3
            
            active_border = [(i1, i2)]
            active_border += expand((i1, i2), orientation, y_incr, x_incr)
            active_border += expand((i1, i2), orientation, -y_incr, -x_incr)
            max_idx, nonMax_values = segregate_max(active_border)
            nonMax_values = tuple(np.array(nonMax_values).T)
            if nonMax_values:
                intensities[nonMax_values] = 0

    return intensities


def binarize_image(image, threshold=0.7):
    return (image >= threshold).astype(int)


# Expands image by x pixels on each direction by cloning the border
def expandImage(inImage, pixels_x, pixels_y=None):
    if (pixels_y is None):
        pixels_y = pixels_x
    
    outImage = np.zeros((len(inImage) + pixels_y*2, len(inImage[0]) + pixels_x*2))
    pixels_x = pixels_x
    pixels_y = pixels_y
    
    for index_1, row in enumerate(inImage):
        for index_2, pixel in enumerate(row):
            outImage[index_1 + pixels_y][index_2 + pixels_x] = pixel
    copyRow_top = inImage[0]
    copyRow_bottom = inImage[-1]
    
    if (pixels_x > 0):
        # Copy top and bottom rows
        for index in range(pixels_y):
            outImage[index][pixels_x:-pixels_x] = copyRow_top
            outImage[-index - 1][pixels_x:-pixels_x] = copyRow_bottom
    else:
        for index in range(pixels_y):
            outImage[index] = copyRow_top
            outImage[-index - 1] = copyRow_bottom
    
    t_inImage = inImage.transpose()
    copyCol_top = t_inImage[0]
    copyCol_bottom = t_inImage[-1]
    outImage = outImage.transpose()
    
    if (pixels_y > 0):
        # Copy side columns
        for index in range(pixels_x):
            outImage[index][pixels_y:-pixels_y] = copyCol_top
            outImage[-index - 1][pixels_y:-pixels_y] = copyCol_bottom
    else:
        for index in range(pixels_x):
            outImage[index] = copyCol_top
            outImage[-index - 1] = copyCol_bottom
    
    if (pixels_x > 0 and pixels_y > 0):
        # Copy corners
        for index_1 in range(pixels_x+1):
            for index_2 in range(pixels_y+1):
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

def save_image(image):
    cv2.imwrite('out.png', image*255)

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

def compare_erosion(inImage, SE):
    return cv2.erode(inImage, np.array(SE), iterations=1)

def compare_dilation(inImage, SE):
    return cv2.dilate(inImage, np.array(SE), iterations=1)

##################################################################
############################## Main ##############################

def show_help():
    print('Usage: python3 main.py image {bins} [options]')
    print('Options:')
    print('  histogram: plot histogram')
    print('---- Apartados 3.1 ----')
    print('  adjust: adjust intensity range')
    print('  equalize: equalize intensity')
    print('-----------------------\n')
    print('---- Show and compare ----')
    print('  compare: compare original and processed images')
    print('  show_gradients: shows the Gx and Gy gradients of gradient_image')
    print('  show: show processed image')
    print('--------------------------\n')
    print('---- Apartados 3.2 ----')
    print('  filterimage: apply filter to image')
    print('  1d_gaussian [sigma]: apply 1D Gaussian filter to image')
    print('  print_gauss_kernel_1d [sigma]: print 1D Gaussian kernel generated')
    print('  gaussian_filter [sigma]: apply Gaussian filter')
    print('  median_filter [n]: apply median filter')
    print('  highboost [factor] [method] [param] : apply highboost filter to image')
    print('-----------------------\n')
    print('---- Apartados 3.3 ----')
    print('  erode: erode image')
    print('  dilate: dilate image')
    print('  opening: apply opening')
    print('  closing: apply closing')
    print('  fill: fill image')
    print('-----------------------\n')
    print('---- Apartados 3.4 ----')
    print('  gradient_image [operator]: returns the Gx and Gy components of the gradient')
    print('  edge_canny [sigma] [tlow] [thigh]: applies the Canny edge detection')
    print('-----------------------\n\n')
    print('---- Compare with cv2 functions ----')
    print('  check_eq: compare equalize_hist')
    print('  check_eq_histogram: compare equalize_hist histogram')
    print('  compare_gauss_1d [sigma]: compare 1D Gaussian filter applied to image')
    print('  compare_gaussian_filter [sigma]: compare Gaussian filter')
    print('  compare_median_filter [n]: compare median filter')
    print('  compare_erosion: compare erosion')
    print('  compare_dilation: compare dilation')
    print('  compare_opening: compare opening')
    print('  compare_closing: compare closing')
    print('------------------------------------')
    print('  show_expanded: show expanded image')
    print('  save: save output image')
    print('  help: show this help')
    exit(0)

if __name__ == '__main__':
    try:
        image = read_image_gray(sys.argv[1])
    except:
        show_help()

    try:
        bins = int(sys.argv[2])
        args_displc = 2
    except:
        bins = GRAYSCALE_RANGE
        args_displc = 1

    outImage = image
    gradientX, gradientY = image, image

    kernel2 = [ [1, 4],
                [1, 4] ]
    kernel3 = [ [2, 1, 2], 
                [1, 2, 1],
                [2, 1, 2] ]
    kernel5 = [ [1, 1, 2, 1, 2], 
                [1, 1, 3, 1, 1], 
                [2, 3, 9, 3, 1],
                [1, 1, 3, 1, 1],
                [1, 1, 2, 1, 1] ]
    kernelBase = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    kernel = kernel5

    SEcruz = [  [0, 1, 0],
                [1, 1, 1],
                [0, 1, 0]]
    SEarray = [[1, 0]]
    SEcuadrado = [  [1, 1],
                    [1, 1]]

    #### VARIABLES ####
    SE = SEcruz
    center = (1, 1)
    fill_seeds =  [ (10, 10) ]
    ###################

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

            # Apartados 3.2
            case '1d_gaussian':
                sigma = float(sys.argv[j + 1])
                outImage = filterImage(image, gaussKernel1D(sigma))
            case 'filterimage':
                outImage = filterImage(outImage, kernel)
            case 'gaussian_filter':
                sigma = float(sys.argv[j + 1])
                outImage = gaussianFilter(outImage, sigma)
            case 'median_filter':
                n = int(sys.argv[j + 1])
                outImage = medianFilter(outImage, n)
            case 'highboost':
                boost_factor = int(sys.argv[j + 1])
                method = sys.argv[j + 2]
                param = int(sys.argv[j + 3])
                outImage = highBoost(outImage, boost_factor, method, param)

            # Apartados 3.3
            case 'erode':
                outImage = erode(outImage, SE, center)
            case 'dilate':
                outImage = dilate(outImage, SE, center)
            case 'opening':
                outImage = opening(outImage, SE, center)
            case 'closing':
                outImage = closing(outImage, SE, center)
            case 'fill':
                seeds = fill_seeds
                outImage = fill(outImage, seeds, SE, center)

            # Apartados 3.4
            case 'gradient_image':
                operator = sys.argv[j + 1]
                gradientX, gradientY = gradientImage(outImage, operator)
            case 'edge_canny':
                sigma = float(sys.argv[j + 1])
                tlow = float(sys.argv[j + 2])
                thigh = float(sys.argv[j + 3])
                outImage = edgeCanny(outImage, sigma, tlow, thigh)

            # Print and debug
            case 'compare':
                compare_images(image, outImage)
            case 'show_gradients':
                compare_images(gradientX, gradientY)
            case 'show':
                show_image(outImage)
            case 'show_expanded':
                expand_x = int(sys.argv[j + 1])
                expand_y = int(sys.argv[j + 2])
                outImage = expandImage(outImage, expand_x, expand_y)
            case 'print_gauss_kernel_1d':
                sigma = float(sys.argv[j + 1])
                kernel = gaussKernel1D(sigma)
                print(kernel, kernel[kernel.size//2], kernel.size, kernel.sum())
                plt.plot(np.arange(-sigma*3, sigma*3+1), kernel)
                plt.show()
            case 'save':
                save_image(outImage)

            # Compare with library functions
            case 'check_eq':
                compare_images(outImage, compare_equalize_hist(sys.argv[1]))
            case 'check_eq_histogram':
                hist = build_histogram(compare_equalize_hist(sys.argv[1]), bins=bins)
                plot_histogram(hist, bins=bins)
            case 'compare_gauss_1d':
                sigma = int(sys.argv[j + 1])
                outImage = filterImage(image, gaussKernel1D(sigma))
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
                compare_images(outImage, refImage)
            case 'compare_erosion':
                outImage = erode(outImage, SE, center)
                refImage = compare_erosion(image, SE)
                compare_images(outImage, refImage)
            case 'compare_dilation':
                outImage = dilate(outImage, SE, center)
                refImage = compare_dilation(image, SE)
                compare_images(outImage, refImage)
            case 'compare_opening':
                outImage = opening(outImage, SE, center)
                refImage = compare_dilation(compare_erosion(image, SE), SE)
                compare_images(outImage, refImage)
            case 'compare_closing':
                outImage = closing(outImage, SE, center)
                refImage = compare_erosion(compare_dilation(image, SE), SE)
                compare_images(outImage, refImage)

            case 'help':
                show_help()

            case _:
                pass
