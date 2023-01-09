import cv2
from skimage import io
from skimage.measure import regionprops, label
import numpy as np
import matplotlib.pyplot as plt

SET_PATH = './Set/'
E_PATH = SET_PATH + 'E/'
H_PATH = SET_PATH + 'H/'
GT_PATH = SET_PATH + 'Gt/'
ORIG_PATH = SET_PATH + 'Orig/'
NORM_PATH = SET_PATH + 'Norm/'
IMAGE_ID = 1

# ------------------------------ Display functions ------------------------------ #

def overlay_1channel(alpha, mask, image_gt):
    mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    control = True
    while control:
        # Overlay ground truth image with mask
        overlay = cv2.addWeighted(mask, alpha, image_gt, 1 - alpha, 0)
        cv2.imshow('Overlay', overlay)
        key = cv2.waitKeyEx()
        if key == 2490368:
            print('Up')
            alpha += 0.1
        elif key == 2621440:
            print('Down')
            alpha -= 0.1
        elif key == 27:
            control = False

def overlay_3channel(alpha, mask, image_gt):
    control = True
    while control:
        # Overlay ground truth image with mask
        overlay = cv2.addWeighted(mask, alpha, image_gt, 1 - alpha, 0)
        cv2.imshow('Overlay', overlay)
        key = cv2.waitKeyEx()
        if key == 2490368:
            print('Up')
            alpha += 0.1
        elif key == 2621440:
            print('Down')
            alpha -= 0.1
        elif key == 27:
            control = False

def test_threshold(threshold):
    # Utilizar umbral de Otsu para segmentar núcleos celulares en imagen H
    control = True
    while control:
        threshold_H, mask_H = cv2.threshold(gray_H, threshold, 255, cv2.THRESH_BINARY)
        cv2.imshow('Mask H', mask_H)
        cv2.waitKey(0)
        key = cv2.waitKeyEx()
        if key == 2490368:
            print(f'Threshold Up: {threshold}')
            threshold += 1
        elif key == 2621440:
            print(f'Threshold Down: {threshold}')
            threshold -= 1
        elif key == 27:
            control = False


# ------------------------------ Ground Truth validation functions ------------------------------ #
#TODO
def get_gt_metrics(image_gt):
    # Convert the image to grayscale
    gt_gray = cv2.cvtColor(image_gt, cv2.COLOR_BGR2GRAY)

    # Threshold the grayscale image to create a binary image
    ret, gt_threshold = cv2.threshold(gt_gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)

    contours, hierarchy = cv2.findContours(gt_gray, cv2.RETR_LIST, cv2.CHAIN_APPROX_TC89_KCOS)

    # Draw the contours on the original image
    cv2.drawContours(image_gt, contours, -1, (0, 0, 255), 1)

    # Display the resulting image
    cv2.imshow("Ground Truth", image_gt)
    cv2.waitKey(0)

    # Label the connected components in the binary image
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(gt_threshold)
    num_nuclei = np.max(labels)

    return num_nuclei


# ------------------------------ Image processing functions ------------------------------ #
def fine_tune_morph(image, opening_kernel = (14, 14), closing_kernel = (5, 5), debug = False):
    mask = image
    # Closing
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, opening_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, closing_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    # Opening

    if (debug):
        cv2.imshow('Mask', mask)
        cv2.waitKey(0)

    return mask


def extract_watershed_markers(mask, distanceThreshold = 0.2, debug = False):
    '''
    mask: Binary Image
    '''
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ret, dist2 = cv2.threshold(dist, distanceThreshold*dist.max(), 255, cv2.THRESH_BINARY)
    dist2 = np.uint8(dist2)
    mask = dist2
    # cv2.imshow('Color map', mask_H_retouched)
    # cv2.waitKey(0)

    # Countours aproximation
    markers = np.zeros(mask.shape, dtype=np.int32)
    cnts, hierarchy = cv2.findContours(mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # Create marker image
    for i in range(len(cnts)):
        cv2.drawContours(markers, cnts, i, i, -1)
    
    # Convert to u8 and show markers image
    
    if (debug):
        markers_view = np.uint8(markers)
        cv2.imshow('Markers', markers_view)
        cv2.waitKey(0)

    # # Add one to all labels so that sure background is not 0, but 1
    # markers = markers+1
    # # Now, mark the region of unknown with zero
    # markers[dist2 == 0] = 0
    return markers


def watershed_segmentation(source_image, markers, bg_threshold, debug = False):

    # Apply watershed algorithm
    labels = cv2.watershed(source_image, markers)
    markers[markers <= bg_threshold] = 0
    if (debug):
        markers_view = np.uint8(markers)
        cv2.imshow('Markers', markers_view)
        cv2.waitKey(0)
    # Create array of colors for nuclei
    colors = np.random.randint(0, 256, size=(np.max(labels) + 1, 3), dtype=np.uint8)
    # Create color map for nuclei
    color_map = np.zeros((labels.shape[0], labels.shape[1], 3), dtype=np.uint8)
    for i in range(1, np.max(labels) + 1):
        color_map[labels == i] = colors[i]

    return color_map


def process_color_regions(color_mask, source_image, distanceThreshold, debug = False):
    '''
    color_mask: Color map from watershed algorithm
    source_image: Original image
    '''
    results = []
    
    # Iterate over all the unique colors in the color map
    for color in np.unique(color_mask):
        # Skip the background color (color == 0)
        if color == 0:
            continue
        
        # Create a mask for the current color region
        mask = np.zeros(color_mask.shape[:2], dtype=np.uint8)
        # Set all pixels where are not (0, 0 ,0) in the color_mask to 255 in the mask
        idx = color_mask == color
        # Get indexes where it's True
        idx = np.where(idx.all(axis=2))
        mask[idx] = 255
        
        # Extract watershed markers for the current color region
        markers = extract_watershed_markers(mask, distanceThreshold, debug)
        
        # Apply watershed algorithm to the current color region
        labels = cv2.watershed(source_image, markers)
        
        # Append the result for the current color region to the results list
        results.append(labels)
    
    # Return the list of results for all color regions
    return results


# def segment_nuclei(image_H, image_E, )

# ------------------------------ Main ------------------------------ #

if __name__ == '__main__':
    # Cargar imágenes separadas para tintes H y E y el ground truth
    image_H = io.imread(f'{H_PATH}h_{IMAGE_ID}.png')
    image_E = io.imread(f'{E_PATH}e_{IMAGE_ID}.png')
    image_gt = io.imread(f'{GT_PATH}gt_{IMAGE_ID}.png')

    gray_H = cv2.cvtColor(image_H, cv2.COLOR_BGR2GRAY)
    gray_E = cv2.cvtColor(image_E, cv2.COLOR_BGR2GRAY)
    threshold_H, mask_H = cv2.threshold(gray_H, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    threshold_E, mask_E = cv2.threshold(gray_E, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)

    cells_threshold = 0.08
    bg_threshold = 0.15
    opening_k = (14, 14)
    closing_k = (5, 5)

    watershed_markers = extract_watershed_markers(fine_tune_morph(mask_H, opening_k, closing_k), cells_threshold, False)
    bg_watershed_markers = extract_watershed_markers(mask_E, bg_threshold, False)

    bg_max_marker = bg_watershed_markers.max()
    max_marker = watershed_markers.max()

    bg_watershed_markers_indexes = np.nonzero(bg_watershed_markers)
    watershed_markers_indexes = np.nonzero(watershed_markers)


    markers = np.zeros(watershed_markers.shape, dtype=np.int32)
    markers[bg_watershed_markers_indexes] = bg_watershed_markers[bg_watershed_markers_indexes]
    markers[watershed_markers_indexes] = watershed_markers[watershed_markers_indexes] + bg_max_marker

    # # Regions that intersect are set to 0
    # intersection = [i for i in watershed_markers_indexes if i in bg_watershed_markers_indexes]
    # markers[intersection] = 0
    # markers[markers <= bg_max_marker] = 0

    # markers = watershed_markers

    color_map = watershed_segmentation(image_H, markers, bg_max_marker, True)
    # color_map = process_color_regions(color_map, image_H, 0.1, True)
    overlay_3channel(0.7, color_map, image_H)
    cv2.destroyAllWindows()
