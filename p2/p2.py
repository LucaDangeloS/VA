import cv2
from skimage import io
from skimage.measure import regionprops, label
import numpy as np
import matplotlib.pyplot as plt
import napari_segment_blobs_and_things_with_membranes as nsbatwm
import pyclesperanto_prototype as cle
from skimage.measure import regionprops
import xml.etree.ElementTree as ET
from scipy.spatial.distance import cdist
import pandas as pd

SET_PATH = './Set/'
E_PATH = SET_PATH + 'E/'
H_PATH = SET_PATH + 'H/'
GT_PATH = SET_PATH + 'Gt/'
ORIG_PATH = SET_PATH + 'Orig/'
NORM_PATH = SET_PATH + 'Norm/'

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
            # print('Up')
            alpha += 0.1
        elif key == 2621440:
            # print('Down')
            alpha -= 0.1
        elif key == ord('i'):
            alpha = 0 if alpha > 0 else 1
        else:
            control = False

def overlay_3channel(alpha, mask, image_gt):
    control = True
    while control:
        # Overlay ground truth image with mask
        overlay = cv2.addWeighted(mask, alpha, image_gt, 1 - alpha, 0)
        cv2.imshow('Overlay', overlay)
        key = cv2.waitKeyEx()
        if key == 2490368:
            alpha += 0.1
        elif key == 2621440:
            alpha -= 0.1
        elif key == ord('i'):
            alpha = 0 if alpha > 0 else 1
        else:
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
            # print(f'Threshold Up: {threshold}')
            threshold += 1
        elif key == 2621440:
            # print(f'Threshold Down: {threshold}')
            threshold -= 1
        else:
            control = False

# ------------------------------ Image processing functions ------------------------------ #
# --- Leftovers --- #

def morph_H_channel(img):
    H = img
    n = 4
    kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(n/2), int(n/2)))

    H = cv2.morphologyEx(H, cv2.MORPH_OPEN, kernel2, iterations=1)
    H = cv2.morphologyEx(H, cv2.MORPH_CLOSE, kernel2, iterations=1)
    H = cv2.erode(H, kernel2, iterations=3)
    
    return H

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

def extract_background_markers(mask, debug = False):
    '''
    mask: Binary Image
    '''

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

    return markers

def extract_cell_markers(mask_H, debug = False):
    '''
    mask: Grayscale Image
    '''

    # Otsu
    ret, mask_H = cv2.threshold(mask_H, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Countours aproximation
    markers = np.zeros(mask_H.shape, dtype=np.int32)
    cnts, hierarchy = cv2.findContours(mask_H.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    errors = 0
    not_round = []

    # Mean area
    mean_area = np.mean([cv2.contourArea(c) for c in cnts])
    median_area = np.median([cv2.contourArea(c) for c in cnts])

    # Create marker image
    for i in range(len(cnts)):
        try:
            # Filter out by solidity
            area = cv2.contourArea(cnts[i])
            hull = cv2.convexHull(cnts[i])
            hull_area = cv2.contourArea(hull)
            solidity = float(area)/hull_area

            # Get roundness
            perimeter = cv2.arcLength(cnts[i], True)
            roundness = 4 * np.pi * area / (perimeter * perimeter)
        
            # Filter out too large and too small by a deviation of 60-120% of the mean area
            if (area < mean_area * 0.6 or area > mean_area * 1.2):
                # if (solidity >= 0.4 and roundness >= 0.4):
                cv2.drawContours(markers, cnts, i, i, -1)
                # else:
                #     not_round.append(i)
            else:
                not_round.append(i)

        except:
            errors += 1


    print(f'Errors: {errors}')
    print(f'Not round: {len(not_round)}')
    
    # Convert to u8 and show markers image
    if (debug):
        markers_view = np.uint8(markers)
        cv2.imshow('Markers', markers_view)
        cv2.waitKey(0)

    return markers


# ------------------------------ Ground Truth validation functions ------------------------------ #

def load_gt_regions_from_xml(filename):
    try:
        tree = ET.parse(filename)
        root = tree.getroot()
        ret_regions = []
        # Access element Annotations.Annotation.Regions
        regions = root.find('Annotation').find('Regions')
        for region in regions.findall('.//Region'):
            vertices = region.findall('.//Vertex')
            points = [(int(float(vertex.attrib['X'])), int(float(vertex.attrib['Y']))) for vertex in vertices]
            ret_regions.append(points)

        return [np.array(region, dtype=np.int32) for region in ret_regions]
    except Exception as e: 
        print(e)
        return None

def get_analysis_data(segmented_image, gt_image, gt_region_info):
    ### Centroids distance ###
    gt_centroids = get_centroids_from_contours(gt_region_info)
    seg_contours, _ = cv2.findContours(segmented_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    seg_centroids = get_centroids_from_contours(seg_contours)

    distances = cdist(gt_centroids, seg_centroids)
    nearest_centroids_idx = np.argmin(distances, axis=1)
    avg_centroid_distance = np.mean(distances[np.arange(len(gt_centroids)), nearest_centroids_idx])
    
    ### Jaccard index ###
    # convert ground truth to binary and convert to 1 channel
    gt_bin = np.zeros((gt_image.shape[0], gt_image.shape[1], 3), dtype=np.uint8)
    gt_bin[gt_image > 0] = 255
    gt_bin = cv2.cvtColor(gt_bin, cv2.COLOR_BGR2GRAY)
    
    # true positives
    tp = np.sum((gt_bin > 0) & (segmented_image > 0))

    # false positives
    fp = np.sum((gt_bin == 0) & (segmented_image > 0))

    # false negatives
    fn = np.sum((gt_bin > 0) & (segmented_image == 0))

    jaccard_index = tp / (tp + fp + fn) # Union

    ### Dice coefficient ###
    dice_coefficient = 2 * tp / (2 * tp + fp + fn) # Area total

    return ((seg_centroids, gt_centroids, nearest_centroids_idx, avg_centroid_distance), \
        jaccard_index, dice_coefficient)

def show_centroids(image, image_gt, seg_centroids, gt_centroids, nearest_centroids, _):
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for i , nearest_centroid in enumerate(nearest_centroids):
        # Draw in segmented image
        cv2.line(image, gt_centroids[i], seg_centroids[nearest_centroid], (0, 255, 0), 2)
        cv2.circle(image, gt_centroids[i], 2, (0, 0, 255), -1)
        cv2.circle(image, seg_centroids[nearest_centroid], 2, (255, 0, 0), -1)
        # Draw in ground truth
        cv2.line(image_gt, gt_centroids[i], seg_centroids[nearest_centroid], (0, 255, 0), 2)
        cv2.circle(image_gt, gt_centroids[i], 2, (0, 0, 255), -1)
        cv2.circle(image_gt, seg_centroids[nearest_centroid], 2, (255, 0, 0), -1)
    overlay_3channel(0.7, image, image_gt)

def get_centroids_from_contours(contours):
    centroids = []
    for contour in contours:
        M = cv2.moments(contour)
        if M['m00'] != 0:
            cx = int(M['m10']/M['m00'])
            cy = int(M['m01']/M['m00'])
            centroids.append((cx, cy))
    return centroids

# ------------------------------ Main ------------------------------ #

def get_stats(segmented, gt_region_info):
    '''
    Get mean area and number of regions for segmented image and ground truth
    '''
    gt_num_regions = len(gt_region_info)
    gt_avg_area = np.sum([cv2.contourArea(region) for region in gt_region_info]) / gt_num_regions

    seg_contours, _ = cv2.findContours(segmented, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    seg_num_regions = len(seg_contours)
    seg_avg_area = np.sum([cv2.contourArea(region) for region in seg_contours]) / seg_num_regions

    return (seg_avg_area, gt_avg_area, seg_num_regions, gt_num_regions)


if __name__ == '__main__':
    IMAGE_ID = 1

    # Cargar imágenes separadas para tintes H y E y el ground truth
    normalized = io.imread(f'{NORM_PATH}norm_{IMAGE_ID}.png')
    image_H = io.imread(f'{H_PATH}h_{IMAGE_ID}.png')
    image_E = io.imread(f'{E_PATH}e_{IMAGE_ID}.png')
    image_gt = io.imread(f'{GT_PATH}gt_{IMAGE_ID}.png')

    gray_H = cv2.cvtColor(image_H, cv2.COLOR_BGR2GRAY)
    gray_E = cv2.cvtColor(image_E, cv2.COLOR_BGR2GRAY)

    # No tienes ni idea de lo que me costó hacer que esto funcionase
    xml_gt = load_gt_regions_from_xml(f'{GT_PATH}gt_{IMAGE_ID}.xml')
    

    # Leftover from trying to find relation between sigma values and cell size with dist_transform and contourArea
    # threshold_H, mask_H = cv2.threshold(gray_H, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    # mask_H = morph_H_channel(mask_H)
    # dist_transform = cv2.distanceTransform(mask_H, cv2.DIST_C, 5)
    # print(np.mean(dist_transform))

    ### Voronoi-Otsu segmentation ###
    # Apllies gaussian blur, spot detection (could be done with distance transform, frst), otsu thresholding and voronoi segmentation
    # frst : fast radial symmetry transform
    # voronoi segmentation : uses nuclei centroids to segment, then assigns each pixel to the closest centroid
    input = np.invert(gray_H)

    # 7 for larger cells
    # 3 for smaller cells
    # Adequate sigma could be infered by using centroids within ground truth region (feedback loop)
    sigma_spot_detection = 3

    sigma_outline = 3

    segmented = nsbatwm.voronoi_otsu_labeling(input, spot_sigma=sigma_spot_detection, outline_sigma=sigma_outline)
    # Erode to spread cells
    segmented = cle.erode_labels(segmented, radius=sigma_spot_detection//2, relabel_islands=True)

    # Leftover from trying to combine the segmentations from each H and E channel
    # segmented2 = nsbatwm.voronoi_otsu_labeling(gray_E, spot_sigma=sigma_spot_detection, outline_sigma=sigma_outline)
    # segmented2 = cle.erode_labels(segmented2, radius=3, relabel_islands=True)
    # make AND operation in segmentations
    # segmented = cle.binary_and(segmented, segmented2)

    segmented = np.array(segmented, dtype=np.uint32)
    segmented_8bit = np.zeros(segmented.shape, dtype=np.uint8)

    # Compress labels to 8 bit looping through the 8-bit limit (original image surpasses 255 labels)
    for i in range(np.max(segmented)):
        if (i == 0):
            continue
        new_i = (i % 254) + 1 # If a simple modulo is used, a 0 will eventually be assigned to a label
        segmented_8bit[segmented == i] = new_i

    ### Get stats ###
    (centroids_stats, j_index, d_coeff) = get_analysis_data(segmented_8bit, image_gt, xml_gt)
    print(f'Average centroid distance from ground truth: {"{:.2f}".format(centroids_stats[3])} pixels')
    print(f'Jaccard index: {"{:.2f}".format(j_index)}') # size
    print(f'Dice coefficient: {"{:.2f}".format(d_coeff)}') # shape

    avg_area, avg_gt_area, n_cells, gt_n_cells = get_stats(segmented_8bit, xml_gt)
    area_deviation = ((max(avg_area, avg_gt_area) / min(avg_area, avg_gt_area)) - 1)*100
    n_cells_deviation = ((max(n_cells, gt_n_cells) / min(n_cells, gt_n_cells)) - 1)*100
    print(f'Average cell area: {"{:.2f}".format(avg_area)} pixels')

    print(f'Average cell area ground truth: {"{:.2f}".format(avg_gt_area)} pixels -\
 deviated by {"+" if avg_area > avg_gt_area else "-"}{"{:.2f}".format(area_deviation)}%')

    print(f'Number of cells: {"{:.2f}".format(n_cells)}')

    print(f'Number of cells ground truth: {"{:.2f}".format(gt_n_cells)} -\
 deviated by {"+" if n_cells > gt_n_cells else "-"}{"{:.2f}".format(n_cells_deviation)}%')


    # Show results
    segmented_bin = np.zeros(segmented_8bit.shape, dtype=np.uint8)
    segmented_bin[segmented_8bit > 0] = 255

    show_centroids(segmented_bin, image_gt, *centroids_stats)

    # color code segmented image
    color_segmented = segmented_8bit
    bg_idx = np.where(color_segmented == 0)
    color_segmented = cv2.cvtColor(color_segmented, cv2.COLOR_GRAY2BGR)
    color_segmented = cv2.applyColorMap(color_segmented, cv2.COLORMAP_JET)
    color_segmented[bg_idx] = 0
    overlay_3channel(0.7, normalized, color_segmented)
    # plt.show()
