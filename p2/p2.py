import cv2
from skimage import io
from skimage.measure import regionprops, label
import numpy as np
import matplotlib.pyplot as plt

SET_PATH = './Set/'
E_PATH = SET_PATH + 'E/'
H_PATH = SET_PATH + 'H/'
ORIG_PATH = SET_PATH + 'Orig/'
NORM_PATH = SET_PATH + 'Norm/'
IMAGE_ID = 2

# Cargar imágenes separadas para tintes H y E
image_H = io.imread(f'{H_PATH}h_{IMAGE_ID}.png')
image_E = io.imread(f'{E_PATH}e_{IMAGE_ID}.png')

gray_H = cv2.cvtColor(image_H, cv2.COLOR_BGR2GRAY)

# cv2.imshow('Mask H', gray_H)
# cv2.waitKey(0)

threshold_level = 127

# Utilizar umbral de Otsu para segmentar núcleos celulares en imagen H
threshold_H, mask_H = cv2.threshold(gray_H, threshold_level, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)

# Define kernel for morphological closing
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6, 6))

mask_H_opened = cv2.morphologyEx(mask_H, cv2.MORPH_OPEN, kernel)
mask_H_closed = cv2.morphologyEx(mask_H_opened, cv2.MORPH_CLOSE, kernel)


# Perform morphological closing
mask_H_closed = cv2.morphologyEx(mask_H, cv2.MORPH_CLOSE, kernel)
mask_H_dilated = cv2.morphologyEx(mask_H, cv2.MORPH_DILATE, kernel)

# Show image where I can see pixel values 
# plt.imshow(mask_H_closed, cmap='gray')
# plt.show()

cv2.imshow('Mask H', mask_H)
cv2.waitKey(0)
cv2.imshow('Mask H', mask_H_dilated)
cv2.waitKey(0)

connectivity = 8

num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_H_closed, connectivity, cv2.CV_32S)

colors = np.random.randint(0, 256, size=(num_labels, 3), dtype=np.uint8)


# Color code
color_map = np.zeros((labels.shape[0], labels.shape[1], 3), dtype=np.uint8)
for i in range(num_labels):
    color_map[labels == i] = colors[i]

print(num_labels)

cv2.imshow('Color coded mask H', color_map)
cv2.waitKey(0)

# cv2.imshow('Imagen con segmentacion de nucleos', overlay)
# cv2.waitKey(0)

# Cerrar ventana de imagen
cv2.destroyAllWindows()
