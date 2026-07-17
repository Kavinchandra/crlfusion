import numpy as np
import math
import cv2
from shapely.geometry import Polygon
import geopandas as gpd
from rasterio.features import rasterize
import os
from PIL import Image
import camera_functions as cam
from collections import defaultdict
from operator import itemgetter

camera_matrix = np.array([[1.84541929e+03, 0.00000000e+00, 8.55802458e+02],
                          [0.00000000e+00, 1.78869210e+03, 6.07342667e+02],
                          [0., 0., 1]])
dist_coeffs = np.array([2.51771602e-01, -1.32561698e+01, 4.33607564e-03, -6.94637533e-03, 5.95513933e+01])
rvecs = np.array([1.61803058, 0.03365624, -0.04003127])
tvecs = np.array([0.09138029, 1.38369885, 1.43674736])
CAM = cam.Camera(intrinsics=camera_matrix, dist_coeffs=dist_coeffs, tVec=tvecs, rVec=rvecs, ImageWidth=1920,
                 ImageHeight=1080)

def main():
    freespacelabel_path = "/media/kach271771/LocalDisk/PhD/dataset/Valeo/sample_RADIal/radar_Freespace/"
    out_Path = "/media/kach271771/LocalDisk/PhD/dataset/Valeo/sample_RADIal/camfree/"
    # freespacelabel_path = "/media/kach271771/LocalDisk/PhD/dataset/Valeo/sample_argument/prediction_results/x1/"
    # out_Path = "/media/kach271771/LocalDisk/PhD/dataset/Valeo/sample_argument/prediction_results/x1_transformed_v2/"
    # imSize = (540, 850)
    imSize = (540, 960)
    cityscapes_id_road = 255
    num = 0
    # iterate through the names of contents of the folder
    for filename in sorted(os.listdir(freespacelabel_path)):

        input_path = os.path.join(freespacelabel_path, filename)
        freespace_label = Image.open(input_path)
        freespace_label = freespace_label.resize((448, 512))
        freespace_label_matrix_ = np.array(freespace_label)
        desired_width = 900
        # Calculate the number of zeros to add on both sides
        zeros_to_add = desired_width - freespace_label_matrix_.shape[1]
        # Calculate the padding on each side
        padding_left = zeros_to_add // 2
        padding_right = zeros_to_add - padding_left
        # Create a new array of the desired size filled with zeros
        freespace_label_matrix = np.zeros((freespace_label_matrix_.shape[0], desired_width))
        # Place the original image at the center of the new array
        freespace_label_matrix[:,padding_left:padding_left + freespace_label_matrix_.shape[1]] = freespace_label_matrix_

        # cartesian coordinates from polar coordinates
        one_pixel_theta = 180 / 900
        half_pixel_theta = one_pixel_theta / 2
        one_pixel_range = 103 / 512
        half_pixel_range = one_pixel_range / 2
        x_cor = []
        y_cor = []

        i = 0
        for range in np.arange(half_pixel_range, 103, one_pixel_range):
            j = 0
            for theta in np.arange(half_pixel_theta, 180, one_pixel_theta):
                theta = theta * np.pi / 180
                r = range / math.sin(theta)
                x = r * math.cos(theta)  # azimuth
                x = round(x, 2)
                y = r * math.sin(theta)
                y = round(y, 2)
                if (freespace_label_matrix[i][j] > 190):
                    x_cor.append(-x)
                    y_cor.append(y)
                j = j + 1
            i = i + 1

        # Extracting pixels values from cartesian coordinates
        u_px = []
        v_px = []

        for q in np.arange(len(x_cor)):
            u, v = CAM.worldToImage_opcv(x_cor[q], y_cor[q], 0)
            u_px.append(u)
            v_px.append(v)
        u_px = [int(u / 2) for u in u_px]
        v_px = [int(v / 2) for v in v_px]

        points = np.column_stack((v_px, u_px))
        mask = 1 * np.ones((540, 960), np.uint8)
        mask_array = np.array(mask)
        for i in np.arange(0, len(points)):
            mask_array[points[i][0], points[i][1]] *= 0

        # Extracting only the contour pixels values including the predefined starting and final point
        starting_pt = np.array([[0, 540]])
        final_pt = np.array([[900, 540]])
        d = defaultdict(list)
        for point in points:
            d[point[1]].append(point[0])
        result_min = list(zip(d, map(min, d.values())))
        result_min = np.array(result_min)
        result_min_sorted = sorted(result_min, key=itemgetter(0))
        result_min_firstvalue = np.array([result_min_sorted[0]])
        result_min_lastvalue = np.array([result_min_sorted[len(result_min_sorted) - 1]])
        minfor10 = []
        m = 0
        for qi in np.arange(10, len(result_min_sorted), 10):
            minfor10.append((min(result_min_sorted[0 + m:qi], key=itemgetter(1))))
            m += 10
        result_min_sorted = np.array(minfor10)
        result = np.concatenate(
            [starting_pt, result_min_firstvalue, result_min_sorted, result_min_lastvalue, final_pt])

        # Creating polygons from the extracted contour pixels values and saving it to a folder
        poly = Polygon(result)
        generated_mask = rasterize(shapes=gpd.GeoSeries(poly), out_shape=imSize)
        generated_mask *= cityscapes_id_road
        # cv2.imwrite(f"/content/drive/MyDrive/Kavin_PhD/SemanticSeg/02_code_extractlabels/samples/results/{filename}",
        #             generated_mask)
        cv2.imwrite(out_Path + filename, generated_mask)
        print(f"{num}: {filename} done")
        num += 1

if __name__ == '__main__':
    main()