import numpy as np
import cv2
import os
import pandas as pd
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

def rotation2d(xyz,roll,yaw,pitch):

    pitch = np.radians(pitch)
    yaw = np.radians(yaw)
    roll = np.radians(roll)

    rotation_vector = np.array([roll,pitch,yaw])
    rotation = R.from_rotvec(rotation_vector)
    rotated_vec = rotation.apply(xyz)

    return rotated_vec[:,:3]

def read_im_radarpcl(image, pts, calib):
    Range = pts[:,0]
    Azimuth = pts[:, 1]
    Elevation = pts[:, 2]
    pts = np.stack([Range, Azimuth, Elevation], axis=1)
    pts = rotation2d(pts, 0, 0, -2)
    x = -pts[:, 1]  # lateral
    y = pts[:, 0]  # longi
    z = pts[:, 2]  # longi
    objectPoints = np.stack([x, y, z], axis=1)

    imgpts, _ = cv2.projectPoints(objectPoints,
                                  calib['extrinsic']['rotation_vector'],
                                  calib['extrinsic']['translation_vector'],
                                  calib['intrinsic']['camera_matrix'],
                                calib['intrinsic']['distortion_coefficients'])

    imgpts=imgpts.squeeze(1).astype('int')

    # Keep only points inside the image size
    idx = np.where((imgpts[:, 0] >= 0) & (imgpts[:, 0] < image.shape[1]) &
                   (imgpts[:, 1] >= 0) & (imgpts[:, 1] < image.shape[0]))[0]
    return idx, imgpts

def ConpensateLayerAngle(pcl, index, sensor_height):
    offset = 0
    if (index % 2 == 0):
        offset = np.deg2rad(.6)

    x = pcl[:, 4] * np.cos(pcl[:, 5] + offset) * np.cos(pcl[:, 6])
    y = pcl[:, 4] * np.cos(pcl[:, 5] + offset) * np.sin(pcl[:, 6])
    z = pcl[:, 4] * np.sin(pcl[:, 5] + offset) + sensor_height

    pcl[:, 0] = x
    pcl[:, 1] = y
    pcl[:, 2] = z

    return pcl

def read_im_laserpcl(image, pts, calib,index):
    #[X, Y, Z, intensity, radialDistance, elevation_Angle, azimuth_angle, layer_index]
    pts = ConpensateLayerAngle(pts,index,0.42)[:,:3]
    pts[:,[0, 1, 2]] = pts[:,[1, 0,2]] # Swap the order
    pts[:,0]*=-1 # Left is positive

    imgpts, _ = cv2.projectPoints(np.array(pts),
                                  calib['extrinsic']['rotation_vector'],
                                  calib['extrinsic']['translation_vector'],
                                  calib['intrinsic']['camera_matrix'],
                                calib['intrinsic']['distortion_coefficients'])

    imgpts=imgpts.squeeze(1).astype('int')

    # Keep only points inside the image size
    idx = np.where((imgpts[:, 0] >= 0) & (imgpts[:, 0] < image.shape[1]) & (imgpts[:, 1] >= 0) & (imgpts[:, 1] < image.shape[0]))[0]
    return idx, imgpts

def video_maker(self, max_frame):
    video = cv2.VideoWriter(f'{self.path_save_track}/video.mp4', cv2.VideoWriter_fourcc(*'DIVX'), 10, (1280, 800))
    for idx in tqdm(range(max_frame)):
        vis_bev = cv2.imread(f'{self.path_save_track}/img_bev_{idx}.png')
        vis_cam = cv2.imread(f'{self.path_save_track}/img_cam_{idx}.png')
        vis_cam = cv2.resize(vis_cam, (480, 270), interpolation=cv2.INTER_LINEAR)
        vis_bev[:270,800:,:] = vis_cam
        video.write(vis_bev)
    video.release()

if __name__ == '__main__':
    root_dir = "/media/kach271771/LocalDisk/PhD/dataset/Valeo/RADIal/"
    video = cv2.VideoWriter(f'/media/kach271771/LocalDisk/PhD/VM_data/fourthpub/git_sips/images/crl_projection.mp4',
                            cv2.VideoWriter_fourcc(*'DIVX'), 10, (960, 540))

    labels = pd.read_csv(os.path.join(root_dir, 'labels.csv')).to_numpy()
    unique_ids = np.unique(labels[:, 0])
    label_dict = {}
    second_to_last_column_values = []
    for ids in unique_ids:
        mask = labels[:, 0] == ids
        # Extract the second-to-last column values for the selected rows
        index = labels[mask, -2]  # -2 corresponds to the second-to-last column
        # Append the values to the result list
        second_to_last_column_values.append(index[0])

    calib = np.load('/media/kach271771/LocalDisk/PhD/VM_data/RADIal_experiments/03_usingLidar/camera_calib.npy',allow_pickle=True).item()
    cam_folder_path = '/media/kach271771/LocalDisk/PhD/dataset/Valeo/RADIal/camera'
    radar_folder_path = '/media/kach271771/LocalDisk/PhD/dataset/Valeo/RADIal/radar_PCL'
    laser_folder_path = '/media/kach271771/LocalDisk/PhD/dataset/Valeo/RADIal/laser_PCL'
    jpeg_files = [f for f in os.listdir(cam_folder_path) if f.endswith('.jpg')]
    jpeg_files.sort()

    # Loop through the JPEG files and create a video
    for i, jpeg_file in enumerate(jpeg_files):
        image = cv2.imread(os.path.join(cam_folder_path, jpeg_file))
        new_size = (1920, 1080)
        resized_image = cv2.resize(image, new_size)
        resized_image_overlay = resized_image.copy()

        # Extract the frame number from the filename and zero-pad it (e.g., "image_000018.jpg")
        frame_number = jpeg_file.split('_')[-1].split('.')[0].zfill(6)
        # Load the corresponding .npy file
        npy_file_lidar = f'pcl_{frame_number}.npy'
        npy_path_lidar = os.path.join(laser_folder_path, npy_file_lidar)

        npy_file_radar = f'pcl_{frame_number}.npy'
        npy_path_radar = os.path.join(radar_folder_path, npy_file_radar)

        radar_point_cloud = np.ones((1080, 1920), dtype=np.float32)*255
        lidar_point_cloud = np.ones((1080, 1920), dtype=np.float32)*255

        if os.path.exists(npy_path_lidar):
            lidar_point_cloud_data = np.load(npy_path_lidar)
            idx_li, imgpts_li = read_im_laserpcl(image=resized_image, pts=lidar_point_cloud_data, calib=calib, index=second_to_last_column_values[i])
            # for idx in range(len(imgpts_li)):
            #     center_li = (int(imgpts_li[idx, 0]), int(imgpts_li[idx, 1]))
            #     lidar_point_cloud[center_li[1], center_li[0]] = 255
            #     cv2.circle(resized_image_overlay, center_li, 3, (0, 0, 255), -1)

            for pt in imgpts_li:
                if (pt[0] > 0 and pt[0] < 1920 and pt[1] > 0 and pt[1] < 1080):
                    center_li = (int(pt[0]), int(pt[1]))
                    # lidar_point_cloud[center_li[1], center_li[0]] = 0
                    cv2.circle(resized_image_overlay, center_li, 3, (51, 255, 255), -1)

            radar_point_cloud_data = np.load(npy_path_radar)
            radar_point_cloud_data = np.transpose(radar_point_cloud_data)
            idx_rad, imgpts_rad = read_im_radarpcl(image=resized_image, pts=radar_point_cloud_data, calib=calib)
            for pt in imgpts_rad:
                if (pt[0] > 0 and pt[0] < 1920 and pt[1] > 0 and pt[1] < 1080):
                    center_rad = (int(pt[0]), int(pt[1]))
                    # radar_point_cloud[center_rad[1], center_rad[0]] = 0
                    cv2.circle(resized_image_overlay, center_rad, 3, (255, 0, 255), -1)

            new_size = (960, 540)
            original_im_result = cv2.resize(resized_image_overlay, new_size)

            resized_image_overlay_ = np.moveaxis(resized_image_overlay,2,0)
            resized_image_swap = np.moveaxis(resized_image, 2, 0)
            result_variable = (resized_image_overlay_ == resized_image_swap).all()
            # cv2.imwrite('/home/kach271771/Music/projections_mine/' + frame_number + "_.jpg",original_im_result)
            # cv2.imwrite('/media/kach271771/LocalDisk/PhD/VM_data/RADIal_experiments/10_presentations/images_for_slides/lidar_pc/' + frame_number + "_.jpg",lidar_point_cloud)
            cv2.imshow('Camera-Radar-Lidar Projection', original_im_result)
            # if you wanna save the video, uncomment the line below
            video.write(original_im_result)

            if cv2.waitKey(25) & 0xFF == ord('q'):
                break

    # video.release()
    cv2.destroyAllWindows()
