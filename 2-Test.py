import json
import argparse
import torch
import numpy as np

from model.fusion.earlyfusion import earlyfusion

from dataset.dataset_fusion import RADIal
from dataset.dataloader_fusion import CreateDataLoaders
import cv2
from utils.util import DisplayHMI
import time

gpu_id = 0

def main(config, checkpoint_filename):

    # set device
    device = torch.device('cuda:' + str(gpu_id) if torch.cuda.is_available() else 'cpu')
    print("Device used:", device)

    # load dataset and create model
    dataset = RADIal(config=config,
                     encoder=None,
                     difficult=True)
    train_loader, val_loader, test_loader = CreateDataLoaders(dataset, config, config['seed'])

    if config['architecture']['perspective']['early_fusion'] == 'True':
        net = earlyfusion(channels=config['model']['channels_ef'],
                          blocks=config['model']['backbone_block'],
                          detection_head=config['model']['DetectionHead'],
                          segmentation_head = config['model']['SegmentationHead'],
                          config=config)

    net.to(device)

    # Load the model
    dict = torch.load(checkpoint_filename, map_location=device)
    net.load_state_dict(dict['net_state_dict'])
    net.eval()

    save_video_here = "/media/kach271771/LocalDisk/PhD/VM_data/fourthpub/git_sips/images/"
    video = cv2.VideoWriter(f'{save_video_here}results.mp4',
                            cv2.VideoWriter_fourcc(*'DIVX'), 10, (1700, 540))

    for data in test_loader:
        inputs1 = data[0].to(device).float()
        seg_map_label = data[1].to(device).double()
        det_label = data[2].to(device).float()
        box_labels = data[3]
        with torch.set_grad_enabled(False):
            outputs = net(inputs1)

        # hmi = DisplayHMI(data[3], seg_map_label, det_label,outputs)
        hmi = DisplayHMI(data[4], box_labels, seg_map_label, det_label, outputs)
        # resized_hmi = cv2.resize(hmi, (1600, 450))

        cv2.imshow('Multi-Tasking',hmi)

        # if you want to save the images, uncomment the line below
        # cv2.imwrite('/media/kach271771/LocalDisk/PhD/VM_data/fourthpub/git_sips/images/' + data[4][0][-16:], hmi*255)
        # cv2.waitKey(0)

        # if you want to save the video, uncomment the line below
        # hmi_ = hmi.astype(np.float32) * 255.0
        # hmi_ = hmi_.astype(np.uint8)
        # video.write(hmi_)

        # Press Q on keyboard to  exit
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == '__main__':
    # PARSE THE ARGS
    parser = argparse.ArgumentParser(description='FFTRadNet Evaluation')
    parser.add_argument('-c', '--config',
                        default='/media/kach271771/LocalDisk/PhD/VM_data/fourthpub/git_sips/config/config_allmodality.json',
                        type=str,
                        help='Path to the config file (default: config_allmodality.json)')
    parser.add_argument('-r', '--checkpoint',
                        default="/media/kach271771/LocalDisk/PhD/VM_data/RADIal_experiments/05_MultiTask_Fusion/results_pth/perspective/cameraradarlidar/MultiTaskFusion_CameraRadarLidarER_epoch96_loss_2607277.1652_AP_0.9968_AR_0.9512_IOU_0.9636.pth",
                        type=str,
                        help='Path to the .pth model checkpoint to resume training')
    parser.add_argument('--difficult', action='store_true')
    args = parser.parse_args()

    config = json.load(open(args.config))

    main(config, args.checkpoint)