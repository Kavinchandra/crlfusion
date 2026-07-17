import json
import argparse
import torch

from model.fusion.earlyfusion import earlyfusion
from dataset.dataset_fusion import RADIal
import time
from dataset.dataloader_fusion import CreateDataLoaders


def calculate_fps(model, inputs1):
    start_time = time.time()
    for i in range(100):
        model(inputs1)
    end_time = time.time()
    fps = 100 / (end_time - start_time)
    return fps


def main(config, checkpoint_filename):
    # set device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # load dataset and create model
    dataset = RADIal(config=config,
                     encoder=None,
                     difficult=True)
    train_loader, val_loader, test_loader = CreateDataLoaders(dataset, config, config['seed'])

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

    for idx, data in enumerate(test_loader):
        inputs1 = data[0].to(device).float()
        fps = calculate_fps(net, inputs1)
        print(f"FPS: {fps:.2f}")

        if idx == 5:  # 6 iterations (since Python is zero-indexed)
            break

if __name__ == '__main__':
    # PARSE THE ARGS
    parser = argparse.ArgumentParser(description='Evaluation')
    parser.add_argument('-c', '--config',
                        default="/media/kach271771/LocalDisk/PhD/VM_data/fourthpub/git_sips/config/config_allmodality.json",
                        help='Path to the config file (default: config_allmodality.json)')
    parser.add_argument('-r', '--checkpoint',
                        default="/media/kach271771/LocalDisk/PhD/VM_data/fourthpub/git_sips/results_pth/MultiTaskFusion_CameraRadarLidarER_epoch96_loss_2607277.1652_AP_0.9968_AR_0.9512_IOU_0.9636.pth",
                        type=str,
                        help='Path to the .pth model checkpoint to resume training')
    parser.add_argument('--difficult', action='store_true')
    args = parser.parse_args()

    config = json.load(open(args.config))

    main(config, args.checkpoint)
