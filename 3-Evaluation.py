import json
import argparse
import torch
import random
import numpy as np

from model.fusion.earlyfusion import earlyfusion
from dataset.dataset_fusion import RADIal
from dataset.dataloader_fusion import CreateDataLoaders
from utils.evaluation import run_FullEvaluation

def main(config, checkpoint):

    # Setup random seed
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    random.seed(config['seed'])
    torch.cuda.manual_seed(config['seed'])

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

    print('===========  Loading the model ==================:')
    dict = torch.load(checkpoint, map_location=device)
    net.load_state_dict(dict['net_state_dict'])
    
    print('===========  Running the evaluation ==================:')

    run_FullEvaluation(net=net, loader=val_loader,
                       device=device, config=config,
                       encoder=None)

if __name__=='__main__':
    # PARSE THE ARGS
    parser = argparse.ArgumentParser(description='Evaluation')
    parser.add_argument('-c', '--config', default='/media/kach271771/LocalDisk/PhD/VM_data/fourthpub/git_sips/config/config_allmodality.json',type=str,
                        help='Path to the config file (default: config_allmodality.json)')
    parser.add_argument('-r', '--checkpoint', default="/media/kach271771/LocalDisk/PhD/VM_data/fourthpub/git_sips/results_pth/MultiTaskFusion_CameraRadarLidarER_epoch96_loss_2607277.1652_AP_0.9968_AR_0.9512_IOU_0.9636.pth", type=str,
                        help='Path to the .pth model checkpoint to resume training')
    parser.add_argument('--difficult', action='store_true')
    args = parser.parse_args()

    config = json.load(open(args.config))
    
    main(config, args.checkpoint)

