import torch
import numpy as np
from .metrics_perspective import *
import pkbar

def run_evaluation(net, loader, device,config,encoder, detection_loss=None, segmentation_loss=None, losses_params=None,mode_params=None):

    net.eval()
    classif_loss = torch.tensor(0, dtype=torch.float64)
    reg_loss = torch.tensor(0, dtype=torch.float64)
    loss_seg = torch.tensor(0, dtype=torch.float64)
    running_loss = 0.0

    kbar = pkbar.Kbar(target=len(loader), width=20, always_stateful=False)

    for i, data in enumerate(loader):
        inputs1 = data[0].to(device).float() # fusion is done on dataset.py
        seg_map_label = data[1].to(device).double()
        det_label = data[2].to(device).float()
        with torch.set_grad_enabled(False):
            outputs = net(inputs1)

        if config['model']['DetectionHead'] == 'True' and config['model']['SegmentationHead'] == 'True':
            classif_loss, reg_loss = detection_loss(outputs['Detection'], det_label, losses_params,mode_params)
            prediction = outputs['Segmentation'].contiguous().flatten()
            label = seg_map_label.contiguous().flatten()
            loss_seg = segmentation_loss(prediction, label)
            loss_seg *= inputs1.size(0)
            classif_loss *= losses_params['weight'][0]
            loss_seg *= losses_params['weight'][2]
            loss = classif_loss + reg_loss +loss_seg
            running_loss += loss.item() * inputs1.size(0)
        if config['model']['DetectionHead'] == 'False' and config['model']['SegmentationHead'] == 'True':
            prediction = outputs['Segmentation'].contiguous().flatten()
            label = seg_map_label.contiguous().flatten()
            loss_seg = segmentation_loss(prediction, label)
            loss_seg *= inputs1.size(0)
            loss_seg *= losses_params['weight'][2]
            loss = classif_loss + reg_loss + loss_seg
            running_loss += loss.item() * inputs1.size(0)
        if config['model']['DetectionHead'] == 'True' and config['model']['SegmentationHead'] == 'False':
            classif_loss, reg_loss = detection_loss(outputs['Detection'], det_label, losses_params, mode_params)
            classif_loss *= losses_params['weight'][0]
            loss = classif_loss + reg_loss + loss_seg
            running_loss += loss.item() * inputs1.size(0)
        kbar.update(i)

    if config['model']['DetectionHead'] == 'True' and config['model']['SegmentationHead'] == 'True':
        mAP, mAR = calculate_mAP_mAR(det_label, outputs['Detection'])
        mIoU = calculate_mean_iou(seg_map_label, outputs['Segmentation'])
        return {'loss': running_loss, 'mAP': mAP, 'mAR': mAR, 'mIoU': mIoU}
    if config['model']['DetectionHead'] == 'False' and config['model']['SegmentationHead'] == 'True':
        mIoU = calculate_mean_iou(seg_map_label, outputs['Segmentation'])
        return {'loss': running_loss, 'mIoU': mIoU}
    if config['model']['DetectionHead'] == 'True' and config['model']['SegmentationHead'] == 'False':
        mAP, mAR = calculate_mAP_mAR(det_label, outputs['Detection'])
        return {'loss': running_loss, 'mAP': mAP, 'mAR': mAR}


def run_FullEvaluation(net,loader,device,config,encoder):

    net.eval()
    kbar = pkbar.Kbar(target=len(loader), width=20, always_stateful=False)
    print('Generating Predictions...')

    total_mAP = 0.0
    total_mAR = 0.0
    total_F1_score = 0.0
    total_mIoU = 0.0
    predictions = {'prediction':{'objects':[],'freespace':[]},'label':{'objects':[],'freespace':[]}}

    for i, data in enumerate(loader):

        inputs1 = data[0].to(device).float()
        seg_map_label = data[1].to(device).double()
        det_label = data[2].to(device).float()
        with torch.set_grad_enabled(False):
            outputs = net(inputs1)

        if config['model']['DetectionHead'] == 'True' and config['model']['SegmentationHead'] == 'True':
            out_obj = outputs['Detection'].detach().cpu().numpy().copy()
            out_seg = torch.sigmoid(outputs['Segmentation']).detach().cpu().numpy().copy()
            det_label = det_label.detach().cpu().numpy().copy()
            label_freespace = seg_map_label.detach().cpu().numpy().copy()
            mAP, mAR, F1_score = calculate_mAP_mAR_eval(det_label, out_obj)
            mIoU = calculate_mean_iou_eval(label_freespace, out_seg)
            total_mAP += mAP
            total_mAR += mAR
            total_F1_score += F1_score
            total_mIoU += mIoU
            # batch_end_memory = torch.cuda.memory_allocated() / (1024 ** 2)
            # print(f"Batch {i + 1} - GPU Memory Usage: {batch_end_memory:.2f} MiB (Increase: {batch_end_memory - batch_start_memory:.2f} MiB)")
            kbar.update(i)
        if config['model']['DetectionHead'] == 'False' and config['model']['SegmentationHead'] == 'True':
            out_seg = torch.sigmoid(outputs['Segmentation']).detach().cpu().numpy().copy()
            label_freespace = seg_map_label.detach().cpu().numpy().copy()
            mIoU = calculate_mean_iou_eval(label_freespace, out_seg)
            total_mIoU += mIoU
            # batch_end_memory = torch.cuda.memory_allocated() / (1024 ** 2)
            # print(f"Batch {i + 1} - GPU Memory Usage: {batch_end_memory:.2f} MiB (Increase: {batch_end_memory - batch_start_memory:.2f} MiB)")
            kbar.update(i)
        if config['model']['DetectionHead'] == 'True' and config['model']['SegmentationHead'] == 'False':
            out_obj = outputs['Detection'].detach().cpu().numpy().copy()
            det_label = det_label.detach().cpu().numpy().copy()
            mAP, mAR, F1_score = calculate_mAP_mAR_eval(det_label, out_obj)
            total_mAP += mAP
            total_mAR += mAR
            total_F1_score += F1_score
            kbar.update(i)

    if config['model']['DetectionHead'] == 'True':
        average_mAP = total_mAP / len(loader)
        average_mAR = total_mAR / len(loader)
        average_f1 = total_F1_score / len(loader)
        print('------- Detection Scores ------------')
        print("Average mAP:", average_mAP)
        print("Average mAR:", average_mAR)
        print('  F1 score:', average_f1)
    if (config['model']['SegmentationHead'] == 'True'):
        average_miou = total_mIoU / len(loader)
        print('------- Freespace Scores ------------')
        print("Average mIoU:", average_miou)
