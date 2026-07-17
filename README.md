# DSTS: Deep Seeing Through Sensors

## Camera–Radar–LiDAR Fusion via Point-Cloud Projection for Multitask Learning

**[Kavin Chandrasekaran](https://scholar.google.com/citations?user=FMeH0ZkAAAAJ&hl=en)<sup>1</sup>, [Sorin Grigorescu](https://scholar.google.com/citations?user=3TsU0iMAAAAJ&hl=en)<sup>1,2</sup>**

¹ Elektrobit Automotive GmbH  
² Transilvania University of Brasov

## News
- **(2026/07/16)** Accepted to IEEE SiPS 2026!

## Overview
Camera-Radar-LiDAR early fusion by concatenation performing vehicle detection and free space segmentation simultaneously. The predicted free drivable space is in green and the detected vehicles in blue.

<p align="center">
  <img src="images/overview_arch.png" div align=center>
</p> 

## Abstract
Autonomous vehicles require robust perception systems to operate safely under diverse environmental conditions. While cameras provide high-resolution visual data, their performance significantly degrades in low-light and adverse weather. High Definition (HD) radar offers superior reliability and angular resolution under such conditions but lacks rich visual feature recognition. LiDAR, though expensive, delivers highly precise distance measurements and dense point clouds. Each sensor exhibits unique trade-offs, necessitating the development of advanced sensor fusion algorithms to harness complementary strengths while minimizing computational complexity and maintaining accuracy. In this study, the proposed fusion architecture performs early fusion by combining camera images with perspective-view point cloud data from HD radar and LiDAR sensors. The proposed model is trained to detect vehicles and segment free drivable space simultaneously. Experiments are performed on the RADIal dataset where we demonstrate that fusing point cloud data with camera images in front-view surpasses the performances of the most recent standalone and fusion models.

## Data Visualization
Denser LiDAR points (yellow) and sparser radar points (pink) are projected onto the corresponding camera frames as shown in the below video. The projection results reveal that, in certain frames, the radar point cloud exhibits a noticeable offset. This misalignment is likely attributable to the original sensor calibration.

<p align="left">
  <img src="images/crlprojection.gif">
</p> 

## Fusion Architecture
Deep Seeing through sensors: Early fusion is performed using inputs from (a) the camera, (b) a sparse radar point cloud, and (c) a dense LiDAR point cloud. The encoder comprises a pre-encoder followed by four ResNet-50-style blocks, whose output feature maps are denoted as x0, x1, x2, and x3. A thick purple arrow indicates the connection from the encoder to the decoder, through which the encoded features are upsampled to higher spatial resolutions. The dashed lines indicate skip connections that preserve spatial information.
<p align="center">
  <img src="images/detailed_arch_v2.png" div align=center>
</p>

The models are trained and tested on the [RADIal dataset](https://github.com/valeoai/RADIal/tree/main). The dataset can be downloaded
[here](https://github.com/valeoai/RADIal/tree/main?tab=readme-ov-file#download-instructions). We are primarily using camera images, radar and lidar point cloud data for our experiments. For object detection, we use the labels provided, but for free space segmentation the labels are converted to the perspective view as they provide labels in polar domain &rarr; See `utils/label_processing.py`.

## Setting up the virtual environment
0. Clone the repo and set up the conda environment:
```bash
$ git clone "this repo"
$ conda create --prefix "your_path" python=3.9 -y
$ conda update -n base -c defaults conda
$ source activate "your_path"
```

1. The following are the packages used:
```bash
$ conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch
$ pip install -U pip
$ pip3 install pkbar
$ pip3 install tensorboard
$ pip3 install pandas
$ pip3 install shapely
```
Please check `config/venv.txt`, if you want to install the environment without conda.

## Running the code

### Training
To train a model, a JSON configuration file should be set. 
The configuration file is provided here: `config/config_allmodality.json`

All pretrained models with config file for camera, camera-radar, camera-lidar and camera-radar-lidar are place here: [Download](https://drive.google.com/drive/folders/1LWGNDl83KXffw0y70bqBalbg2APYaLhC?usp=drive_link)

Please run the following to train the model. Camera-Radar-Lidar early fusion for object detection will be chosen by default. Make sure to prepare the data and set the `config/config_allmodality.json` file appropriately to train any multi-tasking fusion model in perspective view.
```bash
$ python 1-Train.py
```
### Evaluation
To evaluate the model performance, please load the trained model and run:
```bash
$ python 2-Evaluation.py
```
### Testing
To obtain qualitative results, please load the trained model and run:
```bash
$ python 3-Test.py
```
A video like this should pop up, where the ground truth (left) and predictions (right) are overlayed on to the camera frames. Free space segmentation in green, and object detection is shown in red:

<p align="left">
  <img src="images/results.gif">
</p>


### Computational complexity
To compute Frames Per Second (FPS), please load the trained model and run:
```bash
$ python 4-FPS.py
```

## Conclusion and Further research
- The current work focuses on binary classification. Future research is to extend these models to multi-class settings, which will require large-scale, high-quality, temporally synchronized multimodal datasets with precise annotations. 
- The development of a comprehensive, diverse multimodal benchmark dataset would therefore be a critical step toward accelerating progress and enabling more rigorous evaluation of advanced fusion and multi-task learning methods.

## Acknowledgments
- Thanks to Elektrobit Automotive GmbH for their continous support.
- Visit our previous works: [REFNet](https://github.com/tue-mps/refnet/) and [REFNet++](https://github.com/tue-mps/refnetplusplus/).

## License
This repo is released under the BSD 3-Clause License.
