import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia.geometry.transform as KT
import kornia.geometry.calibration as KC
import skimage
import sys
from utils import *
import numpy as np 
import scipy.io as sio
from einops import rearrange, reduce, repeat
# from self_attention_cv import TransformerEncoder
# from self_attention_cv.common import expand_to_batch
import torchvision.models as models
from torchvision import transforms
import math

from models.recon_models import TrainableInversion, FlatNet, FlatNetColorCalib, FlatResUNet
import utils as ut

import cv2
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


########################
###### FlatRCNN ########
########################
class FlatRCNN(nn.Module):
    def __init__(self, opt, height, width, n_channels=3):
        super(FlatRCNN, self).__init__()
        self.height = height
        self.width = width
        if not hasattr(opt, "tm_gamma_op"):
            opt.tm_gamma_op = 1.8

        self.opt = opt
        self.estimateH = opt.estimateH 
        self.estimateW = opt.estimateW 
        self.raw_proc = opt.raw_proc 

        if self.opt.recon_arch == 'TrainableInversion':
            psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0
            psf_rgb = debayer(psf, opt.bayer_pattern)
            psf_rgb = psf_rgb / np.max(psf_rgb, axis=(0, 1), keepdims=True)
            psf_tensor = torch.from_numpy(psf_rgb).permute(2, 0, 1)[None, ::].float()
            _, _, self.sensorH, self.sensorW = psf_tensor.shape 
            self.psf = psf_tensor
            self.rec_model = TrainableInversion(self.opt, psf_tensor)
            
        elif self.opt.recon_arch == 'FlatNet': # true
            self.rec_model = FlatNet(opt, height, width, 3)
            
        elif self.opt.recon_arch == 'FlatResUNet':
            self.rec_model = FlatResUNet(opt, height, width, 3)
            
        elif self.opt.recon_arch == 'Identity': # use identity model (no reconstruction)
            self.rec_model = nn.Identity()

        # Faster R-CNN Network
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.detector = fasterrcnn_resnet50_fpn_v2(weights=weights) # initialize w/ default weights
        self.num_classes = 2  # person (1) + background (1)
        in_features = self.detector.roi_heads.box_predictor.cls_score.in_features # input features for the classifier
        self.detector.roi_heads.box_predictor = FastRCNNPredictor(
                                                in_features, 
                                                self.num_classes)

        self.freeze_recon = opt.freeze_recon # freeze recon model
        if self.freeze_recon: # Defaults to True
            for param in self.rec_model.parameters():
                param.requires_grad = False

    def forward(self, x, center=None, target=None, gc=None):
        if gc == None:
            gc = self.opt.tm_gamma_op

        # FlatNet (Reconstruction Model Training)
        is_training = self.training
        with torch.set_grad_enabled(not self.freeze_recon):
            if self.opt.recon_arch == 'TrainableInversion':
                _, _, xh, xw = x.shape
                padsH = self.sensorH - xh
                padsW = self.sensorW - xw
                if (padsH > 0) or (padsW > 0):
                    x = F.pad(x, 
                              (padsW//2, padsW//2, padsH//2, padsH//2), 
                              mode='replicate') 
                    
                xrec = self.rec_model(x)
                max_value = xrec.reshape(xrec.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)
                xrec = xrec / (max_value + 1e-7)
                
                if center is None:
                    dec_x = torchvision.transforms.functional.center_crop(xrec, output_size=(self.estimateH, self.estimateW))
                else:
                    ch, cw = center[0], center[1]
                    dec_x = xrec[:, :, 
                                 ch - self.estimateH//2:ch + self.estimateH//2, 
                                 cw - self.estimateW//2:cw + self.estimateW//2]
                if self.raw_proc:
                    y = ut.fwd_tone(ut.fwd_gamma(dec_x, gc))
                    
            elif self.opt.recon_arch == 'FlatNet':
                y = self.rec_model(x, center, gc)
                
            elif self.opt.recon_arch == 'FlatResUNet':
                y = self.rec_model(x, center, gc)
                
            elif self.opt.recon_arch == 'Identity':
                y = self.rec_model(x)
                y = torchvision.transforms.functional.center_crop(
                            y,
                            output_size=(self.estimateH, # 512
                                        self.estimateW)) # 512
                y = ut.fwd_gamma(y, gc)
                # y = ut.fwd_tone(ut.fwd_gamma(y, gc))

        self.interm = y # FlatNet output (reconstructions)
        images = list(image for image in y)

        # Debugging
        # print(type(target))
        # print(len(target))
        # print(len(target[0]))
        # if self.training and target is None:
        #     raise ValueError("Targets should not be None when in training mode")
        
        # if self.training:
        #     for t in target:
        #         if t is None:
        #             raise ValueError("Target is None Error")

        if is_training: # for training
            preds = self.detector(images, target)
        else:
            preds = self.detector(images)
        return y, preds

########################
###### FlatRetina ######
########################

from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from functools import partial

class FlatRetina(nn.Module):
    def __init__(self, opt, height, width, n_channels=3):
        super(FlatRetina, self).__init__()
        self.height = height
        self.width = width

        if not hasattr(opt, "tm_gamma_op"):
            opt.tm_gamma_op = 2.2

        self.opt = opt
        self.estimateH = opt.estimateH
        self.estimateW = opt.estimateW
        self.raw_proc = opt.raw_proc

        if self.opt.recon_arch == 'TrainableInversion':
            psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0
            psf_rgb = self.debayer(psf, opt.bayer_pattern)
            psf_rgb = psf_rgb / np.max(psf_rgb, axis=(0, 1), keepdims=True)
            psf_tensor = torch.from_numpy(psf_rgb).permute(2, 0, 1)[None, ::].float()
            _, _, self.sensorH, self.sensorW = psf_tensor.shape
            self.psf = psf_tensor
            self.rec_model = TrainableInversion(self.opt, psf_tensor)
        elif self.opt.recon_arch == 'FlatNet':
            self.rec_model = FlatNet(opt, height, width, 3)
        elif self.opt.recon_arch == 'FlatResUNet':
            self.rec_model = FlatResUNet(opt, height, width, 3)
        elif self.opt.recon_arch == 'Identity':
            self.rec_model = nn.Identity()

        # Initialize RetinaNet detector with default weights
        weights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
        self.detector = retinanet_resnet50_fpn_v2(weights=weights)
        self.num_classes = 2

        # print("Original number of classes:", self.detector.head.classification_head.num_classes)

        # Get the number of anchors
        anchor_generator = self.detector.anchor_generator
        num_anchors = anchor_generator.num_anchors_per_location()[0]
        
        # print("Original number of anchors:", num_anchors)

        # Modify the classification head to have 2 classes
        in_channels = self.detector.head.classification_head.conv[0][0].in_channels
        new_classification_head = RetinaNetClassificationHead(
            in_channels, 
            num_anchors, 
            num_classes=2, 
            norm_layer=partial(nn.GroupNorm, 32))

        # Replace the classification head in the model
        self.detector.head.classification_head = new_classification_head

        # print("New number of classes:", self.detector.head.classification_head.num_classes)
        
        # Freeze the reconstruction model during training
        self.freeze_recon = opt.freeze_recon
        if self.freeze_recon:
            for param in self.rec_model.parameters():
                param.requires_grad = False

    def forward(self, x, center=None, target=None, gc=None):
        if gc is None:
            gc = self.opt.tm_gamma_op

        is_training = self.training
        with torch.set_grad_enabled(not self.freeze_recon):
            if self.opt.recon_arch == 'TrainableInversion':
                _, _, xh, xw = x.shape
                padsH = self.sensorH - xh
                padsW = self.sensorW - xw
                if (padsH > 0) or (padsW > 0):
                    x = F.pad(x, 
                              (padsW//2, padsW//2, padsH//2, padsH//2), 
                              mode='replicate') 
                xrec = self.rec_model(x)
                max_value = xrec.reshape(xrec.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)
                xrec = xrec / (max_value + 1e-7)
                if center is None:
                    dec_x = torchvision.transforms.functional.center_crop(xrec, output_size=(self.estimateH, self.estimateW))
                else:
                    ch, cw = center[0], center[1]
                    dec_x = xrec[:, :, 
                                 ch - self.estimateH//2:ch + self.estimateH//2, 
                                 cw - self.estimateW//2:cw + self.estimateW//2]
                if self.raw_proc:
                    y = ut.fwd_tone(ut.fwd_gamma(dec_x, gc))

            elif self.opt.recon_arch == 'FlatNet':
                y = self.rec_model(x, center, gc)
            elif self.opt.recon_arch == 'FlatResUNet':
                y = self.rec_model(x, center, gc)
            elif self.opt.recon_arch == 'Identity':
                y = self.rec_model(x)
                y = torchvision.transforms.functional.center_crop(y, output_size=(self.estimateH, self.estimateW))
                y = ut.fwd_tone(ut.fwd_gamma(y, gc))

        self.interm = y
        images = list(image for image in y)

        # Debugging
        # print(f"Num Images: {len(images)}, Shapes: {[img.shape for img in images]}") 
        # print(type(target))

        # if self.training and target is None:
        #     raise ValueError("Targets should not be None when in training mode")
        
        # if self.training:
        #     for t in target:
        #         if t is None:
        #             raise ValueError("Target is None Error")

        if is_training:
            # print("Training Mode")
            preds = self.detector(images, target)
        else:
            # print("Evaluation Mode")
            preds = self.detector(images)

        # Debugging
        # print(f"Type y (recon): {type(y)}, Size y: {y.shape}")
        # print(f"Predictions type: {type(preds)}, Info: {preds}")
        
        return y, preds



########################
###### FlatRCNN Color Calibration ########
########################
class FlatRCNNColorCalib(nn.Module):
    def __init__(self, opt, height, width, n_channels=3):
        super(FlatRCNN, self).__init__()

        #* Reconstruction Network
        self.height = height
        self.width = width
        if not hasattr(opt, "tm_gamma_op"):
            opt.tm_gamma_op = 2.2

        self.opt = opt
        self.estimateH = opt.estimateH # Height for recon
        self.estimateW = opt.estimateW # Weight for recon
        self.raw_proc = opt.raw_proc # Raw processing. Defaults to False.

        if self.opt.recon_arch == 'TrainableInversion':
            psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0
            psf_rgb = debayer(psf, opt.bayer_pattern)
            psf_rgb = psf_rgb / np.max(psf_rgb, axis=(0, 1), keepdims=True) # Normalize
            psf_tensor = torch.from_numpy(psf_rgb).permute(2, 0, 1)[None, ::].float() # To Tensor
            _, _, self.sensorH, self.sensorW = psf_tensor.shape 
            self.psf = psf_tensor
            self.rec_model = TrainableInversion(self.opt, psf_tensor)
            
        elif self.opt.recon_arch == 'FlatNet': # Defaults to True
            self.rec_model = FlatNetColorCalib(opt, height, width, 3)
            
        elif self.opt.recon_arch == 'FlatResUNet':
            self.rec_model = FlatResUNet(opt, height, width, 3)
            
        elif self.opt.recon_arch == 'Identity': # Use an identity model (no reconstruction)
            self.rec_model = nn.Identity()

        # Faster R-CNN Network
        # Initialize Faster RCNN detector with default weights
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.detector = fasterrcnn_resnet50_fpn_v2(weights=weights)
        # Model re-init for ped class
        self.num_classes = 2  # person (1) + background (1)
        # Get number of input features for the classifier
        in_features = self.detector.roi_heads.box_predictor.cls_score.in_features
        self.detector.roi_heads.box_predictor = FastRCNNPredictor(in_features, 
                                                                  self.num_classes)

        # Freeze the reconstruction model during training
        self.freeze_recon = opt.freeze_recon
        if self.freeze_recon: # Defaults to True
            for param in self.rec_model.parameters():
                param.requires_grad = False

    def forward(self, x, center=None, target=None, gc=None):
        """
        The forward NN for FlatRCNN.

        Args:
            x (img): Image being processed.
            center (PIL Image or Tensor, optional): Crops the center of x. Defaults to None.
            target (_type_, optional): _description_. Defaults to None.
            gc (_type_, optional): _description_. Defaults to None.

        Returns:
            _type_: _description_
        """
        if gc == None:
            gc = self.opt.tm_gamma_op

        # FlatNet (Reconstruction Model Training)
        is_training = self.training
        with torch.set_grad_enabled(not self.freeze_recon):
            if self.opt.recon_arch == 'TrainableInversion':
                _, _, xh, xw = x.shape
                padsH = self.sensorH - xh
                padsW = self.sensorW - xw
                if (padsH > 0) or (padsW > 0):
                    x = F.pad(x, 
                              (padsW//2, padsW//2, padsH//2, padsH//2), 
                              mode='replicate') 
                    
                xrec = self.rec_model(x)
                # Max values for each input
                max_value = xrec.reshape(xrec.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)
                xrec = xrec / (max_value + 1e-7)
                
                if center is None:
                    dec_x = torchvision.transforms.functional.center_crop(xrec, output_size=(self.estimateH, self.estimateW))
                else:
                    ch, cw = center[0], center[1]
                    dec_x = xrec[:, :, 
                                 ch - self.estimateH//2:ch + self.estimateH//2, 
                                 cw - self.estimateW//2:cw + self.estimateW//2]
                if self.raw_proc:
                    y = ut.fwd_tone(ut.fwd_gamma(dec_x, gc))
                    
            elif self.opt.recon_arch == 'FlatNet':
                y = self.rec_model(x, center, gc)
                
            elif self.opt.recon_arch == 'FlatResUNet':
                y = self.rec_model(x, center, gc)
                
            elif self.opt.recon_arch == 'Identity':
                y = self.rec_model(x)
                y = torchvision.transforms.functional.center_crop(y, output_size=(self.estimateH, self.estimateW))
                y = ut.fwd_tone(ut.fwd_gamma(y, gc))

        # Output for FlatNet (reconstruction)
        self.interm = y
        images = list(image for image in y)

        # Debugging
        # print(type(target))
        # print(len(target))
        # print(len(target[0]))

        # if self.training and target is None:
        #     raise ValueError("Targets should not be None when in training mode")
        
        # if self.training:
        #     for t in target:
        #         if t is None:
        #             raise ValueError("Target is None Error")

        # Faster R-CNN
        if is_training: # For training
            preds = self.detector(images, target)
        else:
            preds = self.detector(images)
        
        return y, preds