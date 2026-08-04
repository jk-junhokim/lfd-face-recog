import torch
import torch.nn as nn
import torch.nn.functional as F
# import kornia.geometry.transform as KT
# import kornia.geometry.calibration as KC
# import skimage
import os, sys
from utils import *
import numpy as np 
# import scipy.io as sio
# from einops import rearrange, reduce, repeat
# from self_attention_cv import TransformerEncoder
# from self_attention_cv.common import expand_to_batch
# import torchvision.models as models
# from torchvision import transforms
# import math
from models.recon_models import TrainableInversion, FlatNet, FlatResUNet
from models.resnets import Resnet18
import utils as ut
import cv2
import torchvision

# sys.path.insert(0, '../..')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import VGGFace2_pytorch.models.senet as SENet

# num_vgg_classes = 8631

######################
####### SENet #######
######################
class FlatSENet(nn.Module):
    def __init__(self, 
                 opt, 
                 height, 
                 width, 
                 n_channels=3, 
                 senet_path=None, 
                 include_top=True):
        
        super(FlatSENet, self).__init__()
        
        if not hasattr(opt, "tm_gamma_op"):
            opt.tm_gamma_op = 2.2
            
        self.height = height
        self.width = width
        self.opt = opt
        self.estimateH, self.estimateW = opt.estimateH, opt.estimateW # Face image size
        self.raw_proc = opt.raw_proc

        if self.opt.recon_arch == 'TrainableInversion':
            psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0
            psf_rgb = debayer(psf, opt.bayer_pattern)
            psf_rgb = psf_rgb / np.max(psf_rgb, axis=(0, 1), keepdims=True)
            psf_tensor = torch.from_numpy(psf_rgb).permute(2, 0, 1)[None, ::].float()
            _, _, self.sensorH, self.sensorW = psf_tensor.shape 
            self.psf = psf_tensor
            self.rec_model = TrainableInversion(self.opt, psf_tensor)
            
        elif self.opt.recon_arch == 'FlatNet': # Defaults to True
            self.rec_model = FlatNet(opt, height, width, 3)
            
        elif self.opt.recon_arch == 'FlatResUNet':
            self.rec_model = FlatResUNet(opt, height, width, 3)
            
        elif self.opt.recon_arch == 'Identity': # True for training realworld data
            self.rec_model = nn.Identity()
        
        # For evaluation, detach FC layer
        num_vgg_classes = 8631 # for training with vggface2 dataset
        
        # TODO: Find alternative way for lfw evaluation
        if include_top == False and getattr(self.opt, 'trained_on_vgg', False):
            num_vgg_classes = 8631  
        elif include_top == False:
            num_vgg_classes = 3092
            
        self.recog_model = SENet.senet50(num_classes=num_vgg_classes,
                                         include_top=include_top)

        # TODO: make False for training from scratch
        if senet_path is not None:
            senet_load_state_dict(self.recog_model, senet_path)
            
        mean_bgr = torch.tensor([91.4953, 103.8827, 131.0912])
        self.mean_bgr = nn.Parameter(mean_bgr[None, :, None, None],
                                     requires_grad=False)
        
        # Freeze reconstruction network (FlatNet)
        self.freeze_recon = opt.freeze_recon
        if self.freeze_recon: # True
            for param in self.rec_model.parameters():
                param.requires_grad = False
                
    # def makeBboxSquare(self, x1, y1, w, h, img_width, img_height):
    #     """Resize Bbox, Shift Center (if necessary)"""
    #     size = max(w, h)
    #     cx = x1 + w // 2
    #     cy = y1 + h // 2
    #     new_x1 = cx - size // 2
    #     new_y1 = cy - size // 2
    #     new_x1 = max(0, new_x1)
    #     new_y1 = max(0, new_y1)
    #     if new_x1 + size > img_width: # square fits in the image
    #         new_x1 = img_width - size
    #     if new_y1 + size > img_height:
    #         new_y1 = img_height - size

    #     new_x1 = max(0, new_x1)
    #     new_y1 = max(0, new_y1)
    #     return int(new_x1), int(new_y1), int(size), int(size)

    def forward(self, x, center=None, bbox=None, gc=None):
        if gc == None:
            gc = self.opt.tm_gamma_op
            gc = 1.5
            
        is_training = self.training
        with torch.set_grad_enabled(not self.freeze_recon):
            if self.opt.recon_arch == 'TrainableInversion':
                _, _, xh, xw = x.shape
                padsH = self.sensorH - xh
                padsW = self.sensorW - xw
                
                # Add padding for size match
                if (padsH > 0) or (padsW > 0):
                    x = F.pad(x, 
                              (padsW//2, padsW//2, padsH//2, padsH//2), 
                              mode='replicate') 
                xrec = self.rec_model(x) # reconstruct image (FlatNet)
                max_value = xrec.reshape(xrec.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)  # max values for each input
                xrec = xrec / (max_value + 1e-7)
                
                if center is None:
                    dec_x = torchvision.transforms.functional.center_crop(xrec, output_size=(self.estimateH,self.estimateW))
                else:
                    ch, cw = center[0], center[1]
                    dec_x = xrec[:,:,ch - self.estimateH//2:ch + self.estimateH//2,
                    cw - self.estimateW//2:cw + self.estimateW//2]
                
                # Gamma correction
                if self.raw_proc: # True
                    y = ut.fwd_tone(ut.fwd_gamma(dec_x, gc))
            
            elif self.opt.recon_arch == 'FlatNet':
                y = self.rec_model(x, center, gc) # reconstruction + gamma
                
            elif self.opt.recon_arch == 'FlatResUNet':
                y = self.rec_model(x, center, gc)
                
            elif self.opt.recon_arch == 'Identity':
                y = self.rec_model(x)
                y = torchvision.transforms.functional.center_crop(
                                            y, 
                                            output_size=(self.estimateH, 
                                                        self.estimateW))
                if self.raw_proc:
                    y = ut.fwd_gamma(y, gc)
                    # y = ut.fwd_tone(ut.fwd_gamma(y, gc))

        # self.interm = y
        y_crop = [] # reconstructed face images
        for ii in range(y.shape[0]):  # bbox = [x1, y1, width, height]
            # face bbox coordinates
            anchor_w = int(bbox[ii, 0])
            anchor_h = int(bbox[ii, 1])
            newim_w = int(bbox[ii, 2])
            newim_h = int(bbox[ii, 3])
            _, h, w = y[ii].shape 

            # Option1) resize and pad
            size = max(newim_w, newim_h)
            end_w = anchor_w + size
            end_h = anchor_h + size

            end_w_clip = min(end_w, w)
            end_h_clip = min(end_h, h)

            crop = y[ii, :, anchor_h:end_h_clip, anchor_w:end_w_clip]

            pad_right = end_w - end_w_clip
            pad_bottom = end_h - end_h_clip

            if pad_right > 0 or pad_bottom > 0:
                crop = F.pad(crop, 
                             pad=[0, pad_right, 0, pad_bottom], 
                             mode='replicate')
            y_ii = crop[None, :]
            
            # # Option2) resize, no pad
            # # returns square bbox
            # anchor_w, anchor_h, newim_w, newim_h = self.makeBboxSquare(
            #                                                 anchor_w,
            #                                                 anchor_h,
            #                                                 newim_w,
            #                                                 newim_h,
            #                                                 w,
            #                                                 h,)
            
            # # crop face
            # y_ii = y[ii, :, 
            #          anchor_h:anchor_h+newim_h,
            #          anchor_w:anchor_w+newim_w][None, ::]
            
            # image square (False if using makeBboxSquare)
            # if newim_h > newim_w:
            #     y_ii = F.pad(y_ii, 
            #                  (newim_h - newim_w, 0, 0, 0), 
            #                  mode='replicate')
            # elif newim_h < newim_w:
            #     y_ii = F.pad(y_ii, 
            #                  (0, 0, newim_w - newim_h, 0), 
            #                  mode='replicate')
            
            
            y_ii = F.interpolate( # resize to (1, 3, 224, 224)
                y_ii,
                size=(self.opt.recog_face_size, 
                      self.opt.recog_face_size), # 224, 224
                mode='bilinear',
                align_corners=False,)

            y_crop.append(y_ii)
            
        y_crop = torch.cat(y_crop)
        self.interm = y_crop
        y_crop = (y_crop * 255.0) - self.mean_bgr # normalize color
        preds = self.recog_model(y_crop)
        
        return y, preds # reconstructed image, face image
    
    
# For training FLATFACE dataset   
class SENetCropped(nn.Module):
    def __init__(self, opt, senet_path=None, include_top=True):
        super(SENetCropped, self).__init__()
        self.num_classes = opt.num_classes
        self.opt = opt

        # Load pre-trained weights that use 8631 num_classes
        self.recog_model1 = SENet.senet50(num_classes=8631,
                                          include_top=include_top)

        if senet_path is not None:
            senet_load_state_dict(self.recog_model1, senet_path)
            
        state_dict_vgg = self.recog_model1.state_dict()
        
        # Change num_classes to flatface (e.g. 104)
        self.recog_model = SENet.senet50(num_classes=self.num_classes,
                                         include_top=include_top)
        
        # TODO: Double check the transfer learning weights
        my_load_state_dict(self.recog_model, state_dict_vgg)
        
        self.recog_model1 = None
        state_dict_vgg = None
        mean_bgr = torch.tensor([91.4953, 103.8827, 131.0912])
        self.mean_bgr = nn.Parameter(mean_bgr[None, :, None, None],
                                     requires_grad=False)

    def forward(self, x, center=None, bbox=None, gc=None):
        self.interm = x
        x = (x * 255.0) - self.mean_bgr
        preds = self.recog_model(x)
        
        return x, preds


######################
####### DinoV2 #######
######################
class DinoV2Cropped(nn.Module):
    def __init__(self, opt,include_top=True):
        super(DinoV2Cropped, self).__init__()
        self.num_classes = opt.num_classes
        self.opt = opt       
        self.dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        
        for param in self.dino.parameters():
                param.requires_grad = False
                
        self.include_top = include_top
        self.classifier = nn.Linear(768, self.num_classes)
        
    def forward(self, x, center=None, bbox=None, gc=None):
        self.interm = x
        xfeats = self.dino(x)
        preds = self.classifier(xfeats)
        
        if self.include_top:
            return x,preds
        else:
            return x,xfeats
        

######################
####### Resnet #######
######################
class FlatResnet(nn.Module):
    def __init__(self, opt, height, width, n_channels=3, classify=True):
        super(FlatResnet, self).__init__()
        self.height = height
        self.width = width
        if not hasattr(opt, "tm_gamma_op"):
            opt.tm_gamma_op = 2.2
        self.opt = opt
        self.estimateH, self.estimateW = opt.estimateH, opt.estimateW
        self.raw_proc = opt.raw_proc

        if self.opt.recon_arch == 'TrainableInversion':
            psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0
            psf_rgb = debayer(psf,opt.bayer_pattern)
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
        
        num_vgg_classes = 8631
        self.recog_model = Resnet18(num_classes=num_vgg_classes)

        self.freeze_recon = opt.freeze_recon
        if self.freeze_recon:
            for param in self.rec_model.parameters():
                param.requires_grad = False

    def forward(self, x, center=None, bbox=None, gc=None):
        if gc == None:
            gc = self.opt.tm_gamma_op
            
        is_training = self.training
        with torch.set_grad_enabled(not self.freeze_recon):
            if self.opt.recon_arch == 'TrainableInversion':
                _, _, xh, xw = x.shape
                padsH = self.sensorH - xh
                padsW = self.sensorW - xw
                if (padsH > 0) or (padsW > 0):
                    x = F.pad(x,(padsW//2, padsW//2, padsH//2, padsH//2),mode='replicate') 
                xrec = self.rec_model(x)
                max_value = xrec.reshape(xrec.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)  # max values for each input
                xrec = xrec / (max_value + 1e-7)
                
                if center is None:
                    dec_x = torchvision.transforms.functional.center_crop(xrec,output_size=(self.estimateH,self.estimateW))
                else:
                    ch, cw = center[0], center[1]
                    dec_x = xrec[:,:,ch - self.estimateH//2:ch + self.estimateH//2,
                    cw - self.estimateW//2:cw + self.estimateW//2]
                    
                if self.raw_proc:
                    y = ut.fwd_tone(ut.fwd_gamma(dec_x, gc))
            
            elif self.opt.recon_arch == 'FlatNet':
                y = self.rec_model(x, center, gc)
                
            elif self.opt.recon_arch == 'FlatResUNet':
                y = self.rec_model(x, center, gc)
                
            elif self.opt.recon_arch == 'Identity':
                y = self.rec_model(x)
                y = torchvision.transforms.functional.center_crop(y,output_size=(self.estimateH, self.estimateW))
                y = ut.fwd_tone(ut.fwd_gamma(y, gc))

        # self.interm = y
        y_crop = []
        for ii in range(y.shape[0]):
            anchor_w = bbox[ii,0]
            anchor_h = bbox[ii,1]
            newim_w = bbox[ii,2]
            newim_h = bbox[ii,3]
            y_ii = y[ii,:,anchor_h:anchor_h+newim_h,anchor_w:anchor_w+newim_w][None,::]
            
            if newim_h > newim_w:
                y_ii = F.pad(y_ii,
                             (newim_h - newim_w,0,0,0), 
                             mode='replicate')
                
            elif newim_h < newim_w:
                y_ii = F.pad(y_ii,
                             (0,0,newim_w - newim_h,0), 
                             mode='replicate')
            
            y_ii = F.interpolate(y_ii,
                                 size=(self.opt.recog_face_size,
                                        self.opt.recog_face_size),
                                 mode='bilinear')
            y_crop.append(y_ii)
            
        y_crop = torch.cat(y_crop)
        self.interm = y_crop
        preds = self.recog_model(y_crop)
        
        return y, preds


# class FlatIncResnet(nn.Module):
#     def __init__(self, opt, height, width, n_channels=3, classify=True):
#         super(FlatIncResnet, self).__init__()
#         self.height = height
#         self.width = width
        
#         if not hasattr(opt, "tm_gamma_op"):
#             opt.tm_gamma_op = 2.2
            
#         self.opt = opt
#         self.estimateH, self.estimateW = opt.estimateH, opt.estimateW
#         self.raw_proc = opt.raw_proc

#         if self.opt.recon_arch == 'TrainableInversion':
#             psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0
#             psf_rgb = debayer(psf,opt.bayer_pattern)
#             psf_rgb = psf_rgb / np.max(psf_rgb,axis=(0,1),keepdims=True)
#             psf_tensor = torch.from_numpy(psf_rgb).permute(2,0,1)[None,::].float()
#             _, _, self.sensorH, self.sensorW = psf_tensor.shape 
#             self.psf = psf_tensor
#             self.rec_model = TrainableInversion(self.opt,psf_tensor)
#         elif self.opt.recon_arch == 'FlatNet':
#             self.rec_model = FlatNet(opt,height,width,3)
#         elif self.opt.recon_arch == 'FlatResUNet':
#             self.rec_model = FlatResUNet(opt,height,width,3)
#         elif self.opt.recon_arch == 'Identity':
#             self.rec_model = nn.Identity()
        

#         self.recog_model = InceptionResnetV1(pretrained='vggface2', classify=classify)

#         self.freeze_recon = opt.freeze_recon

#         if self.freeze_recon:
#             for param in self.rec_model.parameters():
#                 param.requires_grad = False

#     def forward(self, x, center=None, bbox=None, gc=None):
#         if gc == None:
#             gc = self.opt.tm_gamma_op
#         is_training = self.training
#         with torch.set_grad_enabled(not self.freeze_recon):
#             if self.opt.recon_arch == 'TrainableInversion':
#                 _, _, xh, xw = x.shape
#                 padsH = self.sensorH - xh
#                 padsW = self.sensorW - xw
#                 if (padsH > 0) or (padsW > 0):
#                     x = F.pad(x,(padsW//2, padsW//2, padsH//2, padsH//2),mode='replicate') 
#                 xrec = self.rec_model(x)
#                 max_value = xrec.reshape(xrec.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)  # max values for each input
#                 xrec = xrec / (max_value + 1e-7)
#                 if center is None:
#                     dec_x = torchvision.transforms.functional.center_crop(xrec,output_size=(self.estimateH,self.estimateW))
#                 else:
#                     ch, cw = center[0], center[1]
#                     dec_x = xrec[:,:,ch - self.estimateH//2:ch + self.estimateH//2,
#                     cw - self.estimateW//2:cw + self.estimateW//2]
#                 if self.raw_proc:
#                     y = ut.fwd_tone(ut.fwd_gamma(dec_x,gc))
            
#             elif self.opt.recon_arch == 'FlatNet':
#                 y = self.rec_model(x,center,gc)
#             elif self.opt.recon_arch == 'FlatResUNet':
#                 y = self.rec_model(x,center,gc)
#             elif self.opt.recon_arch == 'Identity':
#                 y = self.rec_model(x)
#                 y = torchvision.transforms.functional.center_crop(y,output_size=(self.estimateH,self.estimateW))
#                 y = ut.fwd_tone(ut.fwd_gamma(y,gc))

#         # self.interm = y
#         y_crop = []
#         for ii in range(y.shape[0]):
#             anchor_w = bbox[ii,0]
#             anchor_h = bbox[ii,1]
#             newim_w = bbox[ii,2]
#             newim_h = bbox[ii,3]
#             y_ii = y[ii,:,anchor_h:anchor_h+newim_h,anchor_w:anchor_w+newim_w][None,::]
#             if newim_h > newim_w:
#                 y_ii = F.pad(y_ii,(newim_h - newim_w,0,0,0),mode='replicate')
#             elif newim_h < newim_w:
#                 y_ii = F.pad(y_ii,(0,0,newim_w - newim_h,0),mode='replicate')
            
#             y_ii = F.interpolate(y_ii,size=(self.opt.recog_face_size,self.opt.recog_face_size),mode='bilinear')
#             y_crop.append(y_ii)
#         y_crop = torch.cat(y_crop)
#         self.interm = y_crop
#         preds = self.recog_model(y_crop)
        
#         return y, preds