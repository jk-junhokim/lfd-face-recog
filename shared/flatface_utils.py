import sys, os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
import utils as ut
from glob import glob
import torchvision.transforms.functional as TF

from models.sensor_models import *
from models.recon_models import *
from models.detect_models import *
from models.recog_models import *


class BBoxGenSave(nn.Module):
    def __init__(self, recon_det, fwdsep=None, skip_imaging=False):
        super(BBoxGenSave, self).__init__()
        self.recon_det = recon_det
        self.fwdsep = fwdsep
        self.fullH = self.recon_det.opt.fullH
        self.fullW = self.recon_det.opt.fullW
        self.estimateH = self.recon_det.opt.estimateH
        self.estimateW = self.recon_det.opt.estimateW
        self.sceneH = self.recon_det.opt.sceneH
        self.sceneW = self.recon_det.opt.sceneW

        self.pad = (
            -(self.estimateW - self.sceneW) // 2,
            -(self.estimateW - self.sceneW) // 2,
            -(self.estimateH - self.sceneH) // 2,
            -(self.estimateH - self.sceneH) // 2,
        )

        self.tm_gamma_ip = self.recon_det.opt.tm_gamma_ip
        self.skip_imaging = skip_imaging

    def forward(self, x):
        if not self.skip_imaging:
            if self.fwdsep is not None:
                x = ut.inv_gamma(ut.inv_tone(x), self.tm_gamma_ip)
                x_res = F.interpolate(x, size=(self.estimateH, self.estimateW), mode="bilinear")
                x_sce = F.pad(x_res, self.pad, "replicate")

                x_pad = torch.zeros(x.shape[0], 3, self.fullH, self.fullW).to(x.device)
                x_pad[
                    :,
                    :,
                    self.fullH // 2 - self.sceneH // 2 : self.fullH // 2 + self.sceneH // 2,
                    self.fullW // 2 - self.sceneW // 2 : self.fullW // 2 + self.sceneW // 2,
                ] = x_sce

                meas = self.fwdsep(x_pad)
            else:
                meas = x

            op, pred = self.recon_det(meas, None, None, None)

            det_label = torch.ones(x.shape[0]).to(x.device)
            bbox = []
            op_crops = []  # save cropped regions here

            for ii in range(x.shape[0]):
                pred_scores = pred[ii]["scores"]
                pred_boxes = pred[ii]["boxes"]
                pred_boxes = pred_boxes[pred_scores > 0.9, :]

                if pred_boxes.shape[0] != 0:
                    x0 = int(pred_boxes[0][0])
                    y0 = int(pred_boxes[0][1])
                    x1 = int(pred_boxes[0][2])
                    y1 = int(pred_boxes[0][3])
                    w = x1 - x0
                    h = y1 - y0

                    crop = TF.crop(op[ii], y0, x0, h, w)
                    op_crops.append(crop)
                    bbox.append([x0, y0, h, w])
                    det_label[ii] = 1
                else:
                    _, H, W = op[ii].shape
                    crop = op[ii]  # full image if detection fails
                    op_crops.append(crop)
                    bbox.append([0, 0, H, W])
                    det_label[ii] = 0

        return op_crops, torch.tensor(bbox), det_label
    
    
class BBoxGen(nn.Module):
    def __init__(self, recon_det, fwdsep=None, skip_imaging=False):
        super(BBoxGen, self).__init__()
        self.recon_det = recon_det
        # self.mean_bgr = recog_model.mean_bgr
        self.fwdsep = fwdsep
        self.fullH = self.recon_det.opt.fullH
        self.fullW = self.recon_det.opt.fullW
        self.estimateH = self.recon_det.opt.estimateH
        self.estimateW = self.recon_det.opt.estimateW
        self.sceneH = self.recon_det.opt.sceneH
        self.sceneW = self.recon_det.opt.sceneW
        
        self.pad = (-(self.estimateW - self.sceneW)//2,-(self.estimateW - self.sceneW)//2,
                    -(self.estimateH - self.sceneH)//2, -(self.estimateH - self.sceneH)//2)
        
        # self.recog_face_size = recog_model.opt.recog_face_size
        self.tm_gamma_ip = self.recon_det.opt.tm_gamma_ip
        self.skip_imaging = skip_imaging
        
    def forward(self,x):
        if not self.skip_imaging:
            if self.fwdsep is not None:
                x = ut.inv_gamma(ut.inv_tone(x), self.tm_gamma_ip)
                x_res = F.interpolate(x, size=(self.estimateH, self.estimateW), mode='bilinear')
                x_sce = F.pad(x_res, self.pad, 'replicate')
                x_pad = torch.zeros(x.shape[0], 3, self.fullH, self.fullW).to(x.device)
                x_pad[:,:,self.fullH//2 - self.sceneH//2:
                    self.fullH//2 + self.sceneH//2,
                    self.fullW//2 - self.sceneW//2:
                    self.fullW//2 + self.sceneW//2] = x_sce
                
                meas = self.fwdsep(x_pad)
                
            else: # this is for no simulation
                meas = x
            
            op, pred = self.recon_det(meas, None, None, None)
            
            # op: reconstructed image
            # pred: bboxes, labels, scores
            
            det_label = torch.ones(x.shape[0]).to(x.device)
            bbox = []
            
            for ii in range(x.shape[0]):
                pred_scores = pred[ii]['scores']
                pred_boxes = pred[ii]['boxes']
                pred_boxes = pred_boxes[pred_scores>0.9, :]
                # print(pred_boxes.shape, 'predboxes')
                
                if pred_boxes.shape[0] != 0:
                    # Bounding box with highest probability
                    x = pred_boxes[0][0]
                    y = pred_boxes[0][1]
                    w = pred_boxes[0][2] - pred_boxes[0][0]
                    h = pred_boxes[0][3] - pred_boxes[0][1]
                    temp_crop = TF.crop(op[ii,::][None,::], int(y), int(x), int(h), int(w))
                    bbox.append([x, y, h, w])
                    det_label[ii] = 1
                    
                else:
                    # det_label[ii] = 0
                    # bbox.append([5555, 5555, 5555, 5555])
                    det_label[ii] = 0
                    _, image_height, image_width = op[ii].shape
                    bbox.append([0, 0, image_height, image_width])
                    
        return torch.tensor(bbox), det_label
    
    
class FlatFaceBBoxDataset:
    def __init__(self, file_root, DR=8, id_list=None):
        self.id_list = [str(i) for i in id_list] if id_list is not None else None
        # print(self.id_list)
        self.imlist = self.get_imlist(file_root)
        self.file_root = file_root
        self.DR = DR
        
    def get_imlist(self, data_dir):
        self.ids = [x for x in os.listdir(data_dir) if x.isdigit() and x in self.id_list]
        fnames_all = []
        for id in self.ids:
            fnames = glob(data_dir + '/' + id + '/*.png')
            fnames_all = fnames_all + fnames
        
        # print(fnames_all)
        return fnames_all

    def debayer(self, meas, pattern='rggb'):
        meas = meas.astype(np.float64)
        if pattern == 'rggb':
            meas_1 = meas[0::2, 0::2] # r
            meas_2 = meas[0::2, 1::2] # gb
            meas_3 = meas[1::2, 0::2] # gr
            meas_4 = meas[1::2, 1::2] # b
            meas_g = 0.5 * (meas_2 + meas_3)
            meas_new = np.zeros((meas_g.shape[0], meas_g.shape[1], 3))
            meas_new[:,:,0] = meas_1
            meas_new[:,:,1] = meas_g
            meas_new[:,:,2] = meas_4

        elif pattern == 'bggr':
            meas_1 = meas[0::2, 0::2] # b
            meas_2 = meas[0::2, 1::2] # gb
            meas_3 = meas[1::2, 0::2] # gr
            meas_4 = meas[1::2, 1::2] # r
            meas_g = 0.5 * (meas_2 + meas_3)
            meas_new = np.zeros((meas_g.shape[0], meas_g.shape[1], 3))
            meas_new[:,:,0] = meas_4
            meas_new[:,:,1] = meas_g
            meas_new[:,:,2] = meas_1

        elif pattern == 'gbrg':
            meas_1 = meas[0::2, 0::2] # g
            meas_2 = meas[0::2, 1::2] # b
            meas_3 = meas[1::2, 0::2] # r
            meas_4 = meas[1::2, 1::2] # g
            meas_g = 0.5 * (meas_1 + meas_4)
            meas_new = np.zeros((meas_g.shape[0], meas_g.shape[1], 3))
            meas_new[:,:,0] = meas_3
            meas_new[:,:,1] = meas_g
            meas_new[:,:,2] = meas_2

        return meas_new

    def __len__(self):
        return len(self.imlist)

    def __getitem__(self, idx):
        im_path = self.imlist[idx] # get element from list
        label = int(im_path.split('/')[-2]) # extract subject idx
        im = cv2.imread(im_path, -1) / ((2**self.DR) - 1) # read image
        im = self.debayer(im, 'rggb') # debayer
        im = torch.from_numpy(im).permute(2, 0, 1).float() # convert to torch
        label_tensor = torch.tensor([label]) # convert to torch

        return im, label_tensor, im_path
    
    
def plotimg(img, sep=True, cmap='gray'):
    if len(img.shape) == 3 and sep:
        f = plt.figure(figsize=(9,3))
        f.add_subplot(131).imshow(img[...,0], cmap=cmap); plt.axis('off')
        f.add_subplot(132).imshow(img[...,1], cmap=cmap); plt.axis('off')
        f.add_subplot(133).imshow(img[...,2], cmap=cmap); plt.axis('off')
    else:
        f = plt.figure(figsize=(5,5))
        f.add_subplot(111).imshow(img, cmap=cmap); plt.axis('off')
        
    plt.tight_layout()
    plt.show()
    
    
class BBoxGenWebcam(nn.Module):
    def __init__(self, recon_det, fwdsep=None, skip_imaging=False):
        super(BBoxGenWebcam, self).__init__()
        self.recon_det = recon_det
        self.fwdsep = fwdsep
        self.fullH = self.recon_det.opt.fullH
        self.fullW = self.recon_det.opt.fullW
        self.estimateH = self.recon_det.opt.estimateH
        self.estimateW = self.recon_det.opt.estimateW
        self.sceneH = self.recon_det.opt.sceneH
        self.sceneW = self.recon_det.opt.sceneW
        
        self.tm_gamma_ip = self.recon_det.opt.tm_gamma_ip
        self.skip_imaging = skip_imaging
        
    def forward(self, x):
        if not self.skip_imaging:
            
            op, pred = self.recon_det(x, None, None, None)
            
            # op: reconstructed image
            # pred: bboxes, labels, scores
            det_label = torch.ones(x.shape[0]).to(x.device)
            bbox = []
            
            for ii in range(x.shape[0]):
                pred_scores = pred[ii]['scores']
                pred_boxes = pred[ii]['boxes']
                pred_boxes = pred_boxes[pred_scores>0.9, :]
                
                if pred_boxes.shape[0] != 0:
                    # Bounding box with highest probability
                    x = pred_boxes[0][0]
                    y = pred_boxes[0][1]
                    w = pred_boxes[0][2] - pred_boxes[0][0]
                    h = pred_boxes[0][3] - pred_boxes[0][1]
                    # temp_crop = TF.crop(op[ii,::][None,::], int(y), int(x), int(h), int(w))
                    bbox.append([x, y, h, w])
                    det_label[ii] = 1
                    
                else:
                    # det_label[ii] = 0
                    # bbox.append([5555, 5555, 5555, 5555])
                    det_label[ii] = 0
                    _, image_height, image_width = op[ii].shape
                    bbox.append([0, 0, image_height, image_width])
                    
        return torch.tensor(bbox), det_label
    
    
class WebcamBBoxDataset:
    def __init__(self, file_root, DR=8, id_list=None):
        self.id_list = [str(i) for i in id_list] if id_list is not None else None
        # print(self.id_list)
        self.imlist = self.get_imlist(file_root)
        self.file_root = file_root
        self.DR = DR
        
    def get_imlist(self, data_dir):
        self.ids = [x for x in os.listdir(data_dir) if x.isdigit() and x in self.id_list]
        fnames_all = []
        for id in self.ids:
            fnames = glob(data_dir + '/' + id + '/*.png')
            fnames_all = fnames_all + fnames
        return fnames_all

    def __len__(self):
        return len(self.imlist)

    def __getitem__(self, idx):
        im_path = self.imlist[idx]
        label = int(im_path.split('/')[-2])
        label_tensor = torch.tensor(label, dtype=torch.long)
        # print(label)
        
        # im = cv2.imread(im_path, -1) / ((2**self.DR) - 1)
        # im = torch.from_numpy(im).permute(2, 0, 1).float() 
        
        im = cv2.imread(im_path, -1)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = im / ((2**8) - 1)
        im = torch.from_numpy(im).permute(2, 0, 1).float()
        im = TF.resize(im, [380, 380])
        im = F.pad(im, pad=[160, 160, 160, 160], mode='replicate')

        return im, label_tensor, im_path