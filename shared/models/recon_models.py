import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia.geometry.transform as KT
import kornia.geometry.calibration as KC
# import skimage
# import sys
from utils import *
import numpy as np 
import scipy.io as sio
# from einops import rearrange, reduce, repeat
# from self_attention_cv import TransformerEncoder
# from self_attention_cv.common import expand_to_batch
import torchvision.models as models
from torchvision import transforms
# import math
from models.unet import UNetSymmetric, UNetMeasurement
from models.flatnet_unet128 import Unet as UNetFlatNet
from models.flatnet_unet128_prev import Unet as UNetFlatNet_prev
from models.resunet_ppm_model import ResUnet_VB
import utils as ut

import cv2
import torchvision


class TrainableInversion(nn.Module):
	def __init__(self, opt, psf):
		super(TrainableInversion, self).__init__()
		self.opt = opt
		self.wiener_kernel = nn.Parameter(ut.get_wiener_matrix(psf, Gamma=opt.gamma))

	def forward(self, x):
		dec_x = fft_conv2d(x, self.wiener_kernel) # deconvoluted x
		return dec_x

class FlatNet(nn.Module):
	def __init__(self, opt, height, width, n_channels=3):
		super(FlatNet, self).__init__()
		self.height = height
		self.width = width
		self.opt = opt
		self.estimateH, self.estimateW = opt.estimateH, opt.estimateW
		
		psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0 # (3000, 4000)
		psf_rgb = debayer(psf, opt.bayer_pattern)
		psf_rgb = psf_rgb / np.max(psf_rgb, axis=(0, 1), keepdims=True)
		psf_tensor = torch.from_numpy(psf_rgb).permute(2, 0, 1)[None, ::].float()
		_, _, self.sensorH, self.sensorW = psf_tensor.shape # (1500, 2000)
		self.psf = psf_tensor
		
		self.ti = TrainableInversion(self.opt, psf_tensor)
		self.raw_proc = opt.raw_proc
		self.unet = UNetFlatNet_prev(self.opt)			

	def forward(self, x, center=None, gc=1.8):
		_, _, xh, xw = x.shape
		padsH = self.sensorH - xh
		padsW = self.sensorW - xw
  
		if (padsH > 0) or (padsW > 0):
			x = F.pad(x, (padsW//2, padsW//2, padsH//2, padsH//2), mode='replicate') 
			
		# SIMULATION (RGB to RGB)
		xrec = self.ti(x) # trainable inversion
		max_value = xrec.reshape(xrec.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)  # max values for each input
		xrec = xrec / (max_value + 1e-7)
		
		if center is None:
			dec_x = torchvision.transforms.functional.center_crop(
							xrec, 
							output_size=(self.estimateH, # 640
										self.estimateW)) # 640
   
		else:
			ch, cw = center[0], center[1]
			dec_x = xrec[:, :, 
						ch - self.estimateH//2:ch + self.estimateH//2,
						cw - self.estimateW//2:cw + self.estimateW//2]

		# Convert to MONO CHANNEL SPACE (bayer)
		self.interm = dec_x # deconvolved x
		dec_r = dec_x[:, 0, ::][:, None, ::]
		dec_g = dec_x[:, 1, ::][:, None, ::]
		dec_b = dec_x[:, 2, ::][:, None, ::]
		dec_fn = torch.cat((dec_r, dec_g, dec_g, dec_b), 1)
		# Bayer + Differentiable
		dec_fn = F.pixel_unshuffle(dec_fn, self.opt.pixelshuffle_ratio)

		y = self.unet(dec_fn) # UNet
		# Debayer + Differentiable
		y = F.pixel_shuffle(y, self.opt.pixelshuffle_ratio) # back to RGB

		if self.raw_proc: # argument controlled
			# y = ut.fwd_tone(ut.fwd_gamma(y, gc))
			y = ut.fwd_gamma(y, gc)

		return y
	
	def reset_ti(self):
		self.ti = TrainableInversion(self.opt, self.psf)

class LowRankTrainableInversion(nn.Module):
	def __init__(self, opt,psf,rank=1):
		super(LowRankTrainableInversion, self).__init__()
		self.opt = opt
		self.wiener_kernel = nn.Parameter(ut.get_wiener_matrix(psf,Gamma=opt.gamma),requires_grad=False)
		initA = torch.empty(self.wiener_kernel.shape[0],self.wiener_kernel.shape[1],rank,self.wiener_kernel.shape[-1])
		initB = torch.zeros(self.wiener_kernel.shape[0],self.wiener_kernel.shape[1],self.wiener_kernel.shape[-2],rank)
		initA = torch.nn.init.kaiming_uniform_(initA)
		self.A = nn.Parameter(initA)
		self.B = nn.Parameter(initB)

	def forward(self,x):
		inv_filt = self.wiener_kernel + torch.matmul(self.B,self.A)
		dec_x = fft_conv2d(x,inv_filt)
		return dec_x
  
class LowRankFlatNet(nn.Module):
	def __init__(self, opt, height, width, n_channels=3):
		super(LowRankFlatNet, self).__init__()
		if not hasattr(opt, "tm_gamma_op"):
			opt.tm_gamma_op = 2.2
		self.height = height
		self.width = width
		self.opt = opt
		self.estimateH, self.estimateW = opt.estimateH, opt.estimateW
		
		psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0
		psf_rgb = debayer(psf,opt.bayer_pattern)
		psf_rgb = psf_rgb / np.max(psf_rgb,axis=(0,1),keepdims=True)
		psf_tensor = torch.from_numpy(psf_rgb).permute(2,0,1)[None,::].float()
		_, _, self.sensorH, self.sensorW = psf_tensor.shape 
		self.psf = psf_tensor
		
		self.ti = LowRankTrainableInversion(self.opt, psf_tensor, self.opt.tirank)
		self.raw_proc = opt.raw_proc
		self.unet = UNetFlatNet(self.opt)
		self.packing_mode = opt.packing_mode			

	def forward(self, x, center=None, gc=2.2):
		_, _, xh, xw = x.shape
		padsH = self.sensorH - xh
		padsW = self.sensorW - xw
  
		if (padsH > 0) or (padsW > 0):
			x = F.pad(x,(padsW//2, padsW//2, padsH//2, padsH//2),mode='replicate') 
		xrec = self.ti(x)
		max_value = xrec.reshape(xrec.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)  # max values for each input
		xrec = xrec / (max_value + 1e-7)
  
		if center is None:
			dec_x = torchvision.transforms.functional.center_crop(
       					xrec,
            			output_size=(self.estimateH, self.estimateW))
		else:
			ch, cw = center[0], center[1]
			dec_x = xrec[:,:,ch - self.estimateH//2:ch + self.estimateH//2,
			cw - self.estimateW//2:cw + self.estimateW//2]
   
		self.interm = dec_x
		dec_r = dec_x[:,0,::][:,None,::]
		dec_g = dec_x[:,1,::][:,None,::]
		dec_b = dec_x[:,2,::][:,None,::]
		dec_fn = torch.cat((dec_r, dec_g, dec_g, dec_b), 1)
  
		if self.packing_mode == 'pixel_shuffle':
			dec_fn = F.pixel_unshuffle(dec_fn, self.opt.pixelshuffle_ratio)
		elif self.packing_mode == 'llpnet':
			dec_fn = ut.packing(dec_fn, self.opt.pixelshuffle_ratio)
   
		y = self.unet(dec_fn)
		if self.packing_mode == 'pixel_shuffle':
			y = F.pixel_shuffle(y, self.opt.pixelshuffle_ratio)
		elif self.packing_mode == 'llpnet':
			y = ut.unpacking(y, self.opt.pixelshuffle_ratio)
    
		if self.raw_proc:
			y = ut.fwd_tone(ut.fwd_gamma(y, self.opt.tm_gamma_op))
   
		return y

	def reset_ti(self):
		self.ti = LowRankTrainableInversion(self.opt, self.psf)
  

class FlatResUNet(nn.Module):
	def __init__(self, opt, height, width, n_channels=3):
		super(FlatResUNet, self).__init__()

		if not hasattr(opt, "tm_gamma_op"):
			opt.tm_gamma_op = 2.2

		self.height = height
		self.width = width
		self.opt = opt
		self.estimateH, self.estimateW = opt.estimateH, opt.estimateW
		
		psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0
		psf_rgb = debayer(psf, opt.bayer_pattern)
		psf_rgb = psf_rgb / np.max(psf_rgb, axis=(0, 1), keepdims=True)
		psf_tensor = torch.from_numpy(psf_rgb).permute(2, 0, 1)[None, ::].float()
		_, _, self.sensorH, self.sensorW = psf_tensor.shape 
		self.psf = psf_tensor
		self.raw_proc = opt.raw_proc
		self.ti = TrainableInversion(self.opt, psf_tensor)
		self.unet = ResUnet_VB(channels=3*(opt.pixelshuffle_ratio**2), dim=opt.n_filts, out_dim=3*(opt.pixelshuffle_ratio**2), dim_mults=(1,2,4,8), resnet_block_groups=8)		

	def forward(self, x, center=None, gc=1.6):
		_, _, xh, xw = x.shape
		padsH = self.sensorH - xh
		padsW = self.sensorW - xw
		
		if (padsH > 0) or (padsW > 0):
			x = F.pad(x, (padsW//2, padsW//2, padsH//2, padsH//2),mode='replicate') 

		xrec = self.ti(x)
		max_value = xrec.reshape(xrec.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)  # max values for each input
		xrec = xrec / (max_value + 1e-7)

		if center is None:
			dec_x = torchvision.transforms.functional.center_crop(xrec, output_size=(self.estimateH, self.estimateW))
		else:
			ch, cw = center[0], center[1]
			dec_x = xrec[:, :, 
								ch - self.estimateH//2:ch + self.estimateH//2,
								cw - self.estimateW//2:cw + self.estimateW//2]
			
		self.interm = dec_x
		dec_fn = F.pixel_unshuffle(dec_x, self.opt.pixelshuffle_ratio)
		y = 0.5 * (F.tanh(self.unet(dec_fn)) + 1.)
		y = F.pixel_shuffle(y, self.opt.pixelshuffle_ratio)

		if self.raw_proc: # defaults to true
			y = ut.fwd_tone(ut.fwd_gamma(y, gc))

		return y
	
	def reset_ti(self):
		self.ti = TrainableInversion(self.opt, self.psf)


class FlatNetColorCalib(nn.Module):
	def __init__(self, opt, height, width, n_channels=3):
		super(FlatNetColorCalib, self).__init__()
		self.height = height
		self.width = width
		self.opt = opt
		self.estimateH, self.estimateW = opt.estimateH, opt.estimateW
		
		psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0
		psf_rgb = debayer(psf, opt.bayer_pattern)
  
		# prototype1 color calibration matrix shipped with the repository
		_default_calib = str(Path(__file__).resolve().parents[2] / 'data' / 'calibration' /
		                     'prototype1_colorchecker_apr3caps_wiener1em5_affineest.mat')
		coloraffine =  sio.loadmat(os.getenv('LENSLESS_COLOR_CALIB_MAT', _default_calib))
		affine_est =  coloraffine['xest']
		psf_rgb[:,:,0] = affine_est[0]*psf_rgb[:,:,0] + affine_est[3]
		psf_rgb[:,:,1] = affine_est[1]*psf_rgb[:,:,1] + affine_est[4]
		psf_rgb[:,:,2] = affine_est[2]*psf_rgb[:,:,2] + affine_est[5]
  
  
		psf_rgb = psf_rgb / np.max(psf_rgb, axis=(0, 1), keepdims=True)
  
		# coloraffine =  sio.loadmat(os.getenv('LENSLESS_COLOR_CALIB_MAT', _default_calib))
		# affine_est =  coloraffine['xest']
		# psf_rgb[:,:,0] = affine_est[0]*psf_rgb[:,:,0] + affine_est[3]
		# psf_rgb[:,:,1] = affine_est[1]*psf_rgb[:,:,1] + affine_est[4]
		# psf_rgb[:,:,2] = affine_est[2]*psf_rgb[:,:,2] + affine_est[5]
  
  
		psf_tensor = torch.from_numpy(psf_rgb).permute(2, 0, 1)[None, ::].float()
		_, _, self.sensorH, self.sensorW = psf_tensor.shape 
		self.psf = psf_tensor
		
		self.ti = TrainableInversion(self.opt, psf_tensor)
		self.raw_proc = opt.raw_proc
		self.unet = UNetFlatNet(self.opt)			

	def forward(self, x, center=None, gc=2.2):
		_, _, xh, xw = x.shape
		padsH = self.sensorH - xh
		padsW = self.sensorW - xw
  
		if (padsH > 0) or (padsW > 0):
			x = F.pad(x, (padsW//2, padsW//2, padsH//2, padsH//2), mode='replicate') 
			
		# Trainable Inversion
		xrec = self.ti(x)
		max_value = xrec.reshape(xrec.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)  # Max values for each input
		xrec = xrec / (max_value + 1e-7)
		
		if center is None:
			dec_x = torchvision.transforms.functional.center_crop(xrec, output_size=(self.estimateH, self.estimateW))
   
		else:
			ch, cw = center[0], center[1]
			dec_x = xrec[:, :, 
						ch - self.estimateH//2:ch + self.estimateH//2,
						cw - self.estimateW//2:cw + self.estimateW//2]

		self.interm = dec_x
		dec_r = dec_x[:, 0, ::][:, None, ::]
		dec_g = dec_x[:, 1, ::][:, None, ::]
		dec_b = dec_x[:, 2, ::][:, None, ::]
		dec_fn = torch.cat((dec_r, dec_g, dec_g, dec_b), 1)
		dec_fn = F.pixel_unshuffle(dec_fn, self.opt.pixelshuffle_ratio)

		# UNet
		y = self.unet(dec_fn)
		y = F.pixel_shuffle(y, self.opt.pixelshuffle_ratio)

		if self.raw_proc:
			y = ut.fwd_tone(ut.fwd_gamma(y, gc))

		return y
	
	def reset_ti(self):
		self.ti = TrainableInversion(self.opt, self.psf)
