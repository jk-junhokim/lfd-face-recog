import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import skimage
import utils as ut
from utils import *
from utils import debayer
# import numpy as np 
# import scipy.io as sio
# from einops import rearrange, reduce, repeat
# from self_attention_cv import TransformerEncoder
# from self_attention_cv.common import expand_to_batch
import torchvision.models as models
# import math
from skimage.metrics import peak_signal_noise_ratio as psnr
import cv2

class SensorBinning(nn.Module):
	def __init__(self, opt):
		super(SensorBinning, self).__init__()
		self.bin_factor = opt.bin_factor

	def forward(self, x):
		x = F.interpolate(x, 
						scale_factor = 1/self.bin_factor, 
						mode = 'bilinear')
		return x

class SensorQuantizer(nn.Module):
	def __init__(self, opt):
		super(SensorQuantizer, self).__init__()
		self.bits = opt.bits

	def forward(self, x):
		x = quant(x, self.bits)
		return x
	
class SimulateFromReal(nn.Module):
	def __init__(self, full_meas, scene_size, opt):
		"""
		Simulation using Point Spread Function (PSF) and 
		parameters (e.g. noise, quantization).
		"""
		super(SimulateFromReal, self).__init__()

		# Add noise
		if not hasattr(opt, "shot_noise"): # Defaults to False
			opt.shot_noise = 0.0001

		self.opt = opt
		self.sceneH, self.sceneW = scene_size[0], scene_size[1]
		self.fullmeasH, self.fullmeasW = full_meas[0], full_meas[1]
		
		psf = cv2.imread(resolve_psf_path(opt.psf_path), -1) / 65535.0
		# ut.mprint(f"## PSF Shape: {psf.shape}")
  
		# DEBAYER
		psf_rgb = debayer(psf, opt.bayer_pattern)
		psf = torch.from_numpy(psf_rgb)[None, ::].permute(0, 3, 1, 2).float()
		psf_norm = torch.sum(psf, dim=(2, 3), keepdim=True)
		psf = psf / psf_norm
		_, _, self.sensorH, self.sensorW = psf.shape 
		self.psf_padded = torch.zeros(1, 3, self.fullmeasH, self.fullmeasW)

		self.a = nn.Parameter(torch.tensor([0.0])) # Dummy param
		self.measH, self.measW = opt.cropHeight, opt.cropWidth # Sensor capture dimension
  
		# Final Padded PSF
		self.psf_padded[:,:,
						self.fullmeasH//2 - self.sensorH//2: self.fullmeasH//2 + self.sensorH//2,
						self.fullmeasW//2 - self.sensorW//2: self.fullmeasW//2 + self.sensorW//2] = psf

		if self.opt.quantize:
			self.quantizer = SensorQuantizer(self.opt)	
		
		self.randomize_noise = opt.randomize_noise

	def forward(self, xpadded):
		test_mode = not self.training
		randomize_noise = self.randomize_noise and (not test_mode)
		# print(self.maskH)
		# print(x.shape)	
		# _, _, xh, xw = x.shape
		# xpadded = torch.zeros(x.shape[0], x.shape[1], self.measH,self.measW).to(x.device)
		# xpadded[:, :, self.opt.offsetH:self.opt.offsetH+self.sceneH,
		# self.opt.offsetW:self.opt.offsetW+self.sceneW] = x
		psf = self.psf_padded.to(xpadded.device)

		# FORWARD SIMULATION
		out = F.relu(fft_conv2d(xpadded, psf))

		_, och, oh, ow = out.shape
		# if self.opt.normBefore:
		out = out.reshape(out.shape[0], -1)
		omax = out.max(1, keepdim=True)[0]
		out = out/(omax + 1e-6)
		out = out.reshape(out.shape[0], och, oh, ow)
		# out_fl = out
		out = torchvision.transforms.functional.center_crop(out, 
															[self.measH, self.measW])

		if self.opt.addnoise: # True
			out = torch.clip(apply_noise(out, 
										self.opt.norm_ratio, 
										randomize_noise, 
										self.opt.shot_noise), 
                    					0, 
                         				1,)

		if self.opt.quantize: # Defaults to True
			out = self.quantizer(out)
		
		return out

	def get_psf(self):
		return self.psf.detach().clone()
	
	def get_hmap(self):
		pass


class IdentityForward(nn.Module):
	def __init__(self):
		super(IdentityForward, self).__init__()
		self.a = nn.Parameter(torch.tensor([0.]))

	def forward(self, x):
		return x

	def get_psf(self):
		return torch.randn_like(self.a)

