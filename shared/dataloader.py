import os
import numpy as np
import torch
from PIL import Image
from PIL import ImageFile
import torchvision
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF
from torchvision.transforms import v2 as T
import cv2
from pathlib import Path
import utils as ut
from typing import Dict, List, Optional, Tuple, Any
import scipy.io as sio
from torch.utils import data
import collections

class DatasetFromFilenamesWiderFace:
	def rand_hor_flip(self, im, target):
		state = torch.randint(low=0, high=2, size=(1,))[0]
		if state == 1:
			im_w = im.shape[-1]
			im = TF.hflip(im)
			bbox = target['boxes']

			bbox_flipped = torch.zeros_like(bbox)
			bbox_flipped[:,0] = im_w - 1 - bbox[:,0]
			bbox_flipped[:,1] = bbox[:,1]
			bbox_flipped[:,2] = im_w - 1 - bbox[:,2]
			bbox_flipped[:,3] = bbox[:,3]
		
			target["boxes"] = bbox_flipped
			
		return im, target

	def __init__(self, 
				filenames_loc_orig, 
				filenames_loc_mask, 
				bg_filenames, 
				opt, 
				test_mode=False):
		"""
		Args:
			filenames_loc_orig (str): Directory path to .txt file with images
			filenames_loc_mask (str): Directory path to .txt file with annotated images
			bg_filenames (str): Directory path to .txt file with MIRFLICKR dataset.
			See mirflickr_description.md for more details.
			opt (parser): All arguments.
			test_mode (bool, optional): True for validation dataset. Defaults to False.
		"""
		self.filenames_orig = filenames_loc_orig
		self.paths_orig = self.get_paths(self.filenames_orig, opt)
		self.filenames_mask = filenames_loc_mask
		self.paths_mask = self.get_paths(self.filenames_mask, opt)
		self.paths_bg = self.get_paths(bg_filenames, opt)
		self.num_im = len(self.paths_orig)
		self.num_bg = len(self.paths_bg)
		self.totensor = torchvision.transforms.ToTensor()

		# Setting the scaling factor
		if not test_mode:
			self.resize_bg = torchvision.transforms.RandomResizedCrop((opt.sceneH, opt.sceneW), antialias=True)
		else:
			self.resize_bg = torchvision.transforms.Resize((opt.sceneH, opt.sceneW), antialias=True)
		
		self.resize_sc = torchvision.transforms.Resize((opt.estimateH, opt.estimateW), antialias=True)
		self.opt = opt

		self.scene_nz = opt.scene_nz
		self.fullH = opt.fullH
		self.fullW = opt.fullW
		self.sceneH = opt.sceneH
		self.sceneW = opt.sceneW

		# Data augmentation
		self.transforms  = T.Compose([T.RandomHorizontalFlip(0.5)])
		self.test_mode = test_mode
		
		self.bs_hmin = opt.bs_hmin
		self.bs_hmax = opt.bs_hmax
		self.bs_wmin = opt.bs_wmin
		self.bs_wmax = opt.bs_wmax

	def __len__(self):
		return len(self.paths_orig)

	def __getitem__(self, index):

		im_path = self.paths_orig[index % self.num_im]
		mask_path = self.paths_mask[index % self.num_im]
		image_id = torch.tensor([index % self.num_im])

		# 1) Load and preprocess the MAIN (face) image
		im = Image.open(im_path) # Image of Interest
		im = im.convert('RGB')
		Xdim, Ydim = im.size # The original image size
		im = self.resize_sc(im)
		im = self.totensor(im)
		im = im[None, ::] # Add dimension (== squeeze(0))

		# 2) Load a BACKGROUND image
		bg_path = self.paths_orig[index % self.num_bg]
		bg = Image.open(bg_path)
		bg = bg.convert('RGB')
		bg = self.resize_bg(bg)
		bg = self.totensor(bg)
		bg = bg[None, ::]

		# Resolution scaling factor
		resX = (self.opt.estimateW / Xdim)
		resY = (self.opt.estimateH / Ydim)

		# 3) Load bounding boxes
		box = sio.loadmat(mask_path)['boxes']
		num_objs = box.shape[0]
		boxes = [] # Bounding boxes for a single image

		# Bottom-Left Corner: (xmin, ymin)
		# Top-Left Corner: (xmin, ymax)
		# Top-Right Corner: (xmax, ymax)
		# Bottom-Right Corner: (xmax, ymin)

		for i in range(box.shape[0]):
			xmin = np.floor(resX * (box[i,0]))
			xmax = np.floor(resX * (box[i,2]))
			ymin = np.floor(resY * (box[i,1]))
			ymax = np.floor(resY * (box[i,3]))
			boxes.append([xmin, ymin, xmax, ymax])

		# There is only one class (in case of classification)
		# Suppose all instances are not crowd
		boxes = torch.as_tensor(boxes, dtype=torch.float32)
		labels = torch.ones((num_objs,), dtype=torch.int64)
		area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
		iscrowd = torch.zeros((num_objs,), dtype=torch.int64)

		# Bounding boxes, class labels, area, crowd
		target = {}
		target["boxes"] = boxes
		target["labels"] = labels
		target["image_id"] = image_id
		target["area"] = area
		target["iscrowd"] = iscrowd

		# if not self.test_mode:
			# im, target = self.rand_hor_flip(im, target)

		# 4) Paste the resized face image (im) into the center of the background (bg):
		bg[:,:, 
		 self.opt.sceneH//2 - self.opt.estimateH//2: self.opt.sceneH//2 + self.opt.estimateH//2, 
		 self.opt.sceneW//2 - self.opt.estimateW//2: self.opt.sceneW//2 + self.opt.estimateW//2] = im
		im_unproc = ut.inv_gamma(ut.inv_tone(bg), self.opt.tm_gamma_ip) # Adjust the tones and linearize the luminance

		# Create a 4-dimensional tensor filled with zeros. 
		# The dimensions are: (batch size, color channels, height, width)
		scene_full = torch.zeros(1, 3, self.fullH, self.fullW)
		scene_full[:,:,
						 self.fullH//2 - self.sceneH//2:self.fullH//2 + self.sceneH//2,
						 self.fullW//2 - self.sceneW//2:self.fullW//2 + self.sceneW//2] = im_unproc # Insert processed image

		scene_fullhdr = torch.zeros(1, 3, self.fullH, self.fullW) # Another blank tensor
		scene_fullhdr[:,:,
								self.fullH//2 - self.sceneH//2:self.fullH//2 + self.sceneH//2, 
								self.fullW//2 - self.sceneW//2:self.fullW//2 + self.sceneW//2] = bg # Insert original background image to blank tensor

		# 5) Optionally adjust brightness
		bsrc = torch.zeros(1, 3, self.scene_nz, self.scene_nz) # Another blank tensor

		# Randomly adds a specified number of rectangular regions with a value of 1
		if self.opt.bsrc_augment: # Defaults to False
			num_src = torch.randint(0, 4, (1,)) # Random integer between 0 and 3 
			for src in range(num_src): # Each rectangular corner
				lenx = torch.randint(int(self.bs_wmin*self.sceneW), int(self.bs_wmax*self.sceneW), (1,))
				leny = torch.randint(int(self.bs_hmin*self.sceneH), int(self.bs_hmax*self.sceneH), (1,))
				ip_x = torch.randint(0, self.scene_nz-lenx[0], (1,))
				ip_y = torch.randint(0, self.scene_nz-leny[0], (1,))
				bsrc[:, :, ip_y:ip_y+leny[0], ip_x:ip_x+lenx[0]] = 1

		bsrc_full = torch.zeros(1, 3, self.fullH, self.fullW)
		bsrc_full[:, :, 
		self.fullH//2 - self.scene_nz//2:self.fullH//2 + self.scene_nz//2,
		self.fullW//2 - self.scene_nz//2:self.fullW//2 + self.scene_nz//2] = bsrc

		if self.opt.bsrc_augment and (num_src > 0):
			coeff = torch.rand(1)*self.opt.ldr_coeff + 0.02
		else:
			coeff = 1.
		# 6) Return
		# Face image (im): (estimateH, estimateW).
		# Background image (bg): (sceneH, sceneW).
		# Edited image (bg): (1, 3, sceneH, sceneW). 'im' at center.
		# Final image (scene_fullhdr): (1, 3, fullH, fullW). 'bg' at center.

		ldr_scene = coeff * (scene_full) + bsrc_full
		hdr_scene = scene_fullhdr + bsrc_full # size: (fullH, fullW)
		hdr_scene = torch.clip(hdr_scene, 0, 1)

		target_im = hdr_scene[:,:,
							self.fullH//2 - self.opt.estimateH//2:self.fullH//2 + self.opt.estimateH//2,
							self.fullW//2 - self.opt.estimateW//2:self.fullW//2 + self.opt.estimateW//2]
		# --sceneH 700 \
		# --sceneW 700 \
		# --fullH 2120 \
		# --fullW 2324 \
		# --estimateH 640 \
		# --estimateW 640 \
		# target_im: Center crop of size (estimateH, estimateW) 
		# ldr_scene: (1, 3, fullH, fullW)
		return ldr_scene[0, ::], target, target_im[0, ::]	

	def get_paths(self, fname, opt):
		paths = []
		with open(fname, 'r') as f:
			for line in f:
				temp = opt.dataset_root + str(line).strip()
				paths.append(temp)

		return paths


################################################
##################### AFLW #####################
################################################
class DatasetFromFilenamesAFLW:
	def load_anns(self,fname):
		file_lines = []
		with open(fname, 'r') as f:
			for line in f:
				temp = str(line).strip()
				file_lines.append(temp)
		anns = []
		for i in range(len(file_lines)):
			if file_lines[i][0] == 'a':
				file_name = file_lines[i].replace('aflw_orig','')
				aflw_root = os.getenv('LENSLESS_AFLW_ROOT', '')
				full_path = os.path.join(aflw_root, 'aflw/images') + file_name
				num_box = int(file_lines[i+1][0])
				bbox = []
				for j in range(num_box):
					boxes = file_lines[i+2+j]
					bbox.append([float(num) for num in boxes.split(' ')])
				bbox = np.array(bbox,dtype=np.float32)
				bbox_torch = np.zeros_like(bbox)
				for j in range(num_box):
					bbox_torch[j,0] = bbox[j,0]
					bbox_torch[j,1] = bbox[j,1]
					bbox_torch[j,2] = bbox[j,0] + bbox[j,2]
					bbox_torch[j,3] = bbox[j,1] + bbox[j,3]
				
				anns.append([full_path,bbox_torch])
		return anns
	
	def get_paths(self, fname, opt):
		paths = []
		with open(fname, 'r') as f:
			for line in f:
				temp = opt.dataset_root + str(line).strip()
				paths.append(temp)
		return paths
		
	def rand_hor_flip(self,im,target):
		state = torch.randint(low=0,high=2,size=(1,))[0]
		if state == 1:

			im_w = im.shape[-1]
			im = TF.hflip(im)
			bbox = target['boxes']

			bbox_flipped = torch.zeros_like(bbox)
			bbox_flipped[:,0] = im_w - bbox[:,0]
			bbox_flipped[:,1] = bbox[:,1]
			bbox_flipped[:,2] = im_w - bbox[:,2]
			bbox_flipped[:,3] = bbox[:,3]
		
			target["boxes"] = bbox_flipped
		return im, target

	def __init__(self, filenames_loc_orig, bg_filenames, opt, test_mode=False):
		self.anns = self.load_anns(filenames_loc_orig)
		self.paths_bg = self.get_paths(bg_filenames,opt)
		self.num_im = len(self.anns)
		self.num_bg = len(self.paths_bg)

		self.totensor = torchvision.transforms.ToTensor()
		if not test_mode:
			self.resize_bg = torchvision.transforms.RandomResizedCrop((opt.sceneH,opt.sceneW), antialias=True)
		else:
			self.resize_bg = torchvision.transforms.Resize((opt.sceneH,opt.sceneW), antialias=True)
		
		self.resize_sc = torchvision.transforms.Resize((opt.estimateH,opt.estimateW), antialias=True)
		self.opt = opt

		self.scene_nz = opt.scene_nz
		self.fullH = opt.fullH
		self.fullW = opt.fullW
		self.sceneH = opt.sceneH
		self.sceneW = opt.sceneW

		self.transforms  = T.Compose([T.RandomHorizontalFlip(0.5)])
		self.test_mode = test_mode
		self.bs_hmin = opt.bs_hmin
		self.bs_hmax = opt.bs_hmax
		self.bs_wmin = opt.bs_wmin
		self.bs_wmax = opt.bs_wmax
	
	def __len__(self):
		return self.num_im
	
	def __getitem__(self, idx):
		bg_path = self.paths_bg[idx % self.num_bg]
		bg = Image.open(bg_path)
		bg = bg.convert('RGB')
		bg = self.resize_bg(bg)
		bg = self.totensor(bg)
		bg = bg[None,::]
  
		image_path = self.anns[idx][0]
		box = self.anns[idx][1]

		im = Image.open(image_path)
		im = im.convert('RGB')
		Xdim, Ydim = im.size
		
		im = self.totensor(im)
		im = im[None,::]

		Xshift = 0
		Yshift = 0
		if Xdim>Ydim:
			padSize = [0,0,0,Xdim-Ydim]
			Yshift = Xdim-Ydim
			Xshift = 0
		if Ydim>Xdim:
			padSize = [0,Ydim-Xdim,0,0]
			Yshift = 0
			Xshift = Ydim-Xdim
		if (Xdim>Ydim) or (Ydim>Xdim):
			im = F.pad(im, padSize, "replicate")

		Xdim = im.shape[-1]
		Ydim = im.shape[-2]

		im = self.resize_sc(im)

		resX = (self.opt.estimateW/Xdim)
		resY = (self.opt.estimateH/Ydim)

		num_objs = box.shape[0]
		boxes = []

		for i in range(num_objs):
			xmin = np.floor(resX*(box[i,0]))
			xmax = np.floor(resX*(box[i,2]))
			ymin = np.floor(resY*(box[i,1]))
			ymax = np.floor(resY*(box[i,3]))
			boxes.append([xmin, ymin, xmax, ymax])

		boxes = torch.as_tensor(boxes, dtype=torch.float32)
		labels = torch.ones((num_objs,), dtype=torch.int64)
		area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
		# suppose all instances are not crowd
		iscrowd = torch.zeros((num_objs,), dtype=torch.int64)
		target = {}
		target["boxes"] = boxes
		target["labels"] = labels
		target["area"] = area
		target["iscrowd"] = iscrowd

		# if not self.test_mode:
		# im, target = self.rand_hor_flip(im, target)

		bg[:,:,
		 self.opt.sceneH//2 - self.opt.estimateH//2: self.opt.sceneH//2 + self.opt.estimateH//2,
		 self.opt.sceneW//2 - self.opt.estimateW//2: self.opt.sceneW//2 + self.opt.estimateW//2] = im
		im_unproc = ut.inv_gamma(ut.inv_tone(bg), self.opt.tm_gamma_ip)

		scene_full = torch.zeros(1, 3, self.fullH, self.fullW)
		scene_full[:,:,
						 self.fullH//2 - self.sceneH//2:self.fullH//2 + self.sceneH//2,
						 self.fullW//2 - self.sceneW//2:self.fullW//2 + self.sceneW//2] = im_unproc

		scene_fullhdr = torch.zeros(1, 3, self.fullH, self.fullW)
		scene_fullhdr[:,:,
								self.fullH//2 - self.sceneH//2:self.fullH//2 + self.sceneH//2,
								self.fullW//2 - self.sceneW//2:self.fullW//2 + self.sceneW//2] = bg

		bsrc = torch.zeros(1, 3, self.scene_nz, self.scene_nz)
		if self.opt.bsrc_augment:
			num_src = torch.randint(0, 4, (1,))
			for src in range(num_src):
				lenx, leny = torch.randint(int(self.bs_wmin*self.sceneW),int(self.bs_wmax*self.sceneW), (1,)),torch.randint(int(self.bs_hmin*self.sceneH),int(self.bs_hmax*self.sceneH),(1,))
				ip_x, ip_y = torch.randint(0, self.scene_nz-lenx[0], (1,)), torch.randint(0, self.scene_nz-leny[0], (1,))
				bsrc[:,:, ip_y:ip_y+leny[0], ip_x:ip_x+lenx[0]] = 1

		bsrc_full = torch.zeros(1, 3, self.fullH, self.fullW)
		bsrc_full[:,:,
						self.fullH//2 - self.scene_nz//2:self.fullH//2 + self.scene_nz//2,
						self.fullW//2 - self.scene_nz//2:self.fullW//2 + self.scene_nz//2] = bsrc

		if self.opt.bsrc_augment and (num_src > 0):
			coeff = torch.rand(1)*self.opt.ldr_coeff + 0.02
		else:
			coeff = 1.

		ldr_scene = coeff * (scene_full) + bsrc_full

		hdr_scene = scene_fullhdr + bsrc_full
		hdr_scene = torch.clip(hdr_scene,0,1)

		target_im = hdr_scene[:,:,self.fullH//2 - self.opt.estimateH//2:
		self.fullH//2 + self.opt.estimateH//2,
		self.fullW//2 - self.opt.estimateW//2:
		self.fullW//2 + self.opt.estimateW//2]
				
		return ldr_scene[0,::], target, target_im[0,::]	

	def get_paths(self,fname,opt):
		paths = []
		with open(fname, 'r') as f:
			for line in f:
				temp = opt.dataset_root + str(line).strip()
				paths.append(temp)
		return paths


class DatasetFromVGGFace2Filenames:
	"""Load VGGFace2 dataset."""

	def load_anns(self, fname):
		anns = []
		with open(fname, 'r') as f:
			for line in f:
				if line[0] != '#':
					ann = line.rstrip().split(' ') # print(ann)
					image_path = ann[0] # print(ann[2])                
					bbox = np.array(ann[5:9], dtype=np.int64)
					identity = np.array(ann[2], dtype=np.int64)
					anns.append([image_path, bbox, identity])
		return anns
	
	def get_paths(self, fname, dataset_root):
		paths = []
		with open(fname, 'r') as f:
			for line in f:
				temp = dataset_root + str(line).strip()
				paths.append(temp)
		return paths

	def __init__(
				self,
				filenames_loc_orig, 
				bg_filenames, 
				max_face_size,	
				min_face_size,
				dataset_root, 
				fix_face_size, 
				sceneH, 
				sceneW,	
				estimateH, 
				estimateW, 
				scene_nz, 
				fullH, 
				fullW, 
				bsrc_augment,
				tm_gamma_ip=1.8, 
				center_faces=False, 
				ldr_coeff=1.0, 
				test_mode=False,):
		
		self.dataset_root = dataset_root
		self.anns = self.load_anns(filenames_loc_orig)
		self.paths_bg = self.get_paths(bg_filenames, self.dataset_root)
		self.totensor = torchvision.transforms.ToTensor()
		self.test_mode = test_mode
		self.max_face_size = max_face_size
		self.min_face_size = min_face_size
		self.num_bg = len(self.paths_bg)
		
		self.len = len(self.anns)
		self.fix_face_size = self.test_mode or fix_face_size

		if not test_mode:
			self.resize_bg = torchvision.transforms.RandomResizedCrop((sceneH,sceneW), antialias=True)
		else:
			self.resize_bg = torchvision.transforms.Resize((sceneH, sceneW), antialias=True)
		
		self.resize_sc = torchvision.transforms.Resize((estimateH, estimateW), antialias=True)
		
		self.scene_nz = scene_nz
		self.fullH = fullH
		self.fullW = fullW
		self.sceneH = sceneH
		self.sceneW = sceneW
		self.estimateH = estimateH
		self.estimateW = estimateW
		self.bsrc_augment = bsrc_augment # TODO: done
		self.tm_gamma_ip = tm_gamma_ip # TODO: done
		self.center_faces = center_faces
		self.ldr_coeff = ldr_coeff # TODO : done
		
		# self.ldr_nan = 0
		# self.hdr_nan = 0
		
	def __len__(self):
		return self.len
		
	def __getitem__(self, idx):
  
		image_path = self.anns[idx][0]
		# annotation files carry a legacy absolute prefix; remap to the local copy
		image_path = image_path.replace('/net/acadia7a/data/xiangyu/VGG2/',
                                  os.getenv('LENSLESS_VGGFACE2_ROOT', 'vggface2/'))
		bbox_orig = self.anns[idx][1]
		label = torch.from_numpy(self.anns[idx][2])

		image_vgg = Image.open(image_path)
		image_vgg = image_vgg.convert('RGB')
		image_vgg = self.totensor(image_vgg)
  
		_, H, W = image_vgg.shape
		max_side = max(H, W)
		pad_top = (max_side - H) // 2
		pad_bottom = max_side - H - pad_top
		pad_left = (max_side - W) // 2
		pad_right = max_side - W - pad_left
		pad = [pad_left, pad_right, pad_top, pad_bottom] # padding
		image_pad = F.pad(image_vgg, pad, mode='replicate') # add padding
  
		image_re = TF.resize(image_pad, 
                       size=[self.sceneH, self.sceneW], 
                       antialias=True) # resize
  
  
		image_gc = ut.inv_gamma(image_re, self.tm_gamma_ip) # gamma correction
  
		bbox = torch.tensor(bbox_orig, dtype=torch.float)
		bbox[0] += pad_left
		bbox[2] += pad_left
		bbox[1] += pad_top
		bbox[3] += pad_top
		scale = 640 / max_side
		bbox *= scale # scale bbox
		bbox = bbox.round().int()

		scene_full = torch.zeros(1, 3, self.fullH, self.fullW)

		# place scene (face) at center of background
		scene_full[:,:,self.fullH//2 - self.sceneH//2:
					self.fullH//2 + self.sceneH//2,
					self.fullW//2 - self.sceneW//2:
					self.fullW//2 + self.sceneW//2] = image_gc
		scene_fullhdr = scene_full

		bsrc = torch.zeros(1, 3, self.scene_nz, self.scene_nz)
		bsrc_full = torch.zeros(1, 3, self.fullH, self.fullW)
		bsrc_full[:,:,self.fullH//2 - self.scene_nz//2:
					self.fullH//2 + self.scene_nz//2,
					self.fullW//2 - self.scene_nz//2:
					self.fullW//2 + self.scene_nz//2] = bsrc

		coeff = 1.0

		# low dynamic range scene
		ldr_scene = coeff * (scene_full) + bsrc_full
		ldr_scene = torch.nan_to_num(ldr_scene)
		
		# if torch.sum(torch.isnan(ldr_scene)) != 0:
		# 	self.ldr_nan += 1
		
		# high dynamic range scene
		hdr_scene = scene_fullhdr + bsrc_full
		hdr_scene = torch.clip(hdr_scene, 0, 1)
		
		# if torch.sum(torch.isnan(hdr_scene)) != 0:
		# 	self.hdr_nan += 1

		# print('ldr nans:',self.ldr_nan)
		# print('hdr nans:',self.hdr_nan)

		target_im = hdr_scene[:,:,self.fullH//2 - self.estimateH//2:
								self.fullH//2 + self.estimateH//2,
								self.fullW//2 - self.estimateW//2:
								self.fullW//2 + self.estimateW//2]

		# bbox_new = torch.tensor([anchor_w,anchor_h,res_factor,newim_w,newim_h],dtype=torch.float32)
		# offset_cch = self.sceneH//2 - self.estimateH //2
		# offset_ccw = self.sceneW//2 - self.estimateW //2
		# bbox_new = torch.tensor([anchor_w-offset_ccw,
		# 						anchor_h-offset_cch,
		# 						newim_w,
		# 						newim_h],
		# 						dtype=torch.int32)

		return ldr_scene[0,::], bbox, label, target_im[0,::], image_path


class DatasetFromJasper:
	def load_anns(self, fname):
		anns = []
		with open(fname, 'r') as f:
			for line in f:
				image_path = line.strip()
				identity = np.array(image_path.split('/')[1], dtype=np.uint8)
				anns.append([image_path, identity])
		return anns
    
	def __init__(
			self, 
			recog_face_size, 
			filenames_loc_orig, 
			dataset_root, 
			test_mode=False,):

		self.recog_face_size = recog_face_size
		self.dataset_root = dataset_root
		self.anns = self.load_anns(filenames_loc_orig)
		self.totensor = torchvision.transforms.ToTensor()
		self.test_mode = test_mode
		self.len = len(self.anns)

	def __len__(self):
		return self.len

	def __getitem__(self, idx):
		image_path = self.dataset_root + self.anns[idx][0]
		label = torch.tensor(self.anns[idx][1], dtype=torch.long)
		bbox_orig = np.array([0, 0, 224, 224], dtype=np.float32)
		image_recon = Image.open(image_path)
		image_recon = self.totensor(image_recon)
		C, h, w = image_recon.shape

		if (h, w) != (self.recog_face_size, self.recog_face_size):
			image_recon = torchvision.transforms.functional.resize(
								image_recon, 
								size=[self.recog_face_size, 
              						self.recog_face_size],
								antialias=True)
   
		return image_recon, bbox_orig, label-1, image_recon, image_path


class DatasetFromFlatFace:
	def load_anns(self, fname):
		"""Load Annotations"""
		anns = []
		with open(fname, 'r') as f:
			for line in f:
				if line[0] != 'p':
					ann = line.rstrip().split(',') # parse string
					image_path = ann[0].replace('meas', 'recon') # load recon
					bbox = np.array(ann[2:6], dtype=np.float32) # bbox
					identity = np.array(ann[0].split('/')[1], dtype=np.uint8)
					anns.append([image_path, bbox, identity]) # subject class
		return anns
	
	def __init__(
			self, 
			recog_face_size, 
			filenames_loc_orig, 
			dataset_root, 
			test_mode=False,):

		self.recog_face_size = recog_face_size
		self.dataset_root = dataset_root
		self.anns = self.load_anns(filenames_loc_orig)
		self.totensor = torchvision.transforms.ToTensor()
		self.test_mode = test_mode
		self.len = len(self.anns)
  
  
	# def squareBbox(self, bbox, image_height, image_width):
	# 	x, y, h, w = map(int, bbox)
	# 	size = max(h, w)
	# 	new_h = size
	# 	new_w = size
  
	# 	if y + new_h > image_height:
	# 		new_h = image_height - y
	# 		size = new_h 
	# 		new_w = size 

	# 	if x + new_w > image_width:
	# 		new_w = image_width - x
	# 		size = new_w
	# 		new_h = size

	# 	return [x, y, size, size]
  
	def __len__(self):
		return self.len
		
	def __getitem__(self, idx):
		image_path = self.dataset_root + self.anns[idx][0]
		bbox_orig = self.anns[idx][1] # bbox = [x1, y1, width, height]
		label = torch.from_numpy(self.anns[idx][2])

		image_recon = Image.open(image_path)
		image_recon = TF.center_crop(image_recon, [512, 512])
  
		# # Option1) resize, no pad
		# bbox_orig = self.squareBbox(bbox_orig, 512, 512)
		# image_orig = TF.crop(
		# 				image_recon, 
        #                	bbox_orig[1], # y1
        #                 bbox_orig[0], # x1
        #                 bbox_orig[2], # h
        #                 bbox_orig[3]) # w
		# image_orig = image_orig.convert('RGB')  
		# image_orig = self.totensor(image_orig)
  
		# Option2) resize and pad
		image_recon = self.totensor(image_recon)
		anchor_w = int(bbox_orig[0])
		anchor_h = int(bbox_orig[1])
		newim_h = int(bbox_orig[2])
		newim_w = int(bbox_orig[3])

		C, h, w = image_recon.shape
		size = max(newim_w, newim_h)
		end_w = anchor_w + size
		end_h = anchor_h + size

		end_w_clip = min(end_w, w)
		end_h_clip = min(end_h, h)
		image_orig = image_recon[:, anchor_h:end_h_clip, anchor_w:end_w_clip]

		pad_right = end_w - end_w_clip
		pad_bottom = end_h - end_h_clip

		if pad_right > 0 or pad_bottom > 0:
			image_orig = F.pad(image_orig, 
                		pad=[0, pad_right, 0, pad_bottom], 
                  		mode='replicate')
  
		# resize to 224x224
		image_res = torchvision.transforms.functional.resize(
								image_orig, 
								size=[self.recog_face_size, 
              						self.recog_face_size],
								antialias=True)
				
		return image_res, bbox_orig, label-1, image_res, image_path

class DatasetFromWebcam:
	"""Load Webcam from FlatFace dataset."""
	# def load_anns(self, fname): # from flatface webcam data
	# 	anns = []
	# 	with open(fname,'r') as f:
	# 		for line in f:
	# 			if line[0] != 'p':
	# 				ann = line.rstrip().split(',') # parse string
	# 				image_path = ann[0].replace('meas', 'webcam') # load recon
	# 				bbox = np.array(ann[2:6], dtype=np.float32) # bbox
	# 				identity = np.array(ann[0].split('/')[1], dtype=np.uint8)
	# 				anns.append([image_path, bbox, identity]) # subject class
	# 	return anns
 
	def load_anns(self, fname): # from jasper webcam data
		anns = []
		with open(fname,'r') as f:
			for line in f:
				if line[0] != 'p':
					ann = line.rstrip().split(',') # parse string
					image_path = ann[0]
					bbox = np.array(ann[2:6], dtype=np.float32)
					identity = int(ann[0].split('/')[1])
					anns.append([image_path, bbox, identity])
		return anns

	def __init__(
				self,
				filenames_loc_orig, 
				dataset_root, 
				fix_face_size, 
				sceneH, 
				sceneW,	
				estimateH, 
				estimateW, 
				scene_nz, 
				fullH, 
				fullW, 
				bsrc_augment,
				tm_gamma_ip=1.8, 
				center_faces=False, 
				ldr_coeff=1.0, 
				test_mode=False,):
		
		self.dataset_root = dataset_root
		self.anns = self.load_anns(filenames_loc_orig)
		self.totensor = torchvision.transforms.ToTensor()
		self.test_mode = test_mode
		self.len = len(self.anns)
		self.fix_face_size = self.test_mode or fix_face_size

		if not test_mode:
			self.resize_bg = torchvision.transforms.RandomResizedCrop(
											(sceneH,sceneW), 
											antialias=True)
		else:
			self.resize_bg = torchvision.transforms.Resize(
											(sceneH, sceneW), 
											antialias=True)
		self.resize_sc = torchvision.transforms.Resize(
								(estimateH, estimateW),
								antialias=True)
		
		self.scene_nz = scene_nz
		self.fullH = fullH
		self.fullW = fullW
		self.sceneH = sceneH
		self.sceneW = sceneW
		self.estimateH = estimateH
		self.estimateW = estimateW
		self.bsrc_augment = bsrc_augment # TODO: done
		self.tm_gamma_ip = tm_gamma_ip # TODO: done
		self.center_faces = center_faces
		self.ldr_coeff = ldr_coeff # TODO : done
  
	def __len__(self):
		return self.len

	def __getitem__(self, idx):
		image_path = self.dataset_root + self.anns[idx][0]
		bbox_orig = self.anns[idx][1]
		# label = torch.from_numpy(self.anns[idx][2])
		label = torch.tensor(self.anns[idx][2], dtype=torch.long)

		# TODO: for flatface webcam images
		# image_vgg = Image.open(image_path)
		# image_vgg = image_vgg.convert('RGB')
		# image_vgg = self.totensor(image_vgg)
		# image_vgg = TF.center_crop(image_vgg, [512, 512])
  
		# TODO: for jasper webcam images
		image_vgg = Image.open(image_path)
		image_vgg = image_vgg.convert('RGB')
		image_vgg = self.totensor(image_vgg)
		image_vgg = TF.resize(image_vgg, [380, 380], antialias=True)
		image_vgg = F.pad(image_vgg, pad=[160, 160, 160, 160], mode='replicate')
		image_vgg = TF.center_crop(image_vgg, [512, 512])
  
		image_re = TF.resize(image_vgg, 
                       size=[self.sceneH, self.sceneW], 
                       antialias=True) # resize
  
		image_gc = ut.inv_gamma(image_re, self.tm_gamma_ip) # gamma correction
  
		bbox_orig[2], bbox_orig[3] = bbox_orig[3], bbox_orig[2] # h,w -> w,h
		bbox = torch.tensor(bbox_orig, dtype=torch.float)
		scale = 640 / 512
		bbox *= scale
		bbox = bbox.round().int()

		scene_full = torch.zeros(1, 3, self.fullH, self.fullW)

		# place scene (face) at center of background
		scene_full[:,:,self.fullH//2 - self.sceneH//2:
					self.fullH//2 + self.sceneH//2,
					self.fullW//2 - self.sceneW//2:
					self.fullW//2 + self.sceneW//2] = image_gc
		scene_fullhdr = scene_full

		bsrc = torch.zeros(1, 3, self.scene_nz, self.scene_nz)
		bsrc_full = torch.zeros(1, 3, self.fullH, self.fullW)
		bsrc_full[:,:,self.fullH//2 - self.scene_nz//2:
					self.fullH//2 + self.scene_nz//2,
					self.fullW//2 - self.scene_nz//2:
					self.fullW//2 + self.scene_nz//2] = bsrc

		coeff = 1.0

		# low dynamic range scene
		ldr_scene = coeff * (scene_full) + bsrc_full
		ldr_scene = torch.nan_to_num(ldr_scene)
		
		# high dynamic range scene
		hdr_scene = scene_fullhdr + bsrc_full
		hdr_scene = torch.clip(hdr_scene, 0, 1)

		target_im = hdr_scene[:,:,self.fullH//2 - self.estimateH//2:
								self.fullH//2 + self.estimateH//2,
								self.fullW//2 - self.estimateW//2:
								self.fullW//2 + self.estimateW//2]

		return ldr_scene[0,::], bbox, label-1, target_im[0,::], image_path


class LFWDatasetReal(data.Dataset):
	'''
		Dataset subclass for loading LFW images in PyTorch.
		This returns multiple images in a batch.
	'''

	def __init__(self, path_list, issame_list, transforms, split='test'):
		'''
		path_list    -   List of full path-names to LFW images
		'''
		self.files = collections.defaultdict(list)
		self.split = split
		self.files[split] = path_list
		self.pair_label = issame_list
		self.transforms = transforms

	def __len__(self):
		return len(self.files[self.split])

	def __getitem__(self, index):
		img_file = self.files[self.split][index]
		img = cv2.imread(img_file, -1) / 255.
		img = ut.debayer(img)
		img = torch.from_numpy(img).float()
		img = img.permute(2,0,1)

		return img


if __name__ == "__main__":
	filenames_loc_orig = '/data/SonyLensless/datasets/vggface2/train_train.txt'
	bg_filenames = 'filenames/mirflickr25k_train.txt'
	max_face_size = 450
	min_face_size = 250
	dataset_root = '/data/SonyLensless/datasets/'
	fix_face_size = True
	sceneH = 700
	sceneW = 700
	estimateH = 640
	estimateW = 640
	scene_nz = 1200
	fullH = 2120
	fullW = 2324
	bsrc_augment = True
	tm_gamma_ip = 3.5
	center_faces = False
	ldr_coeff = 0.3
	test_mode = False
 
	ds = DatasetFromVGGFace2Filenames(
					filenames_loc_orig=filenames_loc_orig, 
					bg_filenames=bg_filenames,
					max_face_size=max_face_size, 
					min_face_size=min_face_size, 
					dataset_root=dataset_root,
					fix_face_size=fix_face_size, 
					sceneH=sceneH, 
					sceneW=sceneW, 
					estimateH=estimateH,
					estimateW=estimateW, 
					scene_nz=scene_nz, 
					fullH=fullH, 
					fullW=fullW, 
					bsrc_augment=bsrc_augment,
					tm_gamma_ip=tm_gamma_ip, 
					center_faces=center_faces, 
					ldr_coeff=ldr_coeff, 
					test_mode=test_mode,)

	img, bbox, label, _ = ds[2]
	# print(img)
	print(img.shape)
	print(bbox)
    