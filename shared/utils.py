import torch
import torch.nn.functional as F
import numpy as np
import os, sys
import pickle
import time
import argparse
import matplotlib.pyplot as plt
import cv2
import random


def resolve_psf_path(psf_path):
    """Resolve a (possibly stale/relative) PSF path to a usable file.

    Training checkpoints bake in the PSF path used at train time, e.g.
    ``data/psf_30cm_flatlens-v1_y16.tiff``. When that exact path does not
    exist on the current machine, fall back to the PSF tiff bundled with the
    repository under ``data/psf/<basename>`` so inference/eval run from the
    repo defaults without manual path surgery.
    """
    if psf_path and os.path.exists(psf_path):
        return psf_path
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidate = os.path.join(repo_root, "data", "psf", os.path.basename(str(psf_path)))
    if os.path.exists(candidate):
        return candidate
    return psf_path

# from skimage.metrics import peak_signal_noise_ratio as psnr
# from pytorch_msssim import ssim
# from einops import rearrange
# import scipy
# import scipy.stats as stats
# from scipy import signal
# import torchvision
# import shutil
# import pandas as pd
# import csv
# import kornia as K
# import datetime
# from collections import defaultdict, deque
# import errno

def compute_batch_psnr(pr, gt):
	rmse_ = torch.sqrt(F.mse_loss(pr, gt, reduction='none').mean(dim=(1,2,3)))
	return torch.mean(20*torch.log10(1/rmse_))

def make_similar_size(x, y):
	iph,ipw = x.shape[2], x.shape[3]
	oph,opw = y.shape[2], y.shape[3]

	if iph > oph:
		x = x[:,:,iph//2 - oph//2:iph//2 + oph//2, :]
	elif iph < oph:
		padH = (oph - iph)//2
		x = F.pad(x, (0, 0, padH, padH))

	if ipw > opw:
		x = x[:,:,:,ipw//2 - opw//2:ipw//2 + opw//2]
	elif ipw < opw:
		padW = (opw - ipw)//2
		x = F.pad(x, (padW, padW, 0, 0))

	return x

def resize_like(inp,op):
	_, _, oh, ow = op.shape
	inp_r = F.interpolate(inp, size=(oh, ow), mode='bilinear')
	return inp_r

def debayer(meas, pattern='rggb'):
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


def crop_pad_like(x,y):
	iph,ipw = x.shape[2], x.shape[3]
	oph,opw = y.shape[2], y.shape[3]

	if iph > oph:
		x = x[:,:,iph//2 - oph//2:iph//2 + oph//2,:]
	elif iph < oph:
		padH = (oph - iph)//2
		x = F.pad(x,(0,0,padH,padH))

	if ipw > opw:
		x = x[:,:,:,ipw//2 - opw//2:ipw//2 + opw//2]
	elif ipw < opw:
		padW = (opw - ipw)//2
		x = F.pad(x,(padW,padW,0,0))

	return x

def collate_fn(batch):
    return tuple(zip(*batch))

def fft_conv2d(input, kernel, bias=None):
	"""
	:param input: shape (B, Cin, H, W)
	:param kernel: shape (Cout, Cin, H, W)
	:param bias: shape of (B, Cout, H, W)
	:return:
	"""
	# input = torch.rfft(input, 2, onesided=False)
	input = torch.fft.fft2(input)
	kernel = torch.fft.fft2(torch.fft.fftshift(kernel, dim=(-2, -1)))

	## Varun's Implementation
	# # Compute the multiplication
	# # (a+bj)*(c+dj) = (ac-bd)+(ad+bc)j

	# real = input[..., 0] * kernel[..., 0] - input[..., 1] * kernel[..., 1]
	# im = input[..., 0] * kernel[..., 1] + input[..., 1] * kernel[..., 0]
	# # Stack both channels and sum-reduce the input channels dimension
	# outf = torch.stack([real, im], -1)

	## Complex multiplication with custom grad fxn
	outf = input * kernel
	output = torch.fft.ifft2(outf).real
	return output


def jasper_load_state_dict(model, fname):
    """
    Load pretrained weights from a Pickle file, skipping mismatched final FC layers.
    """
    with open(fname, 'rb') as f:
        weights = pickle.load(f, encoding='latin1')

    own_state = model.state_dict()
    for name, param in weights.items():
        if name not in own_state:
            print(f"Skipping unexpected key: {name}")
            continue
        if own_state[name].shape != param.shape:
            print(f"Skipping shape mismatch: {name} (model: {own_state[name].shape}, ckpt: {param.shape})")
            continue
        try:
            own_state[name].copy_(torch.from_numpy(param))
        except Exception as e:
            raise RuntimeError(
                f"Error copying parameter '{name}': model shape {own_state[name].shape}, "
                f"checkpoint shape {param.shape}. Exception: {e}"
            )


def senet_load_state_dict(model, fname):
	"""
	Set parameters converted from Caffe models authors of VGGFace2 provide.
	See https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/.
	Arguments:
		model: model
		fname: file name of parameters converted from a Caffe model, assuming the file format is Pickle.
	"""
	with open(fname, 'rb') as f:
		weights = pickle.load(f, encoding='latin1')

	own_state = model.state_dict()
	for name, param in weights.items():
		if name in own_state:
			try:
				own_state[name].copy_(torch.from_numpy(param))
			except Exception:
				raise RuntimeError('While copying the parameter named {}, whose dimensions in the model are {} and whose '\
								   'dimensions in the checkpoint are {}.'.format(name, own_state[name].size(), param.size()))
		else:
			raise KeyError('unexpected key "{}" in state_dict'.format(name))
		
  	
def calculate_accuracy(pred, gt, reduction=True):
	pred_sm = F.softmax(pred, 1) 
 	# print(pred, 'raw')
	pred_labels = torch.argmax(pred_sm, 1, keepdim=False).float()
 	# print(pred_labels, 'l')
  	# print(pred_sm, 's')
	if reduction:
		accuracy_ = (pred_labels == gt.float()).sum()/gt.numel()
	else:
		accuracy_ = (pred_labels == gt.float()).sum()
  
	return accuracy_

def my_load_state_dict(model, state_dict, strict=True):
	new_state_dict = model.state_dict()
	for k, v in state_dict.items():
		if k not in new_state_dict:
			if 'module.'+ k in new_state_dict:
				k = 'module.'+ k
			else:
				k = k.replace('module.', '')             

		if (k in new_state_dict) and (v.size() == new_state_dict[k].size()):
			new_state_dict[k] = v

	model.load_state_dict(new_state_dict, strict=strict)


def my_load_state_dict_minimal(model, state_dict, strict=True):
	new_state_dict = model.state_dict()
	for k, v in state_dict.items():
		
		k = k.replace('module.', '')                        
		new_state_dict[k]=v

	model.load_state_dict(new_state_dict, strict=strict)

UNKNOWN_FLOW_THRESH = 1e7
SMALLFLOW = 0.0
LARGEFLOW = 1e8


def inv_gamma(x, gamma=2.2, eps=1e-6):
	return torch.max(x, eps*torch.ones_like(x))**gamma

def inv_tone(x):
	return 0.5 - torch.sin((1/3)*torch.asin(1 - 2 * x))

def fwd_gamma(x, gamma=2.2, eps=1e-6):
	return torch.max(x, eps * torch.ones_like(x))**(1/gamma)

def fwd_tone(x):
	return 3*(x**2) - 2*(x**3)


def apply_noise(image, 
                read_noise=0.01, 
                randomize_noise=False, 
                shot_noise=0.001):
	if randomize_noise:
		sig = read_noise*torch.rand(1)[0] + (0.1 * read_noise)
		shot_f = shot_noise*torch.rand(1)[0] + (0.5 * shot_noise)
	else:
		sig = read_noise
		shot_f = shot_noise
  
	var = (image * shot_f) + sig**2
	sig = torch.sqrt(var)
	noise_tensor = sig * torch.randn_like(image)
	meas = image + noise_tensor

	return meas


def quant(x,bits):
	qmin = 0. # print(x.max())
	qmax = 2. ** bits - 1.
	min_value = x.reshape(x.size(0), -1).min(1)[0].reshape(-1, 1, 1, 1)  # min values for each input
	max_value = x.reshape(x.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)  # max values for each input
	scale_value = (max_value - min_value) / (qmax - qmin)
	scale_value = torch.clamp(scale_value, 1e-4)
	# x = ((x - min_value) / ((max_value - min_value) + 1e-4)) * (qmax - qmin)
	x = (x / (max_value + 1e-5)) * (qmax - qmin)
	x = x.clamp(qmin, qmax)
	y = x.detach() # detach to round and prop gradient through round
	y = y - y.round()
	x = x - y
	x = x / qmax
	return x

def diff_rounding(x):
	y = x.detach() # detach to round and prop gradient through round
	y = y - y.round()
	x = x - y
	return x

def get_wiener_matrix(psf, Gamma=1e-5):
	H = torch.fft.fft2(psf)
	max_H = H.abs().reshape(H.abs().shape[0], H.abs().shape[1], -1).max(2)[0]
	max_H = max_H.unsqueeze(2).unsqueeze(3)
	H = H / (max_H + 1e-6)
	Habsq = H.abs()**2 
	W = H.conj_physical()/(Habsq+Gamma)
	w = (torch.fft.ifft2(W)).real
	return w


class MyParser(argparse.ArgumentParser):
	def error(self, message):
		sys.stderr.write('error: %s\n\n' % message)
		self.print_help()
		sys.exit(2)

	def add(self, *args, **kwargs):
		if kwargs.__contains__('type'):
			kwargs['help'] = "%(type)s: {}".format(kwargs['help'])
		if kwargs.__contains__('default'):
			kwargs['help'] = "{} (default: %(default)s)".format(kwargs['help'])
		super().add_argument(*args,**kwargs)
		

def mprint(s):
	sys.stdout.write(time.strftime("%y-%m-%d %H:%M:%S ") + str(s) + "\n")
	sys.stdout.flush()
	
def eprint(s):
	sys.stderr.write(time.strftime("%y-%m-%d %H:%M:%S ") + str(s) + "\n")
	sys.stderr.flush()
 
def wiener_deconvolution(x, psf, Gamma, eps=1e-6):

    H = torch.fft.fft2(torch.fft.fftshift(psf, (2, 3)))
    max_H = H.abs().reshape(H.abs().shape[0], H.abs().shape[1], -1).max(2)[0]
    max_H = max_H.unsqueeze(2).unsqueeze(3)
    H = H / (max_H + eps)
    Habsq = H.abs()**2 
    W = H.conj_physical()/(Habsq+Gamma)   
    X = torch.fft.fft2((x))
    max_X = X.abs().reshape(X.abs().shape[0], X.abs().shape[1], -1).max(2)[0]
    max_X = max_X.unsqueeze(2).unsqueeze(2)
    X = X / (max_X + eps)
    outf = X * W
    out = (torch.fft.ifft2(outf)).real

    return out
 
def tensor_as_image(x, figx=4, figy=3): # x : [1, 3, H, W] or [3, H, W]
    if x.dim() == 4:
        x = x.squeeze(0)  # remove batch dim
    x = x.detach().cpu().clamp(0, 1)
    x_np = x.permute(1, 2, 0).numpy() # [C, H, W] to [H, W, C]
    plt.figure(figsize=(figx, figy))
    plt.imshow(x_np)
    # plt.axis('off')
    plt.show()
    
def get_bbox(image, box_height, box_width, color=(255, 255, 255), thickness=1):
    h, w = image.shape[:2]
    center_y, center_x = h // 2, w // 2 # center coordinates
    top_left = [center_x - box_width // 2, center_y - box_height // 2]
    bottom_right = [center_x + box_width // 2, center_y + box_height // 2]
    
    def plot_with_box(img, top_left, bottom_right):
        img_with_box = cv2.rectangle(img.copy(), 
                                     tuple(top_left), 
                                     tuple(bottom_right), 
                                     color, 
                                     thickness)
        plt.imshow(img_with_box, cmap='gray')
        plt.show()
    
    plot_with_box(image, top_left, bottom_right) # initial plot
    
    while True:
        print(f"Current Bounding Box Coordinates:")
        print(f"  Top-Left: {top_left}")
        print(f"  Bottom-Right: {bottom_right}")
        print("\nModify Edges:")
        print("  Enter new values or press Enter to keep the current values.")
        print("  Example Input: x1 y1 x2 y2 (Modify Top-Left: x1, y1; Bottom-Right: x2, y2)")
        user_input = input("Enter new coordinates: ").strip()
        
        if user_input == "":
            print("Final bounding box chosen. Exiting.")
            break
        try:
            x1, y1, x2, y2 = map(int, user_input.split()) # parse new coordinates
            top_left = [x1, y1]
            bottom_right = [x2, y2]
            plot_with_box(image, top_left, bottom_right)
        except ValueError:
            print("Invalid input. Please enter four integer values separated by spaces.")
    return {
        "top_left": tuple(top_left),
        "bottom_right": tuple(bottom_right),
        "box_height": bottom_right[1] - top_left[1],
        "box_width": bottom_right[0] - top_left[0]
    }

def plotimg(img, sep=True, cmap='gray'):
    if len(img.shape)==3 and sep:
        f = plt.figure(figsize=(9,3))
        f.add_subplot(131).imshow(img[...,0], cmap=cmap); plt.axis('off')
        f.add_subplot(132).imshow(img[...,1], cmap=cmap); plt.axis('off')
        f.add_subplot(133).imshow(img[...,2], cmap=cmap); plt.axis('off')
    else:
        f = plt.figure(figsize=(5,5))
        f.add_subplot(111).imshow(img, cmap=cmap); plt.axis('off')
        
    plt.tight_layout()
    plt.show()
    
def imagesc(img, verbose=False): # normalize image
    img = np.float32(img)
    mn = np.min(img, axis=(0, 1), keepdims=True)
    mx = np.max(img, axis=(0, 1), keepdims=True)
    img = (img-mn)/(mx-mn)
    if verbose:
        return img, mn, mx
    return img

def packing(IHR,alpha=2):
    _,_,H,W = IHR.shape
    count = 0
    CH = IHR.shape[1]
    ILR = torch.empty(IHR.shape[0],
                      int(CH*(alpha**2)),
                      int(H/alpha),
                      int(W/alpha),
                      device=IHR.device)
    for row in range(alpha):
        for col in range(alpha):
            ILR[:,count:count+CH,::] = IHR[:,:,row : H : alpha, col : W : alpha]
            count = count + CH
    return ILR

def unpacking(ILR,alpha=2):
    _,_,H,W = ILR.shape
    H = int(H*alpha)
    W = int(W*alpha)
    CH = int(ILR.shape[1] / (alpha**2))
    count = 0
    IHR = torch.empty(ILR.shape[0],
                      CH,
                      H,
                      W,
                      device=ILR.device)
    for row in range(alpha):
        for col in range(alpha):
            IHR[:,:,row : H : alpha, col : W : alpha] = ILR[:,count:count+CH,:, :]
            count = count + CH
    return IHR
    

def visualize_random_faces(cropped_faces, num_images=16, title=None):
    all_images = torch.cat(cropped_faces, dim=0)
    print(f"Total images: {all_images.shape[0]}")
    print(f"Type: {type(all_images)} | Shape: {all_images.shape}")

    sampled_indices = random.sample(range(all_images.shape[0]), 
                                    min(num_images, all_images.shape[0]))

    fig, axes = plt.subplots(1, len(sampled_indices), figsize=(4 * len(sampled_indices), 4))
    if len(sampled_indices) == 1:
        axes = [axes]

    for ax, idx in zip(axes, sampled_indices):
        img = all_images[idx].clamp(0, 1).cpu().permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.axis('off')
        if title:
            ax.set_title(f"{title} {idx}")
        else:
            ax.set_title(f"Image {idx}")

    plt.tight_layout()
    plt.show()


def visualize_face_pairs(meas_faces, webcam_faces, num_pairs=8):
    assert len(meas_faces) == len(webcam_faces)

    indices = np.random.choice(len(meas_faces), min(num_pairs, len(meas_faces)), replace=False)
    fig, axes = plt.subplots(len(indices), 2, figsize=(5, 2 * len(indices)))

    if len(indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, idx in enumerate(indices):
        meas_img = meas_faces[idx].clamp(0, 1).permute(1, 2, 0).numpy()
        web_img = webcam_faces[idx].clamp(0, 1).permute(1, 2, 0).numpy()

        axes[i][0].imshow(meas_img)
        axes[i][0].axis('off')
        axes[i][0].set_title("Meas")

        axes[i][1].imshow(web_img)
        axes[i][1].axis('off')
        axes[i][1].set_title("Webcam")

    plt.tight_layout()
    plt.show()

    
# def visualize_random_faces(cropped_faces, num_images=8):
#     all_images = torch.cat(cropped_faces, dim=0)
#     print(f"Total images: {all_images.shape[0]}")
#     print(f"Type: {type(all_images)} | Shape: {all_images.shape}")
    
#     sampled_indices = random.sample(range(all_images.shape[0]), 
#                                     min(num_images, 
#                                         all_images.shape[0]))
    
#     fig, axes = plt.subplots(1, 
#                              len(sampled_indices), 
#                              figsize=(4 * len(sampled_indices), 4))
#     if len(sampled_indices) == 1:
#         axes = [axes]

#     for ax, idx in zip(axes, sampled_indices):
#         img = all_images[idx].clamp(0, 1).cpu().permute(1, 2, 0).numpy()
#         ax.imshow(img)
#         ax.axis('off')
#         ax.set_title(f"Image {idx}")

#     plt.tight_layout()
#     plt.show()
    
def tpr_fpr(pkl_path, target_fprs=[0.0005, 0.001, 0.002, 0.005, 0.01, 0.05]):
    with open(pkl_path, 'rb') as f:
        metrics = pickle.load(f)

    fpr = np.array(metrics['fpr'])
    tpr = np.array(metrics['tpr'])

    print(f"{'Target FPR':<12} {'Matched FPR':<14} {'TPR':<10}")
    for target_fpr in target_fprs:
        idx = np.argmin(np.abs(fpr - target_fpr))
        matched_fpr = fpr[idx]
        matched_tpr = tpr[idx]
        print(f"{target_fpr:<12.4f} {matched_fpr:<14.4f} {matched_tpr:<10.4f}")


#####   LFW helper code from FaceNet: https://github.com/davidsandberg/facenet

# MIT License
# 
# Copyright (c) 2016 David Sandberg
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


def get_paths(lfw_dir, pairs, file_ext):
    num_skipped_pairs = 0
    path_list = []
    issame_list = []
    
    for pair in pairs:
        if len(pair) == 3:
            path0 = os.path.join(lfw_dir, pair[0], pair[0] + '_' + '%04d' % int(pair[1]) + '.' + file_ext)
            path1 = os.path.join(lfw_dir, pair[0], pair[0] + '_' + '%04d' % int(pair[2]) + '.' + file_ext)
            issame = True
            
        elif len(pair) == 4:
            path0 = os.path.join(lfw_dir, pair[0], pair[0] + '_' + '%04d' % int(pair[1]) + '.' + file_ext)
            path1 = os.path.join(lfw_dir, pair[2], pair[2] + '_' + '%04d' % int(pair[3]) + '.' + file_ext)
            issame = False
            # print('pairl',pair)
            # print((path0,path1))
            
        if os.path.exists(path0) and os.path.exists(path1):  # Only add the pair if both paths exist
            path_list += (path0, path1)
            issame_list.append(issame)
            
        else:
            num_skipped_pairs += 1
            # print(path0)
            # print(path1)
            
    if num_skipped_pairs > 0:
        print('Skipped %d image pairs' % num_skipped_pairs)
    
    return path_list, issame_list


def read_pairs(pairs_filename, lfw_flag=True):
    pairs = []
    
    with open(pairs_filename, 'r') as f:
        if lfw_flag:
            for line in f.readlines()[1:]:
                pair = line.strip().split()
                pairs.append(pair)
                
        else:
            for line in f.readlines():
                pair = line.strip().split()
                pairs.append(pair) 
    # print(pairs[0])     
    # return np.array(pairs)
    # print(len(pairs)) # 500
    # print(pairs[0]) # [Abdullah_Gul, 13, 14]
    return pairs

#############################
##### IJB-A Helper Code #####
#############################
def get_ijba_1_1_metadata(protocol_file):
    metadata  = {}
    template_id = []
    subject_id = []
    img_filename = []
    media_id = []
    sighting_id = []

    with open(protocol_file, 'r') as f:
        for line in f.readlines()[1:]:
            line_fields = line.strip().split(',')            
            template_id.append(int(line_fields[0]))
            subject_id.append(int(line_fields[1]))
            img_filename.append(line_fields[2])
            media_id.append(int(line_fields[3]))
            sighting_id.append(int(line_fields[4]))

    metadata['template_id'] = np.array(template_id)
    metadata['subject_id'] = np.array(subject_id)
    metadata['img_filename'] = np.array(img_filename)
    metadata['media_id'] = np.array(media_id)
    metadata['sighting_id'] = np.array(sighting_id)
    return metadata


def read_ijba_pairs(pairs_filename):
    pairs = []
    with open(pairs_filename, 'r') as f:
        for line in f.readlines():
            pair = line.strip().split(',')
            pairs.append(pair)      
    return np.array(pairs).astype(np.int)