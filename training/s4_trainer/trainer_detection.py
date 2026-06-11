import torch
import torch.distributed as dist
import torch.nn.functional as F
from tqdm import tqdm

from utils import *
import pytorch_ssim as pytorch_ssim

import torchvision
from torchvision.utils import draw_bounding_boxes

def validate(fwdsep, pe, vig, vgg, val_loader, device, opt):
	k = 0
	tloss = 0
	# print(len(val_loader)) # Number of batches = 13
	maxIter = min(len(val_loader), opt.val_epoch_iters)
	# print(maxIter)
	fwdsep.eval()
	# pe.eval()
	pe.train()

	print("Iterate over validation data")
	with torch.no_grad():
		for val_data in val_loader:
			X_val1 = val_data[0]
			X_val2 = val_data[2]
			Y_val = val_data[1]

			X_val1 = list(image.to(device)[None,::] for image in X_val1)           
			X_val1 = torch.cat(X_val1)

			X_val2 = list(image.to(device)[None,::] for image in X_val2)           
			X_val2 = torch.cat(X_val2)
			
			Y_val = [{k: v.to(device) for k, v in t.items()} for t in Y_val]

			# Debugging
			# print("Y_val length/type:", len(Y_val), type(Y_val))
			# print("Y_val[0] length/type:", len(Y_val[0]), type(Y_val[0]))
			# print("Y_val[0] keys:", Y_val[0].keys())
			# print(Y_val[0]['boxes'])
			# print(Y_val[0]['labels'])
			# print("================================================")
			# print(Y_val[1]['boxes'])
			# print(Y_val[1]['labels'])
			# print("================================================")
			# print(Y_val)
			# sys.exit()

			if (torch.sum(torch.isnan(X_val1)) != 0):
				mprint('A Nan in the dataset encountered; skipping it!')
				continue

			batchsize = X_val1.shape[0]
			
			# X_val, Y_val = batchGenerator(1, arr[i], h, phase_mask_fwd,device,pathstr)
			X_val1, X_val2 = X_val1.to(device), X_val2.to(device)
			if opt.binning:
				X_val2 = F.interpolate(X_val2, 
									scale_factor=1/opt.bin_factor,
									mode = 'bilinear')
			
			if opt.applyvignette:
				X_val1 = vig.forward((X_val1))

			meas_sim_val1 = fwdsep(X_val1) # torch.Size([4, 3, 1500, 2000])

			# Debugging
			# print("meas_sim_val1 type/length:", type(meas_sim_val1), meas_sim_val1.shape)
			# sys.exit()

			val_pred, val_dict = pe(meas_sim_val1, center=None, target=Y_val, gc=None)
			# val_pred, val_dict = pe(meas_sim_val1, None)

			# Debugging
			# print("val_dict type/length:", type(val_dict), len(val_dict))
			# sys.exit()

			# Debugging
			# print(f"val_dict shape, type: {len(val_dict)}, {type(val_dict)}")
			# for key, tensor in val_dict[0].items():
			# 	print(f"{key}: {tensor.shape}")
			# sys.exit()

			# vdetect_loss = sum(losses for losses in val_dict[0].values())
			vdetect_loss = sum(losses for losses in val_dict.values())

			# Debugging
			# print("val_dict:", val_dict)
			# print("vdetect_loss type: ", type(vdetect_loss))
			# print("vdetect_loss: ", vdetect_loss)
			# sys.exit()
			
			if opt.wtp > 0:
				if opt.percept_loss == 'VGG':
					if not opt.useRGB:
						valfeatures_y = vgg(torch.cat((X_val2, X_val2, X_val2), 1))
						valfeatures_x = vgg(torch.cat((val_pred, val_pred, val_pred),1))
					else:
						valfeatures_y = vgg(X_val2)
						valfeatures_x = vgg(val_pred)
					vpc_loss = (opt.wtp * (F.mse_loss(valfeatures_y.relu4_3, valfeatures_x.relu4_3) + \
						F.mse_loss(valfeatures_y.relu2_2, valfeatures_x.relu2_2)))
					# print(vpc_loss)
				elif opt.percept_loss == 'LPIPS':
					# vgt = X_val2
					# vgt = 2*(X_val2 - 0.5)
					# vgtlp = 1*vgt #- 1
					# vpredlp = 1*val_pred  - 1
					vpc_loss = opt.wtp*vgg(val_pred, X_val2).mean()	

				elif opt.percept_loss == 'Contextual':
					vpc_loss = opt.wtp*vgg(val_pred, X_val2)		

			else:
				vpc_loss = 0

			if opt.wtssim > 0.:
				vssim_loss = opt.wtssim * (1.-pytorch_ssim.ssim(val_pred, X_val2))
			else:
				vssim_loss = 0.
			
			# vall1_loss = opt.wtmse * hardmine_l2(val_pred, X_val2)
			if opt.wtmse>0:
				
				vall1_loss = opt.wtmse * F.l1_loss(val_pred, X_val2) 
				# F.mse_loss(val_pred, X_val2)
			else:
				vall1_loss = 0.
				
			tloss += (vall1_loss + vpc_loss + vssim_loss + vdetect_loss)

			k += 1
			if k ==  maxIter:
				break

		tloss = tloss / maxIter
  
	val_pred_bb = []

	# for ii in range(val_pred.shape[0]):
	# 	gt_bb = Y_val[ii]["boxes"].int()
	# 	pred_bb_fl = val_dict[ii]["boxes"]
	# 	pred_sc_fl = val_dict[ii]["scores"]
	# 	idx_nms = torchvision.ops.nms(boxes=pred_bb_fl, scores=pred_sc_fl,iou_threshold=opt.iou_thresh)
	# 	pred_bb = pred_bb_fl[pred_sc_fl>0.9,:]
	# 	# pred_bb = val_dict[ii]["boxes"].int()
	# 	temp_im = ((X_val2[ii,::].detach())*255.0).type(torch.uint8)
	# 	temp_im = draw_bounding_boxes(temp_im, boxes=gt_bb,
	# 						colors="red",
	# 						width=4, font_size=30)
		
	# 	temp_im = draw_bounding_boxes(temp_im, boxes=pred_bb,
	# 						colors="green",
	# 						width=4, font_size=30)
					
	# 	val_pred_bb.append(temp_im[None,::]) 

	# val_pred_bb = torch.cat(val_pred_bb)
	return tloss, val_pred_bb


def train_one_cycle(e, fwdsep, pe, 
					vig, vgg, 
					optim_fwd, optim_pe,
					train_loader, val_loader, 
					vla_fwd, savedir, 
					train_error, val_error, 
					opt, device, ss, 
					pe_lr_scheduler,
					fwd_lr_scheduler,  
					writer):

	iter = 0 # Initialize iteration count

	# Make sure the training loop doesn't exceed the number of batches
	maxIter = min(len(train_loader) - 1, opt.epoch_iters)
	scheduler_epochs_inv = e # Set outer epoch number
	# len_loader = len(train_loader)
	# maxIter = int(len_loader * (opt.last_batchsize/opt.batchSize)) - 1
	
	# Total iterations = outer epoch * inner iteration
	finishedIter = scheduler_epochs_inv * maxIter

	if opt.distributed:
		rank = dist.get_rank()
	else:
		rank = 0

	if rank  == 0:
		mprint('Epoch:' + str(e))

	vloss, val_op = validate(fwdsep, pe, vig, vgg, val_loader, device, opt)
	
	if opt.distributed:
		# Send avg loss to gpu 0
		dist.reduce(vloss, 0, op=dist.ReduceOp.AVG, async_op=False)

	val_error.append(vloss)

	if rank == 0:
		writer.add_scalar("ValError", vloss, e)
		mprint('Val Loss:' + str(vloss))

	print("Iterate over training data")
 
	for train_data in tqdm(train_loader, 
							disable=((rank != 0) and opt.log_file),
							total=maxIter):

		X_train1 = train_data[0]
		X_train2 = train_data[2]
		Y_train = train_data[1]
		
		X_train1 = list(image.to(device)[None,::] for image in X_train1)           
		X_train1 = torch.cat(X_train1)

		X_train2 = list(image.to(device)[None,::] for image in X_train2)           
		X_train2 = torch.cat(X_train2)
		
		if (torch.sum(torch.isnan(X_train1)) != 0):
			mprint('A NaN in the dataset encountered, skipping it!')
			continue

		X_train1, X_train2 = X_train1.to(device), X_train2.to(device) 
		Y_train = [{k: v.to(device) for k, v in t.items()} for t in Y_train]

		pe.train() # Recon + Detect
		fwdsep.train() # SimulateFromReal

		optim_pe.zero_grad()
		optim_fwd.zero_grad()

		if opt.applyvignette: # Defaults to False
			X_train1 = vig.forward((X_train1))
		
		meas_sim_train1 = fwdsep(X_train1) # Simulate data
		train_pred, train_dict = pe(meas_sim_train1, center=None, target=Y_train)

		# Loss from Model
		detect_loss = sum(losses for losses in train_dict.values())

		# Reconstructed image
		try:
			interm = pe.module.interm
		except AttributeError:
			interm = pe.interm

		if (torch.sum(torch.isnan(train_pred)) != 0):
			mprint('pred has nan')
			import pdb; pdb.set_trace() # Python debugger

		trainl1_loss = 0.
		
		###### Mean Absolute Error (MAE)
		if opt.wtmse > 0:
			# trainl1_loss = opt.wtmse * F.mse_loss(train_pred, X_train2)
			trainl1_loss = opt.wtmse * F.l1_loss(train_pred, X_train2)
		
		##### Learned Perceptual Image Patch Similarity (LPIPS)
		if opt.wtp > 0:
			if opt.percept_loss == 'VGG':
				if not opt.useRGB:
					features_y = vgg(torch.cat((X_train2, X_train2, X_train2),1))
					features_x = vgg(torch.cat((train_pred, train_pred, train_pred),1))
				else:
					features_y = vgg(X_train2)
					features_x = vgg(train_pred)
				pc_loss = (opt.wtp * (F.mse_loss(features_y.relu4_3, features_x.relu4_3) + \
					F.mse_loss(features_y.relu2_2, features_x.relu2_2)))
    
			elif opt.percept_loss == 'LPIPS': # Defaults to True.
				# gt = 2 * (X_train2 - 0.5)
				# gt = X_train2
				# gtlp = 2 * gt - 1
				# predlp = 2 * train_pred - 1
				pc_loss = opt.wtp * (vgg(train_pred, X_train2).mean())
    
			elif opt.percept_loss == 'Contextual':
				pc_loss = opt.wtp * vgg(train_pred, X_train2)
		else:
			pc_loss = 0.
		
		##### Structural Similarity Index (SSIM)
		if opt.wtssim > 0.:
			# Convert similarity to dissimilarity score
			ssim_loss = opt.wtssim * (1. - pytorch_ssim.ssim(train_pred, X_train2))
		else:
			ssim_loss = 0.

		loss = (detect_loss + trainl1_loss + pc_loss + ssim_loss)

		if torch.isnan(loss):
			mprint('loss has nan')
			import pdb; pdb.set_trace()

		# Back Propagation
		loss.backward()
		# freeze_mask defaults to True
		if not opt.freeze_mask: # Defaults to False
			optim_fwd.step()

		optim_pe.step()

		if opt.distributed:
			torch.distributed.reduce(loss, 0, op=dist.ReduceOp.AVG, async_op=False)
			
		train_error.append(loss.item())

		pe_lr_scheduler.step(scheduler_epochs_inv + iter / maxIter)
		fwd_lr_scheduler.step(scheduler_epochs_inv + iter / maxIter)
		
		ss.flush()

		"""
		Images are added to TensorBoard for monitoring and 
		visualization during training. This helps in tracking 
		the progress and understanding how the model's predictions
		are evolving.
		"""
		if (rank == 0):
			if iter % opt.log_interval == 0:
				pe_lr = optim_pe.param_groups[0]["lr"]
				fwd_lr = optim_fwd.param_groups[0]["lr"]
    
				# Log learning rates
				writer.add_scalar("lr/PE", pe_lr, finishedIter + iter)
				writer.add_scalar("lr/Fwd", fwd_lr, finishedIter + iter)
    
				# Log loss metrics
				writer.add_scalar("Train/TrainError", loss.item(), finishedIter + iter)
				writer.add_scalar("Train/TrainDetError", detect_loss, finishedIter + iter)
				writer.add_scalar("Train/TrainDataError", trainl1_loss, finishedIter + iter)
				writer.add_scalar("Train/TrainSSIMError", ssim_loss, finishedIter + iter)
				
				n = opt.batchSize
				for eb in range(n):
					# source_vis = torch.zeros_like(meas_sim_train1[eb,:,:,:])

					# Save Simulated Measurement
					source_vis = meas_sim_train1[eb,:,:,:]
					# source_vis = (source_vis)/(source_vis.max())
					source_vis = source_vis / (source_vis.max() + 1e-6)
					writer.add_image(f"Source/Train_{eb+1}",
									source_vis.cpu().detach(),
									finishedIter + iter)
					
					# scene_vis = torch.zeros_like(X_train2[eb,:,:,:])

					# Save Ground Truth Scene
					scene_vis = X_train2[eb,:,:,:]
					scene_vis = (scene_vis - scene_vis.min())/(scene_vis.max() - scene_vis.min())
					writer.add_image(f"Scene/Train_{eb+1}",
									scene_vis.cpu().detach(),
									finishedIter + iter)


					# Save Deconvolved Image
					scene_vis = interm[eb,:,:,:]
					scene_vis = (scene_vis - scene_vis.min())/(scene_vis.max() - scene_vis.min())
					writer.add_image(f"Deconvolved/Train_{eb+1}",
									scene_vis.cpu().detach(),
									finishedIter + iter)
     
		iter += 1
		
		if iter == maxIter:
			break

	return train_error, val_error, vla_fwd

# import torch
# # import scipy.io as sio
# # import numpy as np
# # from skimage.color import rgb2gray
# # import skimage.io
# # import random
# # import torch.nn as nn
# import torch.distributed as dist
# import torch.nn.functional as F
# # from skimage.transform import resize as rsz
# # import torch.optim as optim
# # import os
# from tqdm import tqdm

# # try:
# # 	from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
# # except ImportError:
# # 	from lr_scheduler import CosineAnnealingWarmRestarts

# # try:
# # 	from torch.optim.adamw import AdamW
# # except ImportError:
# # 	from adamw import AdamW

# from utils import *
# # from torch import autograd
# # from torch.utils.data import Subset
# # from ddp_progress_utils import *
# # from pytorch_msssim import ssim
# # from torch.autograd import Variable
# # from matplotlib import cm
# import pytorch_ssim as pytorch_ssim
# # from torchvision.utils import draw_bounding_boxes

# def validate(fwdsep, pe, vig, vgg, val_loader, device, opt):
# 	k = 0
# 	tloss = 0
# 	# print(len(val_loader)) # Number of batches = 13
# 	maxIter = min(len(val_loader), opt.val_epoch_iters)
# 	# print(maxIter)
# 	fwdsep.eval()
# 	# pe.eval()
# 	pe.train()

# 	# print("Iterate over validation data")
# 	with torch.no_grad():
# 		for val_data in val_loader:
# 			X_val1 = val_data[0].to(device)
# 			X_val2 = val_data[3].to(device)

# 			val_bbox = val_data[1]
# 			val_gtlab = val_data[2].to(device)

# 			X_val2 = list(image.to(device)[None,::] for image in X_val2)           
# 			X_val2 = torch.cat(X_val2)
			
# 			Y_val = [{k: v.to(device) for k, v in t.items()} for t in Y_val]

# 			# Debugging
# 			# print("Y_val length/type:", len(Y_val), type(Y_val))
# 			# print("Y_val[0] length/type:", len(Y_val[0]), type(Y_val[0]))
# 			# print("Y_val[0] keys:", Y_val[0].keys())
# 			# print(Y_val[0]['boxes'])
# 			# print(Y_val[0]['labels'])
# 			# print("================================================")
# 			# print(Y_val[1]['boxes'])
# 			# print(Y_val[1]['labels'])
# 			# print("================================================")
# 			# print(Y_val)
# 			# sys.exit()

# 			if (torch.sum(torch.isnan(X_val1)) != 0):
# 				# mprint('A Nan in the dataset encountered; skipping it!')
# 				print('A Nan in the dataset encountered; skipping it!')
# 				continue

# 			batchsize = X_val1.shape[0]
			
# 			# X_val, Y_val = batchGenerator(1, arr[i], h, phase_mask_fwd,device,pathstr)
# 			X_val1, X_val2 = X_val1.to(device), X_val2.to(device)
# 			if opt.binning:
# 				X_val2 = F.interpolate(X_val2, 
# 													 		 scale_factor=1/opt.bin_factor,
# 														   mode = 'bilinear')
			
# 			if opt.applyvignette:
# 				X_val1 = vig.forward((X_val1))

# 			meas_sim_val1 = fwdsep(X_val1) # torch.Size([4, 3, 1500, 2000])

# 			# Debugging
# 			# print("meas_sim_val1 type/length:", type(meas_sim_val1), meas_sim_val1.shape)
# 			# sys.exit()

# 			val_pred, val_dict = pe(meas_sim_val1, center=None, target=Y_val, gc=None)
# 			# val_pred, val_dict = pe(meas_sim_val1, None)

# 			# Debugging
# 			# print("val_dict type/length:", type(val_dict), len(val_dict))
# 			# sys.exit()

# 			# Debugging
# 			# print(f"val_dict shape, type: {len(val_dict)}, {type(val_dict)}")
# 			# for key, tensor in val_dict[0].items():
# 			# 	print(f"{key}: {tensor.shape}")
# 			# sys.exit()

# 			# vdetect_loss = sum(losses for losses in val_dict[0].values())
# 			vdetect_loss = sum(losses for losses in val_dict.values())

# 			# Debugging
# 			# print("val_dict:", val_dict)
# 			# print("vdetect_loss type: ", type(vdetect_loss))
# 			# print("vdetect_loss: ", vdetect_loss)
# 			# sys.exit()
			
# 			if opt.wtp > 0:
# 				if opt.percept_loss == 'VGG':
# 					if not opt.useRGB:
# 						valfeatures_y = vgg(torch.cat((X_val2, X_val2, X_val2), 1))
# 						valfeatures_x = vgg(torch.cat((val_pred, val_pred, val_pred),1))
# 					else:
# 						valfeatures_y = vgg(X_val2)
# 						valfeatures_x = vgg(val_pred)
# 					vpc_loss = (opt.wtp * (F.mse_loss(valfeatures_y.relu4_3, valfeatures_x.relu4_3) + \
# 						F.mse_loss(valfeatures_y.relu2_2, valfeatures_x.relu2_2)))
# 					# print(vpc_loss)
# 				elif opt.percept_loss == 'LPIPS':
# 					# vgt = X_val2
# 					# vgt = 2*(X_val2 - 0.5)
# 					# vgtlp = 1*vgt #- 1
# 					# vpredlp = 1*val_pred  - 1
# 					vpc_loss = opt.wtp*vgg(val_pred, X_val2).mean()	

# 				elif opt.percept_loss == 'Contextual':
# 					vpc_loss = opt.wtp*vgg(val_pred, X_val2)		

# 			else:
# 				vpc_loss = 0

# 			if opt.wtssim > 0.:
# 				vssim_loss = opt.wtssim * (1.-pytorch_ssim.ssim(val_pred, X_val2))
# 			else:
# 				vssim_loss = 0.
			
# 			# vall1_loss = opt.wtmse * hardmine_l2(val_pred, X_val2)
# 			if opt.wtmse>0:
				
# 				vall1_loss = opt.wtmse * F.l1_loss(val_pred, X_val2) 
# 				# F.mse_loss(val_pred, X_val2)
# 			else:
# 				vall1_loss = 0.
				
# 			tloss += (vall1_loss + vpc_loss + vssim_loss + vdetect_loss)

# 			k += 1
# 			if k ==  maxIter:
# 				break

# 		tloss = tloss / maxIter
# 		taccu = taccu / maxIter
# 	val_pred_bb = []

# 	# for ii in range(val_pred.shape[0]):
# 	# 	gt_bb = Y_val[ii]["boxes"].int()
# 	# 	pred_bb_fl = val_dict[ii]["boxes"]
# 	# 	pred_sc_fl = val_dict[ii]["scores"]
# 	# 	idx_nms = torchvision.ops.nms(boxes=pred_bb_fl, scores=pred_sc_fl,iou_threshold=opt.iou_thresh)
# 	# 	pred_bb = pred_bb_fl[pred_sc_fl>0.9,:]
# 	# 	# pred_bb = val_dict[ii]["boxes"].int()
# 	# 	temp_im = ((X_val2[ii,::].detach())*255.0).type(torch.uint8)
# 	# 	temp_im = draw_bounding_boxes(temp_im, boxes=gt_bb,
# 	# 						colors="red",
# 	# 						width=4, font_size=30)
		
# 	# 	temp_im = draw_bounding_boxes(temp_im, boxes=pred_bb,
# 	# 						colors="green",
# 	# 						width=4, font_size=30)
					
# 	# 	val_pred_bb.append(temp_im[None,::]) 

# 	# val_pred_bb = torch.cat(val_pred_bb)
# 	return taccu, val_pred_bb


# def train_one_cycle(e, 
# 					fwdsep, 
# 					pe, 
# 					vig, 
# 					vgg, 
# 					optim_fwd, 
# 					optim_pe,
# 					train_loader, 
# 					val_loader, 
# 					vla_fwd, 
# 					savedir, 
# 					train_error, 
# 					val_error, 
# 					opt, 
# 					device, 
# 					ss, 
# 					pe_lr_scheduler,
# 					fwd_lr_scheduler,  
# 					writer):

# 	iter = 0 # Initialize iteration count

# 	# Make sure the training loop doesn't exceed the number of batches
# 	mprint(f'Number of Total Training Batches: {len(train_loader)} | Epoch Ceiling: {opt.epoch_iters}')
# 	maxIter = min(len(train_loader) - 1, opt.epoch_iters)
# 	mprint(f"Final Number of Iterations: {maxIter}")

# 	scheduler_epochs_inv = e # Set outer epoch number. Defaults to 0.
# 	# len_loader = len(train_loader)
# 	# maxIter = int(len_loader * (opt.last_batchsize/opt.batchSize)) - 1
	
# 	# Total iterations = outer epoch * inner iteration
# 	finishedIter = scheduler_epochs_inv * maxIter

# 	if opt.distributed:
# 		rank = dist.get_rank()
# 	else:
# 		rank = 0

# 	if rank  == 0:
# 		mprint('Epoch:' + str(e))

# 	# TODO: Why validate first?
# 	vloss, val_op = validate(fwdsep, pe, vig, vgg, val_loader, device, opt)
	
# 	if opt.distributed:
# 		# Send avg loss to gpu 0
# 		dist.reduce(vloss, 0, op=dist.ReduceOp.AVG, async_op=False)

# 	val_error.append(vloss)

# 	if rank == 0:
# 		writer.add_scalar("ValError", vloss, e)
# 		mprint('Val Loss:' + str(vloss))


# 	# print("Iterate over training data")
# 	for train_data in tqdm(train_loader, 
# 						disable=((rank != 0) and opt.log_file),
# 						total=maxIter):

# 		X_train1 = train_data[0] # Input image
# 		X_train2 = train_data[2] # Ground truth (target)
# 		Y_train = train_data[1] # Labels: Bounding Box
		
# 		# Create a batch using each image in train_loader batch
# 		X_train1 = list(image.to(device)[None,::] for image in X_train1)           
# 		X_train1 = torch.cat(X_train1)

# 		X_train2 = list(image.to(device)[None,::] for image in X_train2)           
# 		X_train2 = torch.cat(X_train2)
		
# 		# Skip entire batch if NaN
# 		if (torch.sum(torch.isnan(X_train1)) != 0):
# 			mprint('A NaN in the dataset encountered, skipping it!')
# 			continue

# 		# Load to device
# 		X_train1, X_train2 = X_train1.to(device), X_train2.to(device) 
# 		Y_train = [{k: v.to(device) for k, v in t.items()} for t in Y_train]

# 		# Set model to train mode
# 		pe.train() # FlatRCNN, FlatRetina (reconstruction, detection)
# 		fwdsep.train() # SimulateFromReal

# 		# Set optimization
# 		optim_pe.zero_grad()
# 		optim_fwd.zero_grad()

# 		if opt.applyvignette: # Defaults to False
# 			X_train1 = vig.forward((X_train1))
		
# 		# Forward model
# 		meas_sim_train1 = fwdsep(X_train1) # Simulate data
# 		train_pred, train_dict = pe(meas_sim_train1, # Input image
# 									center=None,
# 									target=Y_train) # Target image

# 		# Detection Loss
# 		detect_loss = sum(losses for losses in train_dict.values())

# 		# Reconstructed image
# 		try:
# 			interm = pe.module.interm
# 		except AttributeError:
# 			interm = pe.interm

# 		# Sanity check for reconstructed images
# 		if (torch.sum(torch.isnan(train_pred)) != 0):
# 			mprint('pred has nan')
# 			import pdb; pdb.set_trace() # Python debugger

# 		# trainl1_loss = 0.

# 		# Define reconstruction loss functions
# 		mse_loss = 0.
# 		pc_loss = 0.
# 		ssim_loss = 0.
		
# 		### Mean Absolute Error (MAE) for reconstructed image and original
# 		if opt.wtmse > 0: # Defaults to True
# 			# trainl1_loss = opt.wtmse * F.mse_loss(train_pred, X_train2)
# 			# trainl1_loss = opt.wtmse * F.l1_loss(train_pred, X_train2)
# 			mse_loss = opt.wtmse * F.l1_loss(train_pred, X_train2)
		
# 		### LPIPS
# 		if opt.wtp > 0:
# 			if opt.percept_loss == 'VGG':
# 				if not opt.useRGB:
# 					features_y = vgg(torch.cat((X_train2, X_train2, X_train2),1))
# 					features_x = vgg(torch.cat((train_pred, train_pred, train_pred),1))
# 				else:
# 					features_y = vgg(X_train2)
# 					features_x = vgg(train_pred)
# 				pc_loss = (opt.wtp * (F.mse_loss(features_y.relu4_3, features_x.relu4_3) + \
# 					F.mse_loss(features_y.relu2_2, features_x.relu2_2)))
# 			elif opt.percept_loss == 'LPIPS': # Defaults to True.
# 				# gt = 2 * (X_train2 - 0.5)
# 				# gt = X_train2
# 				# gtlp = 2 * gt - 1
# 				# predlp = 2 * train_pred - 1
# 				pc_loss = opt.wtp * (vgg(train_pred, X_train2).mean())
# 			elif opt.percept_loss == 'Contextual':
# 				pc_loss = opt.wtp * vgg(train_pred, X_train2)
		
# 		### Structural Similarity Index (SSIM)
# 		if opt.wtssim > 0.:
# 			# Convert similarity to dissimilarity score
# 			ssim_loss = opt.wtssim * (1. - pytorch_ssim.ssim(train_pred, X_train2))

# 		# loss = (detect_loss + trainl1_loss + pc_loss + ssim_loss)
# 		loss = (detect_loss + mse_loss + pc_loss + ssim_loss)

# 		if torch.isnan(loss):
# 			mprint('loss has nan')
# 			import pdb; pdb.set_trace()

# 		# Back Propagation
# 		loss.backward()

# 		if not opt.freeze_mask: # Defaults to False
# 			optim_fwd.step() # Update simulation model

# 		# Update FlatRCNN
# 		optim_pe.step()

# 		if opt.distributed:
# 			torch.distributed.reduce(loss, 0, op=dist.ReduceOp.AVG, async_op=False)
			
# 		train_error.append(loss.item())

# 		# Update scheduler
# 		pe_lr_scheduler.step(scheduler_epochs_inv + iter / maxIter)
# 		fwd_lr_scheduler.step(scheduler_epochs_inv + iter / maxIter)
		
# 		ss.flush()

# 		# Images are added to TensorBoard for monitoring and visualization during training.
# 		if (rank == 0):
# 			if iter % opt.log_interval == 0:
# 				pe_lr = optim_pe.param_groups[0]["lr"]
# 				fwd_lr = optim_fwd.param_groups[0]["lr"]
# 				writer.add_scalar("lr/PE", pe_lr, finishedIter + iter)
# 				writer.add_scalar("lr/Fwd", fwd_lr, finishedIter + iter)
# 				writer.add_scalar("Train/TrainError", 
# 									loss.item(), 
# 									finishedIter + iter)
# 				# TODO: Where is `recog_loss`
# 				writer.add_scalar("Train/TrainRecogError", 
# 									recog_loss, 
# 									finishedIter + iter)
# 				writer.add_scalar("Train/TrainDataError", 
# 									trainl1_loss, 
# 									finishedIter + iter)
# 				writer.add_scalar("Train/TrainSSIMError", 
# 									ssim_loss, 
# 									finishedIter + iter)
				
# 				n = opt.batchSize
# 				for eb in range(n):
# 					# source_vis = torch.zeros_like(meas_sim_train1[eb,:,:,:])

# 					# Normalize pixel values
# 					source_vis = meas_sim_train1[eb,:,:,:]
# 					source_vis = (source_vis)/(source_vis.max())

# 					# Add image to tensor board
# 					writer.add_image(f"Source/Train_{eb+1}",
# 									source_vis.cpu().detach(),
# 									finishedIter + iter)
					
# 					# scene_vis = torch.zeros_like(X_train2[eb,:,:,:])
# 					scene_vis = X_train2[eb,:,:,:]
# 					scene_vis = (scene_vis - scene_vis.min())/(scene_vis.max() - scene_vis.min())
# 					writer.add_image(f"Scene/Train_{eb+1}",
# 									scene_vis.cpu().detach(),
# 									finishedIter + iter)


# 					# scene_vis = torch.zeros_like(X_train1[eb,:,:,:])
# 					scene_vis = interm[eb,:,:,:]
					
# 					# mprint(interm.shape)
# 					scene_vis = (scene_vis - scene_vis.min())/(scene_vis.max() - scene_vis.min())
# 					writer.add_image(f"Deconvolved/Train_{eb+1}",
# 									scene_vis.cpu().detach(),
# 									finishedIter + iter)

# 					# scene_vis = torch.zeros_like(X_train1[eb,:,:,:])

# 				# writer.add_images(
# 				# 	f"FinalEstimate/Val",
# 				# 	val_op.cpu().detach(),
# 				# 	e)

# 		iter += 1
		
# 		if iter == maxIter:
# 			break

# 	return train_error, val_error, vla_fwd
