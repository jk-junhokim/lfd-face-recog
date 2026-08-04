import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
import torch.optim as optim
import os, sys
from tqdm import tqdm

from utils import *
from ddp_progress_utils import *
import pytorch_ssim as pytorch_ssim

# try:
# 	from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
# except ImportError:
# 	from lr_scheduler import CosineAnnealingWarmRestarts
# try:
# 	from torch.optim.adamw import AdamW
# except ImportError:
# 	from adamw import AdamW
# from torch import autograd
# from torch.utils.data import Subset
# from pytorch_msssim import ssim
# from torch.autograd import Variable
# from matplotlib import cm
# from torchvision.utils import draw_bounding_boxes


def validate(fwdsep, pe, vig, vgg, val_loader, device,opt):
	k = 0
	tloss = 0
	taccu = 0
	# print(len(val_loader))
	maxIter = min(len(val_loader), opt.val_epoch_iters)
	# print(maxIter)
	fwdsep.eval()
	pe.eval()

	with torch.no_grad():
		for val_data in val_loader:
			X_val1 = val_data[0].to(device) # fed through simulation
			X_val2 = val_data[3].to(device) # original vggface2 image

			val_bbox = val_data[1] # vggface2 [x1, y1, width, height]
			val_gtlab = val_data[2].to(device) # ground truth label
						
			# mprint(len(val_loader))
			if (torch.sum(torch.isnan(X_val1)) != 0):
				mprint('A Nan in the dataset encountered; skipping it!')
				continue

			# batchsize = X_val1.shape[0]
			# if opt.binning: # False
			# 	X_val2 = F.interpolate(
        	# 				X_val2, 
			# 				scale_factor=1/opt.bin_factor, 
			# 				mode = 'bilinear')
			# if opt.applyvignette: # False
			# 	X_val1 = vig.forward((X_val1))

			meas_sim_val1 = fwdsep(X_val1) # simulate
			
			# val_pred = reconstructed full image
			# pred_label = extracted features
			val_pred, pred_label = pe( # recognition
									meas_sim_val1, 
									None, 
									val_bbox, 
									None)
   
			vrecog_loss = F.cross_entropy(pred_label, val_gtlab) 
			val_acc = calculate_accuracy(pred_label, val_gtlab)
			
			if opt.wtp > 0:
				if opt.percept_loss == 'VGG':
					if not opt.useRGB:
						valfeatures_y = vgg(torch.cat((
												X_val2, 
												X_val2, 
												X_val2), 1))
						valfeatures_x = vgg(torch.cat((
												val_pred, 
												val_pred, 
												val_pred), 1))
					else:
						valfeatures_y = vgg(X_val2)
						valfeatures_x = vgg(val_pred)
      
					vpc_loss = (
						opt.wtp * (F.mse_loss(valfeatures_y.relu4_3,  
                            					valfeatures_x.relu4_3) + \
									F.mse_loss(valfeatures_y.relu2_2, 
                    							valfeatures_x.relu2_2)))
					# print(vpc_loss)
     
				elif opt.percept_loss == 'LPIPS': # True
					vgt = X_val2
					vpc_loss = opt.wtp * vgg(val_pred, X_val2).mean()	

				elif opt.percept_loss == 'Contextual':
					vpc_loss = opt.wtp * vgg(val_pred, X_val2)		
			else:
				vpc_loss = 0
    
			if opt.wtssim > 0.:
				vssim_loss = opt.wtssim * (1.-pytorch_ssim.ssim(val_pred, X_val2))
			else:
				vssim_loss = 0.

			# vall1_loss = opt.wtmse * hardmine_l2(val_pred, X_val2)
			if opt.wtmse>0:
				vall1_loss = opt.wtmse * F.l1_loss(val_pred, X_val2) 
    			# F.mse_loss(val_pred,X_val2)
			else:
				vall1_loss = 0.
			
			tloss += (vall1_loss + vpc_loss + vssim_loss + vrecog_loss)
			taccu += val_acc

			k += 1
			if k ==  maxIter:
				break

		tloss = (tloss / maxIter).item()
		taccu = taccu / maxIter
  
	# val_pred_bb = []

	# for ii in range(val_pred.shape[0]):
	# 	gt_bb = Y_val[ii]["boxes"].int()
	# 	pred_bb_fl = val_dict[ii]["boxes"]
	# 	pred_sc_fl = val_dict[ii]["scores"]
	# 	idx_nms = torchvision.ops.nms(
	# 					boxes=pred_bb_fl, 
	# 					scores=pred_sc_fl, 
	# 					iou_threshold=opt.iou_thresh)
	# 	pred_bb = pred_bb_fl[idx_nms,:]
	# 	# pred_bb = val_dict[ii]["boxes"].int()
	# 	temp_im = ((X_val2[ii,::].detach())*255.0).type(torch.uint8)
	# 	temp_im = draw_bounding_boxes(
	# 					temp_im, 
	# 					boxes=gt_bb,
	# 					colors="red",
	# 					width=4, font_size=30)
	# 	temp_im = draw_bounding_boxes(
	# 					temp_im, 
	# 					boxes=pred_bb,
	# 					colors="green",
	# 					width=4,
	# 					font_size=30)		
	# 	val_pred_bb.append(temp_im[None,::]) 
	# val_pred_bb = torch.cat(val_pred_bb)
 
	return taccu, tloss


def train_one_cycle(
				e, # current epoch
				fwdsep, 
				pe, 
				vig, 
				vgg, 
				optim_fwd, 
				optim_pe,
				train_loader,
				val_loader,
				vla_fwd, 
				savedir, 
				train_error, 
				val_accuracy,
				val_error,
				opt, 
				device, 
				ss, 
				pe_lr_scheduler,
				fwd_lr_scheduler, 
				writer,):

	iter = 0
	maxIter = min(len(train_loader) - 1, opt.epoch_iters)
	scheduler_epochs_inv = e
	# len_loader = len(train_loader)
	finishedIter = scheduler_epochs_inv * maxIter

	if opt.distributed:
		rank = dist.get_rank()
	else: # True
		rank = 0

	if rank  == 0:
		mprint('Epoch:' + str(e))

	vacc, vloss = validate(fwdsep, pe, vig, vgg, val_loader, device, opt)
	
	if opt.distributed:
		dist.reduce(vacc, 0, op=dist.ReduceOp.AVG, async_op=False)
  
	val_accuracy.append(vacc)
	val_error.append(vloss)
 
	if rank == 0:
		writer.add_scalar("ValAccuracy", vacc, e)
		writer.add_scalar("ValError", vloss, e)
		mprint('Val Accuracy:' + str(vacc))
		mprint('Val Loss:' + str(vloss))

	for train_data in tqdm(
     		train_loader, 
            disable=((rank != 0) and opt.log_file), 
            total=maxIter):

		X_train1 = train_data[0] # ldr_scene[0,::]
		X_train2 = train_data[3] # target_im[0,::]
		train_bbox = train_data[1] # bounding box
		train_gtlab = train_data[2].to(device) # label
		
		if (torch.sum(torch.isnan(X_train1)) != 0):
			mprint('A Nan in the dataset encountered; skipping it!')
			continue

		X_train1 = X_train1.to(device) 
		X_train2 = X_train2.to(device) 

		pe.train()
		fwdsep.train()

		optim_pe.zero_grad()
		optim_fwd.zero_grad()

		if opt.applyvignette:
			X_train1 = vig.forward((X_train1))
			
		meas_sim_train1 = fwdsep(X_train1)
		train_pred, pred_label = pe(
									meas_sim_train1, 
									None, 
									train_bbox, 
									None)

		recog_loss = F.cross_entropy(pred_label, train_gtlab)
  
		try:
			interm = pe.module.interm
		except AttributeError:
			interm = pe.interm

		if (torch.sum(torch.isnan(train_pred)) != 0):
			mprint('pred has nan')
			import pdb;pdb.set_trace()
   
		trainl1_loss = 0.
		
		if opt.wtmse > 0:
			# trainl1_loss = opt.wtmse*F.mse_loss(train_pred, X_train2)
			trainl1_loss = opt.wtmse * F.l1_loss(train_pred, X_train2)
		
		if opt.wtp > 0:
			if opt.percept_loss == 'VGG':
				if not opt.useRGB:
					features_y = vgg(torch.cat((
										X_train2, 
										X_train2, 
										X_train2), 1))
					features_x = vgg(torch.cat((
										train_pred, 
										train_pred, 
										train_pred), 1))
				else:
					features_y = vgg(X_train2)
					features_x = vgg(train_pred)
				pc_loss = (opt.wtp * (F.mse_loss(features_y.relu4_3, 
										features_x.relu4_3) + \
										F.mse_loss(features_y.relu2_2, 
										features_x.relu2_2)))
			
			elif opt.percept_loss == 'LPIPS':
				pc_loss = opt.wtp * (vgg(train_pred, X_train2).mean())
			
			elif opt.percept_loss == 'Contextual':
				pc_loss = opt.wtp * vgg(train_pred, X_train2)
				
		else:
			pc_loss = 0.
		
		if opt.wtssim > 0.:
			ssim_loss = opt.wtssim * (1.-pytorch_ssim.ssim(train_pred, X_train2))
		else:
			ssim_loss = 0.
	
		loss = (recog_loss + trainl1_loss + pc_loss + ssim_loss)

		if torch.isnan(loss):
			mprint('loss has nan')
			import pdb;pdb.set_trace()

		loss.backward()
		if not opt.freeze_mask:
			optim_fwd.step()

		optim_pe.step()

		# if opt.distributed: # False
		# 	torch.distributed.reduce(loss, 0, op=dist.ReduceOp.AVG, async_op=False) # send avg loss to gpu 0
			
		train_error.append(loss.item())

		pe_lr_scheduler.step(scheduler_epochs_inv + iter / maxIter)
		fwd_lr_scheduler.step(scheduler_epochs_inv + iter / maxIter)
		
		ss.flush()

		if (rank == 0) and (iter % opt.log_interval == 0):
				
			pe_lr = optim_pe.param_groups[0]["lr"]
			fwd_lr = optim_fwd.param_groups[0]["lr"]
			writer.add_scalar("lr/PE", pe_lr, finishedIter + iter)
			writer.add_scalar("lr/Fwd", fwd_lr, finishedIter + iter)
			writer.add_scalar("Train/TrainError", loss.item(), finishedIter + iter)
			writer.add_scalar("Train/TrainRecogError", recog_loss, finishedIter + iter)
			writer.add_scalar("Train/TrainDataError", trainl1_loss, finishedIter + iter)
			writer.add_scalar("Train/TrainSSIMError", ssim_loss, finishedIter + iter)
			

			n = opt.batchSize
			for eb in range(n):
				# full_vis = torch.zeros_like(X_train1[eb,:,:,:])
				full_vis =  X_train1[eb,:,:,:]
				full_vis = (full_vis - full_vis.min())/(full_vis.max()-full_vis.min())
				writer.add_image(
					f"Full Input/Train_{eb+1}",
					full_vis.cpu().detach(),
					finishedIter + iter)
	
				# source_vis = torch.zeros_like(meas_sim_train1[eb,:,:,:])
				source_vis = meas_sim_train1[eb,:,:,:]
				source_vis = (source_vis)/(source_vis.max())
				writer.add_image(
					f"Measurement/Train_{eb+1}",
					source_vis.cpu().detach(),
					finishedIter + iter)
				
				# scene_vis = torch.zeros_like(X_train2[eb,:,:,:])
				scene_vis = X_train2[eb,:,:,:]
				scene_vis = (scene_vis - scene_vis.min())/(scene_vis.max()-scene_vis.min())
				writer.add_image(
					f"Scene/Train_{eb+1}",
					scene_vis.cpu().detach(),
					finishedIter + iter)

				# scene_vis = torch.zeros_like(X_train1[eb,:,:,:])
				scene_vis = interm[eb,:,:,:] # mprint(interm.shape)
				scene_vis = (scene_vis - scene_vis.min())/(scene_vis.max()-scene_vis.min())
				writer.add_image(
					f"Face Deconvolved/Train_{eb+1}",
					scene_vis.cpu().detach(),
					finishedIter + iter)

				# scene_vis = torch.zeros_like(X_train1[eb,:,:,:])
				# writer.add_images(
				# 	f"FinalEstimate/Val",
				# 	val_op.cpu().detach(),
				# 	e)
    
		writer.flush()
		iter += 1
		if iter == maxIter:
			break

	return train_error, val_error, val_accuracy, vla_fwd
