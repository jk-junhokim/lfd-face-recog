import os
import sys
import torch

import torch.nn as nn
import torch.distributed as dist
import torch.backends.cudnn as cudnn
from torch_vgg import Vgg16
import lpips # LPIPS loss function

from models.sensor_models import *
from models.recog_models import *

# from fns_ddp import *
from s4_trainer.trainer_verification import *
from dataloader import *

# Miscellaneous
import utils as ut
try:
	from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
except ImportError:
	from lr_scheduler import CosineAnnealingWarmRestarts
try:
	from torch.optim.adamw import AdamW
except ImportError:
	from adamw import AdamW
from torch.utils.tensorboard import SummaryWriter
 
def main_worker_verification(gpu, ngpus_per_node, opt):

	logdir = opt.logdir
	data = opt.datadir
	savedir = opt.savedir
	# sys.stdout = Logger(savedir)
	writer = SummaryWriter(log_dir=logdir)

	opt.gpu = gpu

	if opt.distributed:
		if opt.dist_url == "env://" and opt.rank == -1:
			opt.rank = int(os.environ["RANK"])
   
		if opt.multiprocessing_distributed:
			# For multiprocessing distributed training, rank needs to be the
			# global rank among all the processes
			opt.rank = opt.rank * ngpus_per_node + gpu
   
		dist.init_process_group(backend=opt.dist_backend, 
								init_method=opt.dist_url,
								world_size=opt.world_size, 
								rank=opt.rank)

	if opt.distributed:
		rank = dist.get_rank()
	else:
		rank = 0

	## model definitions
	if opt.wtp > 0:
		vgg = None
		if opt.percept_loss == 'VGG':
			vgg = Vgg16(requires_grad=False)
		elif opt.percept_loss == 'LPIPS':
			vgg = lpips.LPIPS(net='vgg')
		# elif opt.percept_loss == 'Contextual':
		# 	vgg = cl.ContextualLoss(use_vgg=True, vgg_layer='relu5_4')
	else:
		vgg = None

	num_vgg_classes = opt.num_classes

	#### Forward Model
	if opt.fwmodel == 'Identity':
		ut.mprint(f"## Forward Model: {opt.fwmodel}")
		fwdsep = IdentityForward()

	elif opt.fwmodel == 'SimulateFromReal':
		ut.mprint(f"## Forward Model: {opt.fwmodel}")
		fwdsep = SimulateFromReal(
								[opt.fullH, opt.fullW], 
								[opt.sceneH, opt.sceneW], 
								opt)
		
	if opt.applyvignette:
		# vig = VignetteBlock(opt)
		pass
	else:
		vig = None

	#### Recon, Recog Model (no detection)
	if opt.arch == 'FlatIncResnet':
		raise ValueError(f"Invalid opt.arch: {opt.arch}. Try 'FlatSeNet'.")

	elif opt.arch == 'FlatResnet':
		height = opt.estimateH
		width = opt.estimateW
  
		if opt.binning:
			height = int((1/opt.bin_factor) * height)
			width = int((1/opt.bin_factor) * width)
   
		pe = FlatResnet(opt, height, width, 3)
		pe = pe.float()
  
		if opt.recon_arch == 'FlatNet' or opt.recon_arch == 'FlatResUNet':
			if opt.pretrained_recon != '':
				pretrained_fn = os.path.join(opt.file_root_recog, opt.pretrained_recon)
				ckpt_unet = torch.load(
							pretrained_fn, 
                            map_location=torch.device("cpu"))
    
				ut.my_load_state_dict(
							pe.rec_model,
                            ckpt_unet["pe_state_dict"])
	

	elif opt.arch == 'FlatSENet': # True for IJBC, Vggface2 Train.
		height = opt.estimateH
		width = opt.estimateW
  
		if opt.binning:
			height = int((1/opt.bin_factor) * height)
			width = int((1/opt.bin_factor) * width)
   
		ut.mprint(f"## senet_path: {opt.senet_path}")
		pe = FlatSENet(opt, height, width, 3, senet_path=opt.senet_path)
		# pe = FlatSENet(opt, height, width, 3, senet_path=None)
		pe = pe.float()
  
		ut.mprint(f"Reconstruction model: {type(pe.rec_model)}")
		if opt.recon_arch == 'FlatNet' or opt.recon_arch == 'FlatResUNet':
			if opt.pretrained_recon != '': # False
				pretrained_fn = os.path.join(opt.file_root_recog, opt.pretrained_recon)
				ckpt_unet = torch.load(
							pretrained_fn,
                            map_location=torch.device("cpu"))
				ut.my_load_state_dict(
							pe.rec_model, 
                            ckpt_unet["pe_state_dict"])
	

	elif opt.arch == 'SENetCropped': # True for FlatFace Train.
		ut.mprint(f"## senet_path: {opt.senet_path}")
		pe = SENetCropped(opt, senet_path=opt.senet_path)
		# pe = SENetCropped(opt, senet_path=None)
		pe = pe.float()
  
	
	elif opt.arch == 'DinoV2Cropped':
		pe = DinoV2Cropped(opt,True)
		pe = pe.float()
	
	##################
	### SELECT GPU ###
	##################
	if opt.distributed: # False
		print(f"Is distributed: {opt.distributed}")
  
		if opt.gpu is not None:
			torch.cuda.set_device(opt.gpu)
			# fwdsep.cuda(opt.gpu)
			# pe.cuda(opt.gpu)
			# if opt.wtp > 0 and ((opt.percept_loss == 'VGG') or (opt.percept_loss == 'LPIPS') or (opt.percept_loss == 'Contextual')):
			# 	vgg.cuda(opt.gpu)
			# opt.batchSize = int(opt.batchSize / ngpus_per_node)
			# opt.num_workers = int((opt.num_workers + ngpus_per_node - 1) / ngpus_per_node)
			# if opt.fwmodel in arch_list:
			# 	fwdsep = nn.parallel.DistributedDataParallel(fwdsep, device_ids=[opt.gpu])
			# pe = nn.parallel.DistributedDataParallel(pe, device_ids=[opt.gpu], find_unused_parameters=(opt.arch in dpt_archs))
			# if opt.wta > 0:
				# vgg = nn.parallel.DistributedDataParallel(vgg,device_ids=[opt.gpu])
		else:
			print("GPU distribution is automatically handled.")
			fwdsep.cuda(opt.gpu)
			pe.cuda(opt.gpu)
   
			if opt.wtp > 0 and ((opt.percept_loss == 'VGG') or (opt.percept_loss == 'LPIPS') or (opt.percept_loss == 'Contextual')):
				vgg.cuda(opt.gpu)
			fwdsep = nn.parallel.DistributedDataParallel(fwdsep)
			pe = nn.parallel.DistributedDataParallel(pe)
			# pe = nn.parallel.DistributedDataParallel(pe,find_unused_parameters=(opt.arch in dpt_archs))
			if opt.wtp > 0:
				vgg = nn.parallel.DistributedDataParallel(vgg)

	else: # True
		if torch.cuda.is_available():
			ut.mprint(f"## CUDA is available. Number of GPUs: {torch.cuda.device_count()}")

		device = torch.device(f"cuda:{opt.gpu}" if torch.cuda.is_available() else "cpu")
  
		ut.mprint(f"## GPU selected: {device}")
		num_gpus = torch.cuda.device_count()
		# print("Number of available gpus: ", num_gpus)
  
		# List all available GPU device numbers
		if num_gpus > 0:
			for i in range(num_gpus):
				ut.mprint(f"## GPU Device {i}: {torch.cuda.get_device_name(i)}")
  
		fwdsep = fwdsep.to(device) # Identity (for FlatFace)
		pe = pe.to(device) # Recognition SENet
  
		if opt.wtp > 0 and ((opt.percept_loss == 'VGG') or (opt.percept_loss == 'LPIPS')):
			vgg = vgg.to(device)
   
		if opt.wta > 0:
			dis = dis.to(device)
   
		ut.mprint(f"## fwdsep is on device: {next(fwdsep.parameters()).device}")
		ut.mprint(f"## pe is on device: {next(pe.parameters()).device}")
  
		selected_gpus = [opt.gpu]
		device_ids = [f'cuda:{i}' for i in selected_gpus]
		if len(device_ids) > 0:
			ut.mprint(f"## Using {len(device_ids)} GPUs with DataParallel.")
			fwdsep = nn.DataParallel(fwdsep, device_ids=[int(gpu.split(':')[1]) for gpu in device_ids])
			pe = nn.DataParallel(pe, device_ids=[int(gpu.split(':')[1]) for gpu in device_ids])
   
			if opt.wtp > 0 and ((opt.percept_loss == 'VGG') or (opt.percept_loss == 'LPIPS')):
				vgg = nn.DataParallel(vgg, device_ids=[int(gpu.split(':')[1]) for gpu in device_ids])
    
			if opt.wta > 0:
				dis = nn.DataParallel(dis, device_ids=[int(gpu.split(':')[1]) for gpu in device_ids])

	ut.mprint("## GPU Set.")
	ut.mprint(f"## fwdsep is on device: {next(fwdsep.parameters()).device}")
	ut.mprint(f"## pe is on device: {next(pe.parameters()).device}")


	#####################
	### SET OPTIMIZER ###
	#####################
	# Optimizer for Identity (FlatFace)
	optim_fwd = AdamW(fwdsep.parameters(), lr = opt.fwdLR)
	
	if opt.arch == 'FlatIncResnet' and not opt.freeze_recon:
		if opt.recon_arch == 'TrainableInversion':
			pparams = [p for p in pe.detector.parameters() if p.requires_grad]
			wparams = [p for p in pe.rec_model.parameters() if p.requires_grad]
			optim_pe = AdamW([{'params': pparams},
							{'params': wparams, 'lr': opt.tiLR}],
							lr=opt.peLR, 
							weight_decay=opt.wdecay,
							eps=opt.epsilon)
   
		elif opt.recon_arch == 'FlatNet':
			pparams = [p for p in pe.detector.parameters() if p.requires_grad]
			wparams = [p for p in pe.rec_model.ti.parameters() if p.requires_grad]
			gparams = [p for p in pe.rec_model.unet.parameters() if p.requires_grad]
			optim_pe = AdamW([{'params': pparams},
				{'params': wparams, 'lr': opt.tiLR},
				{'params': gparams, 'lr': opt.peLR}],
				lr=opt.peLR, weight_decay=opt.wdecay, eps=opt.epsilon)

	else: # Defaults to True.
		optim_pe = AdamW(filter(lambda p: p.requires_grad, pe.parameters()), 
						lr=opt.peLR,
						weight_decay=opt.wdecay,
						eps=opt.epsilon)

	##############
	### SET LR ###
	##############
	pe_lr_scheduler = CosineAnnealingWarmRestarts(optimizer=optim_pe, 
													T_0=opt.T_0, 
													T_mult=opt.T_mult, 
													eta_min=2e-13)
	fwd_lr_scheduler = CosineAnnealingWarmRestarts(optimizer=optim_fwd, 
													T_0=opt.T_0, 
													T_mult=opt.T_mult, 
													eta_min=2e-15)

	numParams = sum(p.numel() for p in pe.parameters() if p.requires_grad)
	if rank == 0:
		ut.mprint('## Recog model trainable parameters: ' + str(numParams))

	ei = 0
	vla = float('-inf')
	vll = float('inf')
	train_error = [float('inf')]
	val_error = [float('inf')]
	val_accuracy = [float('-inf')]
	# train_error_fwd = []
	# val_error_fwd = []
	vla_fwd = 0
	
	########################
	### LOAD CHECKPOINTS ###
	########################
	# ut.mprint(f'## checkpoint: {opt.checkpoint}')
	if opt.checkpoint and not opt.finetune and opt.multiModel and False:
		ut.mprint(f'## Continuing from checkpoint: {opt.checkpoint}')
		ut.mprint('## Loading epochs')
  
		checkpoint = os.path.join(data, opt.checkpoint)
  
		# if opt.distributed:
		# 	map_location = lambda storage, loc: storage.cuda(opt.gpu)
		# 	ckpt = torch.load(checkpoint + '/' + opt.modelName, map_location)
		# else:
		# 	ckpt = torch.load(checkpoint + '/' + opt.modelName)
   
		map_location = lambda storage, loc: storage.cuda(opt.gpu)
		ckpt = torch.load(checkpoint + '/' + opt.modelName, map_location)
  
		####

		###
		# fwdsep.load_state_dict(ckpt['fwd_state_dict'], strict=False)
		# try:
		# 	pe.load_state_dict(ckpt['pe_state_dict'])
		# except:
		# 	ut.my_load_state_dict(pe, ckpt['pe_state_dict'])
   
		if isinstance(pe, torch.nn.DataParallel):
			ut.my_load_state_dict(pe.module, ckpt['pe_state_dict'])
		else:
			ut.my_load_state_dict(pe, ckpt['pe_state_dict'])
		
		optim_pe.load_state_dict(ckpt['optimizerPE_state_dict'])
		optim_fwd.load_state_dict(ckpt['optimizerFWD_state_dict'])
		ei = ckpt['last_finished_epoch'] + 1
		val_accuracy = ckpt['val_err']
		train_error = ckpt['train_err']
		# vla_fwd = min(ckpt['val_err'])
  
		if opt.modelName == 'best.tar':
			vla = val_accuracy[-1]
		else:
			vla = min(ckpt['val_err'])
		vla = float('inf')
		ut.mprint('## Loaded checkpoint from:' + checkpoint + '/' + opt.modelName)
  
  
	# For Lensed Image (Identity) based training
	# elif opt.fwmodel == "Identity" and (opt.dataset == "IJBC" or opt.dataset == "VGGFace2"):
	elif opt.fwmodel == "Identity" and (opt.dataset == "VGGFace2" or opt.dataset == "FlatFaceWebcam"):
		ut.mprint('## Training Type: Lensed')
		ut.mprint('## fwmodel: Identity')
		ut.mprint('## Checkpoints: None')
		
		# checkpoint_recog = os.path.join(
		# 						opt.file_root_recog, 
		# 						opt.checkpoint_recog,
		# 						opt.modelName)
		
		# map_location = lambda storage, loc: storage.cuda(opt.gpu)
		# ckpt_recog = torch.load(checkpoint_recog, map_location)
		# ut.mprint(f"## Recognition weight from: {checkpoint_recog}")

		# if isinstance(pe, torch.nn.DataParallel):
		# 	ut.my_load_state_dict(pe.module, ckpt_recog['pe_state_dict'])
		# else:
		# 	ut.my_load_state_dict(pe, ckpt_recog['pe_state_dict'])

		ut.mprint(f'## Dataset: {opt.dataset}')
		ut.mprint(f'## Reconstruction model: {pe.module.rec_model}')
  
	# For FlatFace, SENetCropped trained from scratch
	# elif opt.arch == "SENetCropped" and opt.fwmodel == "Identity":
	# 	ut.mprint('## Training SENetCropped from scratch!')
	# 	ut.mprint('## No checkpoints to load!')
	# 	print(f"pe: {type(pe)}")

	else:
		# For VGGFace2 simulation
		if opt.checkpoint and opt.finetune:
			# For FlatFace finetune (USE FOR FLATFACE)
			if not (opt.multiModel or opt.onlyFwd or opt.onlyRec):
				ut.mprint('## Finetune FlatSENet: True')
				ut.mprint('## Multimodel: False')
				ut.mprint('## Dataset: FlatFace')
    
				# map_location = lambda storage, loc: storage.cuda(opt.gpu)
				# checkpoint_recog = os.path.join(opt.file_root_recog, opt.checkpoint_recog)
				# checkpoint_recog = checkpoint_recog + '/' + opt.modelName
				# # ckpt_unified = torch.load(checkpoint_recog, map_location)
    
				# # checkpoint_recog = os.path.join(
				# # 						opt.file_root_recog, 
				# # 						opt.checkpoint_recog,
				# # 						opt.modelName)
				# checkpoint_recog = os.path.join(
				# 						opt.file_root_recog, 
				# 						opt.checkpoint_recog,
				# 						"latestEpoch_53.tar")
    
				# ut.mprint(f"## Recognition weight from: {checkpoint_recog}")
				# map_location = lambda storage, loc: storage.cuda(opt.gpu)
				# ckpt_recog = torch.load(checkpoint_recog, map_location)
    
				# if isinstance(pe, torch.nn.DataParallel):
				# 	ut.my_load_state_dict(pe.module, ckpt_recog['pe_state_dict'])
				# else:
				# 	ut.my_load_state_dict(pe, ckpt_recog['pe_state_dict'])

			# For VGGFace2 simulation (USE FOR PROTOTYPE2, PROTOTYPE1 ETC)
			if opt.multiModel and not opt.diffuser:
				ut.mprint('## Finetune FlatSENet: True')
				ut.mprint('## Multimodel: True')
    
				# reconstruction (flatnet)
				checkpoint_recon = os.path.join(
										opt.file_root_recon, 
										opt.checkpoint_recon, 
										opt.modelName)
    
				# recognition (flatsenet)
				checkpoint_recog = os.path.join(
										opt.file_root_recog, 
										opt.checkpoint_recog,
										opt.modelName)
    
				# checkpoint_recog = os.path.join(
				# 						opt.file_root_recog, 
				# 						opt.checkpoint_recog,
				# 						'senet50_ft_weight.pkl')
    
				ut.mprint(f"## Reconstruction weight from: {checkpoint_recon}")
				# ut.mprint(f"## Recognition weight from: {checkpoint_recog}")
				
				map_location = lambda storage, loc: storage.cuda(opt.gpu)
    
				ckpt_recon = torch.load(checkpoint_recon, map_location)
				# ckpt_recog = torch.load(checkpoint_recog, map_location)
    
				if isinstance(pe, torch.nn.DataParallel):
					# ut.my_load_state_dict(pe.module, ckpt_recog['pe_state_dict'])

					# senet_load_state_dict(pe.module, checkpoint_recog)
					ut.my_load_state_dict(pe.module.rec_model, ckpt_recon['pe_state_dict']) 
				else:
					# ut.my_load_state_dict(pe, ckpt_recog['pe_state_dict'])
     
					# senet_load_state_dict(pe, checkpoint_recog)
					ut.my_load_state_dict(pe.rec_model, ckpt_recon['pe_state_dict'])
				ut.mprint("## Weights loaded")
    
			# MultiModel and Diffuser (USE ONLY FOR DIFFUSER)
			elif opt.multiModel and opt.diffuser:
				ut.mprint("## Using Diffuser Finetune")
				checkpoint_rec = os.path.join(opt.file_root_recon, opt.checkpoint_recon)
				checkpoint_rec = opt.checkpoint_diffuser_recon
    
				checkpoint_det = os.path.join(opt.file_root_recog, opt.checkpoint_recog)
				checkpoint_det = checkpoint_det + '/' + opt.modelName
    
				print(f"Reconstruction weight path: {checkpoint_rec}")
				print(f"Recognition weight path: {checkpoint_det}")
				
				map_location = lambda storage, loc: storage.cuda(opt.gpu) 
				ckpt_r = torch.load(checkpoint_rec, map_location)
				ckpt_d = torch.load(checkpoint_det, map_location)
    
				if isinstance(pe, torch.nn.DataParallel):
					ut.my_load_state_dict(pe.module, ckpt_d['pe_state_dict']) 
					ut.my_load_state_dict(pe.module.rec_model, ckpt_r['pe_state_dict']) 
				else:
					ut.my_load_state_dict(pe, ckpt_d['pe_state_dict'])
					ut.my_load_state_dict(pe.rec_model, ckpt_r['pe_state_dict'])

				ut.mprint(checkpoint_rec)
				ut.mprint(checkpoint_det)
				ut.mprint('## Using Diffuser Mask!')
				ut.mprint('## Recon: Diffuser (sim)')
				ut.mprint('## Loading from different experiments (MultiModel)')
    
			# elif opt.onlyRec:
			# 	map_location = {'cuda:%d' % 0: 'cuda:%d' % rank}
			# 	checkpoint = os.path.join(data, opt.checkpoint)
			# 	ckpt = torch.load(checkpoint + '/' + opt.modelName, map_location=map_location)
			# 	ut.my_load_state_dict(pe, ckpt['pe_state_dict'])
			# 	ut.mprint('Inference Finetune from:' + checkpoint + '/' + opt.modelName)

			# elif opt.onlyFwd:
			# 	checkpoint = os.path.join(data, opt.checkpoint)
			# 	ckpt = torch.load(checkpoint + '/' + opt.modelName,map_location=map_location)
			# 	fwdsep.load_state_dict(ckpt['fwd_state_dict'])
			# 	ut.mprint('FWD Finetune from:' + checkpoint + '/' + opt.modelName)
    
		# For VGGFace2 simulation from SCRATCH (USE FOR PROTOTYPE2, PROTOTYPE1 ETC)
		elif opt.fwmodel == "SimulateFromReal" and not opt.finetune:
			ut.mprint('## Finetune FlatSENet: False')
   
			checkpoint_recon = os.path.join(
										opt.file_root_recon, 
										opt.checkpoint_recon, 
										opt.modelName)
			ut.mprint(f"## Reconstruction weight from: {checkpoint_recon}")
			ut.mprint(f"## Recognition weight from: None")
   
			map_location = lambda storage, loc: storage.cuda(opt.gpu)
			ckpt_recon = torch.load(checkpoint_recon, map_location)

			if isinstance(pe, torch.nn.DataParallel):
				ut.my_load_state_dict(pe.module.rec_model, ckpt_recon['pe_state_dict'])
			else:
				ut.my_load_state_dict(pe.rec_model, ckpt_recon['pe_state_dict'])
   
	cudnn.benchmark = True

	if opt.dataset =='VGGFace2':
		filenames_loc_orig = opt.train_filenames # /vggface2/train_train.txt
		bg_filenames = opt.train_bg_filenames # /vggface2/train_val.txt
		max_face_size = opt.max_face_size
		min_face_size = opt.min_face_size
		dataset_root = opt.dataset_root
		fix_face_size = opt.fix_face_size
		sceneH = opt.sceneH
		sceneW = opt.sceneW
		estimateH = opt.estimateH
		estimateW = opt.estimateW
		scene_nz = opt.scene_nz
		fullH = opt.fullH
		fullW = opt.fullW
		bsrc_augment = opt.bsrc_augment
		tm_gamma_ip = opt.tm_gamma_ip
		center_faces = opt.center_faces
		ldr_coeff = opt.ldr_coeff
  
		ut.mprint('## Reading from VGGFace2')
		ut.mprint(f'## Fix Face Size: {fix_face_size}')
		ut.mprint(f'## Min Face Size: {min_face_size} | Max Face Size: {max_face_size}')
		
		datasetTrain = DatasetFromVGGFace2Filenames(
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
						test_mode=False,)
		
		filenames_loc_orig = opt.val_filenames
		bg_filenames = opt.val_bg_filenames
		fix_face_size = False
		
		datasetVal = DatasetFromVGGFace2Filenames(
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
						test_mode=True,)
	
	
	elif opt.dataset == 'FlatFace':
		filenames_loc_orig = opt.train_filenames
		datasetTrain = DatasetFromFlatFace(
									opt.recog_face_size, # 224
									filenames_loc_orig, 
									opt.dataset_root,
									test_mode=False)
		
		filenames_loc_orig = opt.val_filenames
		datasetVal = DatasetFromFlatFace(
									opt.recog_face_size, # 224
									filenames_loc_orig, 
									opt.dataset_root,
									test_mode=True)
  
	elif opt.dataset == 'Jasper':
		ut.mprint('## Reading from Jasper')
		filenames_loc_orig = opt.train_filenames
		datasetTrain = DatasetFromJasper(
									opt.recog_face_size, # 224
									filenames_loc_orig, 
									opt.dataset_root,
									test_mode=False)
		
		filenames_loc_orig = opt.val_filenames
		datasetVal = DatasetFromJasper(
									opt.recog_face_size, # 224
									filenames_loc_orig, 
									opt.dataset_root,
									test_mode=True)
  
	elif opt.dataset == 'FlatFaceWebcam':
		ut.mprint('## Reading from FlatFaceWebcam')
  
		filenames_loc_orig = opt.train_filenames
		bg_filenames = opt.train_bg_filenames
		max_face_size = opt.max_face_size
		min_face_size = opt.min_face_size
		dataset_root = opt.dataset_root
		fix_face_size = opt.fix_face_size
		sceneH = opt.sceneH
		sceneW = opt.sceneW
		estimateH = opt.estimateH
		estimateW = opt.estimateW
		scene_nz = opt.scene_nz
		fullH = opt.fullH
		fullW = opt.fullW
		bsrc_augment = opt.bsrc_augment
		tm_gamma_ip = opt.tm_gamma_ip
		center_faces = opt.center_faces
		ldr_coeff = opt.ldr_coeff
		filenames_loc_orig = opt.train_filenames
		datasetTrain = DatasetFromWebcam(
						filenames_loc_orig=filenames_loc_orig, 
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
						test_mode=False,)
		
		filenames_loc_orig = opt.val_filenames
		datasetVal = DatasetFromWebcam(
						filenames_loc_orig=filenames_loc_orig, 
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
						test_mode=False,)

	if opt.distributed: # False
		train_sampler = torch.utils.data.distributed.DistributedSampler(datasetTrain)
		val_sampler = torch.utils.data.distributed.DistributedSampler(datasetVal, shuffle=False, drop_last=True)
	else: # True
		train_sampler = None 
		val_sampler = None

	params_train = {'batch_size': opt.batchSize,
			  'shuffle': (train_sampler is None),
			  'num_workers': opt.num_workers,
			  'pin_memory':True,
			  'sampler':train_sampler}

	params_val = {'batch_size': opt.batchSize,
			  'shuffle': False,
			  'num_workers': opt.num_workers,
			  'pin_memory':True,	
			  'sampler':val_sampler}

	train_loader = torch.utils.data.DataLoader(datasetTrain,
                                            **params_train)
	val_loader = torch.utils.data.DataLoader(datasetVal, 
                                          **params_val)

	init_dict = {'fwd_state_dict': fwdsep.state_dict()}
	torch.save(init_dict, savedir + '/initFWD.tar')

	if opt.distributed:
		device = torch.device(opt.gpu)

	for e in range(ei, opt.numEpoch): # 0, 128
		if train_sampler is not None: # False
			train_sampler.set_epoch(e)

		train_error, val_error, val_accuracy, vla_fwd = train_one_cycle(
													e,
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
													val_error,
													val_accuracy, 
													opt, 
													device,
													sys.stdout, 
													pe_lr_scheduler,
													fwd_lr_scheduler, 
													writer)
		sys.stdout.flush()
		
		if rank == 0:
			# if vla < val_accuracy[-1]: # if best_acc < current_acc
			# 	vla = val_accuracy[-1]

			if vll > val_error[-1]:  # current_loss < best_loss
				vll = val_error[-1]
				dict_name_ = savedir + '/best.tar'
			else:
				dict_name_ = savedir + '/latest.tar'

			dict_save = {
						'fwd_state_dict': fwdsep.state_dict(),
						'pe_state_dict': pe.state_dict(),
						'optimizerFWD_state_dict': optim_fwd.state_dict(),
						'optimizerPE_state_dict': optim_pe.state_dict(),
						'train_err': train_error,
						'val_err': val_error,
						'val_acc': val_accuracy,
						'last_finished_epoch': e,
						'opt': opt,
						'vla_fwd': vla_fwd,
						'vla': vla}
			
			# dict_onlyFWD = {'fwd_state_dict': fwdsep.state_dict()}
		
			torch.save(dict_save, dict_name_)
			torch.save(dict_save, savedir + '/latestEpoch_' + str(e) + '.tar')
			# torch.save(dict_onlyFWD, savedir + '/latestFWD_epoch_' + str(e) + '.tar')

	if rank == 0:
		writer.close()
