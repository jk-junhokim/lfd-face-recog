import os, sys
import pdb
import torch
import random
import warnings
# import torch.nn as nn
# import torch.optim as optim
import argparse
import pprint
from datetime import datetime
from pytz import timezone
import torch.multiprocessing as mp
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "shared") not in sys.path:
	sys.path.insert(0, str(REPO_ROOT / "shared"))

from release_tools.logging_utils import Logger
from release_tools.paths import make_path_defaults

PATHS = make_path_defaults(REPO_ROOT)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from s3_main_worker.main_worker_detection import *
# Re-import after the wildcard import above: main_worker_detection defines a
# legacy single-arg Logger that would otherwise shadow the release Logger.
from release_tools.logging_utils import Logger

# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

parser = argparse.ArgumentParser()

# Data directory
parser.add_argument('--train_filenames', default=PATHS.train_image_filenames)
parser.add_argument('--val_filenames', default=PATHS.val_image_filenames)
parser.add_argument('--train_annot_filenames', default=PATHS.train_annot_filenames)
parser.add_argument('--val_annot_filenames', default=PATHS.val_annot_filenames)
parser.add_argument('--train_bg_filenames', default=PATHS.train_bg_filenames) # DiffuserCam Lensless Mirflickr Dataset
parser.add_argument('--val_bg_filenames', default=PATHS.val_bg_filenames)
parser.add_argument('--train_filenames_2', default=PATHS.train_image_filenames, help='for concats')
parser.add_argument('--file_root', default=PATHS.model_root)
parser.add_argument('--save_root', default=PATHS.save_root)
parser.add_argument('--dataset_root', default=PATHS.dataset_root)

# Model
parser.add_argument('--saveModelRoot', default='_')
parser.add_argument('--modelName', default='latest.tar') # best.tar
parser.add_argument('--dataset', default='ImageNet') # AFLW + WIDER (for detection)

# Check points (set by .sh)
parser.add_argument('--checkpoint', default='')
parser.add_argument('--recon_checkpoint', default='')
parser.add_argument('--checkpointRec', default='')
parser.add_argument('--checkpointDet', default='')

parser.add_argument('--fwmodel', default='gen') # SimulateFromReal
parser.add_argument('--arch', default='') # FlatRCNN
parser.add_argument('--recon_arch', default='') # FlatNet
parser.add_argument('--noneg',default='ReLU')
parser.add_argument('--pretrained_recon', default='')

# Loss weight
parser.add_argument('--percept_loss', default='VGG') # LPIPS
parser.add_argument('--wtmse', default=1, type=float, help='Weight for Mean Squared Error (MSE) loss (default: 1).')
parser.add_argument('--wta', default=0.2, type=float, help='Weight for Total Variation (TV) loss (default: 0.2). Encourage smoothness in image generation tasks by penalizing large differences between neighboring pixel values.')
parser.add_argument('--wtp', default=1.2, type=float, help='Weight for Perceptual loss (default: 1.2). Measures difference between high-level features of the predicted and target images.')
parser.add_argument('--wtssim', default=0., type=float, help='Weight for Structural Similarity Index Measure (SSIM) loss (default: 0.0).  Measure the structural similarity between the predicted and target images, focusing on luminance, contrast, and structure.')

# Optimization
parser.add_argument('--wdecay', type=float, default=.00005)
parser.add_argument('--epsilon', type=float, default=1e-8)
parser.add_argument('--fwdLR', default=1e-4, type=float)
parser.add_argument('--temp', default=7, type=float)
parser.add_argument('--mom', default=0.99, type=float)
parser.add_argument('--tiLR', default=4e-10, type=float)
parser.add_argument('--peLR', default=3e-4, type=float)
parser.add_argument('--disLR', default=1e-4, type=float)

# Epoch and Batch
parser.add_argument('--numEpoch', default=5, type=int)
parser.add_argument('--epoch_iters', default=400, type=int)
parser.add_argument('--val_epoch_iters', default=100, type=int)
parser.add_argument('--batchSize', default=4, type=int)
parser.add_argument('--last_batchsize', default=256, type=int)

# Learning Rate params for CosineAnnealingWarmRestarts
parser.add_argument('--T_0', default=1, type=int)
parser.add_argument('--T_mult', default=2, type=int)
parser.add_argument('--finetune', dest='finetune', action='store_true')

# Etc Hyperparameters
parser.add_argument('--sceneH', default=256, type=int)
parser.add_argument('--sceneW', default=256, type=int)
parser.add_argument('--pixelshuffle_ratio', default=2, type=int)
parser.add_argument('--num_groups', default=8, type=int)

parser.add_argument('--estimateH', default=270, type=int)
parser.add_argument('--estimateW', default=270, type=int)
parser.add_argument('--n_filts', default=32, type=int)
parser.add_argument('--cropHeight', default=606, type=int)
parser.add_argument('--cropWidth', default=870, type=int)
parser.add_argument('--fullH', default=862, type=int)
parser.add_argument('--fullW', default=1126, type=int)
parser.add_argument('--gamma', default=0, type=float)
parser.add_argument('--slope', default=5, type=float)
parser.add_argument('--addnoise', dest='addnoise', action='store_true')
parser.add_argument('--quantize', dest='quantize', action='store_true')
parser.add_argument('--binning', dest='binning', action='store_true')
parser.add_argument('--bits', default=8, type=float)
parser.add_argument('--iou_thresh', default=0.5, type=float)
parser.add_argument('--bin_factor', default=8, type=float)
parser.add_argument('--custCrop', dest='custCrop', action='store_true')
parser.add_argument('--raw_proc', dest='raw_proc', action='store_true')

parser.add_argument('--num_workers', default=4, type=int)

# Logger
parser.add_argument('--log_interval', default=50, type=int)
parser.add_argument('--log_file', dest='log_file', default=True, action='store_true')

# Misc
parser.add_argument('--norm_ratio', default=30, type=float)
parser.add_argument('--shot_noise', default=0.001, type=float)
parser.add_argument('--tm_gamma_ip', default=2.2, type=float)
parser.add_argument('--tm_gamma_op', default=2.2, type=float)
parser.add_argument('--onlyFwd', dest='onlyFwd', action='store_true')
parser.add_argument('--onlyRec', dest='onlyRec', action='store_true')
parser.add_argument('--multiModel', dest='multiModel', action='store_true')
parser.add_argument('--diffuser', dest='diffuser', action="store_true")
parser.add_argument('--loadPSF', dest='loadPSF', action='store_true')
parser.add_argument('--useRGB', dest='useRGB', action='store_true')
parser.add_argument('--freeze_wiener', dest='freeze_wiener', action='store_true')
parser.add_argument('--freeze_recon', dest='freeze_recon', action='store_true')
parser.add_argument('--freeze_mask', dest='freeze_mask', action='store_true')
parser.add_argument('--bsrc_augment', dest='bsrc_augment', action='store_true')
parser.add_argument('--randomize_noise', dest='randomize_noise', action='store_true')
parser.add_argument('--applyvignette', dest='applyvignette', action='store_true')
parser.add_argument('--test_seed', default=11, type=int)
parser.add_argument('--bs_hmin', default=0.01, type=float)
parser.add_argument('--bs_hmax', default=0.1, type=float)
parser.add_argument('--bs_wmin', default=0.05, type=float)
parser.add_argument('--bs_wmax', default=0.3, type=float)

# Real data
parser.add_argument('--bayer_pattern', default="gbrg") # rbbg
parser.add_argument('--psf_path', default='') # data/psf_30cm_flatlens-v3_y16.tiff
parser.add_argument('--scene_nz', default=1200, type=int)
parser.add_argument('--ldr_coeff', default=0.1, type=float)
parser.add_argument('--num_classes', default=30, type=float)

"""
store_true: If argument is present in the command line, value defaults to True. Else, set to False.
"""

# DDP stuff
parser.add_argument('--world-size', default=-1, type=int,
					help='number of nodes for distributed training')
parser.add_argument('--rank', default=-1, type=int,
					help='node rank for distributed training')
parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str,
					help='url used to set up distributed training')
parser.add_argument('--dist-backend', default='nccl', type=str,
					help='distributed backend')
parser.add_argument('--seed', default=None, type=int,
					help='seed for initializing training. ')
parser.add_argument('--multiprocessing-distributed', action='store_true',
					help='Use multi-processing distributed training to launch '
						 'N processes per node, which has N GPUs. This is the '
						 'fastest way to use PyTorch for either single node or '
						 'multi node data parallel training')

# GPU ID
parser.add_argument('--gpu', default=4, type=int, help='GPU ID.')

# Boolean controllers
parser.set_defaults(finetune=False)
parser.set_defaults(addnoise=False)
parser.set_defaults(freeze_wiener=False)
parser.set_defaults(freeze_recon=False)
parser.set_defaults(binning=False)
parser.set_defaults(custCrop=False)
parser.set_defaults(onlyFwd=False)
parser.set_defaults(multiModel=False)
parser.set_defaults(diffuser=False)
parser.set_defaults(loadPSF=False)
parser.set_defaults(useRGB=False)
parser.set_defaults(applyvignette=False)
# parser.set_defaults(log_file=False)
parser.set_defaults(bsrc_augment=False) # Adjust brightness
parser.set_defaults(randomize_noise=False)
parser.set_defaults(raw_proc=False)
parser.set_defaults(freeze_mask=True)

def main():
	opt = parser.parse_args()

	if opt.seed is not None:
		random.seed(opt.seed)
		torch.manual_seed(opt.seed)
		cudnn.deterministic = True
		warnings.warn('You have chosen to seed training. '
					'This will turn on the CUDNN deterministic setting, '
					'which can slow down your training considerably! '
					'You may see unexpected behavior when restarting '
					'from checkpoints.')
	
	"""
	Distributed training is training a model across multiple devices or nodes, working together in a coordinated manner. Each GPU processes a portion of the data and contributes to updating the model parameters. This parallelization allows for faster training and handling larger datasets that may not fit into the memory of a single device.
	"""
	if opt.dist_url == "env://" and opt.world_size == -1:
		opt.world_size = int(os.environ["WORLD_SIZE"])
	opt.distributed = False

	# Number of GPUs possible for parallel execution
	ngpus_per_node = torch.cuda.device_count()
	print(ngpus_per_node) # 8
	# sys.exit()

	data = opt.file_root
	save_m = opt.save_root

	savedir = os.path.join(save_m, opt.saveModelRoot)
	if not os.path.exists(savedir):
		os.makedirs(savedir, exist_ok=True)

	# Directory for saving TensorBoard data
	logdir = os.path.join(savedir, "tensorboard")
	if not os.path.exists(logdir):
		os.makedirs(logdir, exist_ok=True)

	opt.savedir = savedir
	opt.logdir = logdir
	opt.datadir = data # Use to locate checkpoints

	# print("Passed")

	if opt.log_file:
		# `train.log`` for normal logs
		sys.stdout = Logger(sys.stdout, os.path.join(savedir, 'train.log'))
		# `errors.log`` for error logs
		sys.stderr = Logger(sys.stderr, os.path.join(savedir, 'errors.log'))

	# Logged to train.log
	print('======== Log ========')
	print(datetime.now(timezone('Asia/Kolkata')))
	print('\n')
	print("Command ran:\n%s\n\n" % " ".join([x for x in sys.argv]))
	print("Opt:")
	pprint.pprint(vars(opt))
	print("\n")

	# print("Current working directory:", os.getcwd())

	if opt.multiprocessing_distributed:
		# Since we have ngpus_per_node processes per node, the total world_size
		# needs to be adjusted accordingly
		opt.world_size = ngpus_per_node * opt.world_size
		"""
		Params:
			main_worker: Function that is called.
			args: Arguments passed to main_worker.
			nprocs: Number of parallel processes.
		"""
		mp.spawn(main_worker_detection, 
				args=(ngpus_per_node, opt), 
				nprocs=ngpus_per_node)
	else:
		# No parallel processes running.
		main_worker_detection(opt.gpu, ngpus_per_node, opt)

if __name__ == '__main__':
	main()
