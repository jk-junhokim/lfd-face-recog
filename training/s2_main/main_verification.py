import os
# import pdb
import sys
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

# from main_worker import *
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "shared") not in sys.path:
	sys.path.insert(0, str(REPO_ROOT / "shared"))

from release_tools.logging_utils import Logger
from release_tools.paths import make_path_defaults

PATHS = make_path_defaults(REPO_ROOT)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from s3_main_worker.main_worker_verification import *

# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

parser = argparse.ArgumentParser()

# Model and data locations
parser.add_argument('--train_filenames', default='')
parser.add_argument('--val_filenames', default='')
parser.add_argument('--train_bg_filenames', default=PATHS.train_bg_filenames)
parser.add_argument('--val_bg_filenames', default=PATHS.val_bg_filenames)
parser.add_argument('--save_root', default=PATHS.save_root)
parser.add_argument('--dataset_root', default=PATHS.dataset_root)
parser.add_argument('--dataset_root_val', default=None)
parser.add_argument('--file_root_recon', default=PATHS.recon_model_root)
parser.add_argument('--file_root_recog', default=PATHS.recog_model_root)
parser.add_argument('--saveModelRoot', default='fullmeas_wiener_rgb')
parser.add_argument('--modelName', default='best.tar')
parser.add_argument('--modelName_recon', default='latest.tar')
parser.add_argument('--dataset', default='')
parser.add_argument('--checkpoint', default='')
parser.add_argument('--checkpoint_diffuser_recon', default='')
parser.add_argument('--checkpoint_recon', default='')
parser.add_argument('--checkpoint_recog', default='')
parser.add_argument('--fwmodel', default='gen')
parser.add_argument('--arch', default='')
parser.add_argument('--recon_arch', default='')
parser.add_argument('--noneg', default='ReLU')
parser.add_argument('--pretrained_recon', default='')

# Loss functions
parser.add_argument('--percept_loss',default='VGG')
parser.add_argument('--wtmse', default=0.0, type=float)
parser.add_argument('--wta', default=0.0, type=float)
parser.add_argument('--wtp', default=0.0, type=float)
parser.add_argument('--wtssim', default=0.0, type=float)

# Optimization parameters
parser.add_argument('--wdecay', type=float, default=.00005)
parser.add_argument('--epsilon', type=float, default=1e-8)
parser.add_argument('--fwdLR', default=1e-4, type=float)
parser.add_argument('--temp', default=7, type=float)
parser.add_argument('--mom', default=0.99, type=float)
parser.add_argument('--tiLR', default=4e-10, type=float)
parser.add_argument('--peLR', default=3e-4, type=float)
parser.add_argument('--disLR', default=1e-4, type=float)
parser.add_argument('--numEpoch', default=5, type=int)
parser.add_argument('--epoch_iters', default=1000, type=int)
parser.add_argument('--val_epoch_iters', default=100, type=int)
parser.add_argument('--batchSize', default=4, type=int)
parser.add_argument('--last_batchsize', default=256, type=int)
parser.add_argument('--T_0', default=1, type=int)
parser.add_argument('--T_mult', default=2, type=int)
parser.add_argument('--finetune', dest='finetune', action='store_true')

# Model hyperparameteres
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
parser.add_argument('--binning',dest='binning', action='store_true')
parser.add_argument('--bits', default=8, type=float)
parser.add_argument('--iou_thresh', default=0.5, type=float)
parser.add_argument('--bin_factor', default=8, type=float)
parser.add_argument('--custCrop', dest='custCrop', action='store_true')
parser.add_argument('--raw_proc' ,dest='raw_proc', action='store_true')

# Data and logging
parser.add_argument('--num_workers', default=10, type=int)
parser.add_argument('--log_interval', default=50, type=int)
parser.add_argument('--log_file', dest='log_file', action='store_true')

# Misc
parser.add_argument('--norm_ratio', default=30, type=float)
parser.add_argument('--shot_noise', default=0.0001, type=float)
parser.add_argument('--tm_gamma_ip', default=2.2, type=float)
parser.add_argument('--tm_gamma_op', default=2.2, type=float)
parser.add_argument('--onlyFwd', dest='onlyFwd', action='store_true')
parser.add_argument('--onlyRec', dest='onlyRec', action='store_true')
parser.add_argument('--multiModel', dest='multiModel', action='store_true')

parser.add_argument('--loadPSF', dest='loadPSF', action='store_true')
parser.add_argument('--useRGB', dest='useRGB', action='store_true')
parser.add_argument('--freeze_wiener', dest='freeze_wiener', action='store_true')
parser.add_argument('--freeze_recon', dest='freeze_recon', action='store_true')
parser.add_argument('--freeze_mask', dest='freeze_mask', action='store_true')
parser.add_argument('--bsrc_augment', dest='bsrc_augment', action='store_true')
parser.add_argument('--randomize_noise', dest='randomize_noise', action='store_true')
parser.add_argument('--applyvignette', dest='applyvignette', action='store_true')
parser.add_argument('--test_seed', default=11, type=int)

# Face recognition args
parser.add_argument('--max_face_size', default=600, type=int)
parser.add_argument('--min_face_size', default=450, type=int)
parser.add_argument('--recog_face_size', default=224, type=int)
parser.add_argument('--num_classes', default=8631, type=int)
parser.add_argument('--fix_face_size', dest='fix_face_size', action='store_true')
parser.add_argument('--center_faces', dest='center_faces', action='store_true')
parser.add_argument('--senet_path', default='')
# parser.add_argument('--senet_path', default='<model_root>/init_models/senet50/senet50_ft_weight.pkl')


# Real data args
parser.add_argument('--diffuser', action='store_true')
parser.add_argument('--bayer_pattern', default="rggb")
parser.add_argument('--psf_path', default='')
parser.add_argument('--scene_nz', default=1200, type=int)
parser.add_argument('--ldr_coeff', default=1.0, type=float)


##DDP stuff
parser.add_argument('--world-size', default=-1, type=int,
					help='number of nodes for distributed training')
parser.add_argument('--rank', default=-1, type=int)
parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str)
parser.add_argument('--dist-backend', default='nccl', type=str)
parser.add_argument('--seed', default=None, type=int)
parser.add_argument('--gpu', default=0, type=int, help='gpu id')
parser.add_argument('--multiprocessing-distributed', action='store_true',
				help='Use multi-processing distributed training to launch '
						'N processes per node, which has N GPUs. This is the '
						'fastest way to use PyTorch for either single node or '
						'multi node data parallel training')


parser.set_defaults(finetune=False)
parser.set_defaults(addnoise=False)
parser.set_defaults(freeze_wiener=False)
parser.set_defaults(freeze_recon=False)
parser.set_defaults(binning=False)
parser.set_defaults(custCrop=False)
parser.set_defaults(onlyFwd=False)
parser.set_defaults(multiModel=False)
parser.set_defaults(loadPSF=False)
parser.set_defaults(useRGB=False)
parser.set_defaults(applyvignette=False)
parser.set_defaults(log_file=False)
parser.set_defaults(bsrc_augment=False)
parser.set_defaults(randomize_noise=False)
parser.set_defaults(raw_proc=False)
parser.set_defaults(freeze_mask=True)
parser.set_defaults(diffuser=False)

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
	
	# Since opt.world_size == 1, opt.distributed will be set to False.
	# opt.distributed = opt.world_size > 1 or opt.multiprocessing_distributed
	opt.distributed = False

	# Number of GPUs possible for parallel execution.
	ngpus_per_node = torch.cuda.device_count()
	print(ngpus_per_node) # 8

	# data = opt.file_root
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
	opt.datadir = opt.file_root_recog
	# opt.datadir = data # Use to locate checkpoints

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
		opt.world_size = ngpus_per_node * opt.world_size
		"""
		Params:
			main_worker: Function that is called.
			args: Arguments passed to main_worker.
			nprocs: Number of parallel processes.
		"""
		mp.spawn(main_worker_verification, 
				args=(ngpus_per_node, opt), 
				nprocs=ngpus_per_node)
	else:
		main_worker_verification(opt.gpu, ngpus_per_node, opt)

if __name__ == '__main__':
	main()
