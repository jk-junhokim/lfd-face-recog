import argparse
import os, sys
import os.path as osp
import pprint
from datetime import datetime
from pytz import timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Inserted in reverse-priority order: `shared/` must come before
# `resnet-face-pytorch/`, whose top-level `models.py` would otherwise shadow
# the `shared/models/` package.
for _p in (REPO_ROOT / "inference" / "resnet-face-pytorch", REPO_ROOT / "shared", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from release_tools.logging_utils import Logger
from release_tools.paths import make_path_defaults

PATHS = make_path_defaults(REPO_ROOT)

import torch
import torch.nn as nn
# import torch.utils.data
import torchvision.transforms as transforms
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from models.sensor_models import *
from models.recon_models import *
from models.detect_models import *
from models.recog_models import *
# from dataloader import LFWDatasetReal

from torch.utils.tensorboard import SummaryWriter

import tqdm
import numpy as np
import sklearn.metrics
from sklearn import metrics
import pickle
from scipy.optimize import brentq

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import utils as ut

curr_dir = osp.dirname(osp.abspath(__file__))  # Current directory
root_dir, _ = osp.split(curr_dir)  # Parent directory
if root_dir not in sys.path:
    sys.path.append(root_dir)

import data_loader

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('-e', '--experiment_name', default='lfw_eval')
    parser.add_argument('-g', '--gpu', type=int, default=0)
    parser.add_argument('-d', '--dataset_path', 
                        default=str(REPO_ROOT / 'artifacts' / 'datasets' / 'lfw-deepfunneled'))
    parser.add_argument('--fold', type=int, default=0, choices=[0, 10])
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--model_type', default='resnet50',
                        choices=['resnet50', 'resnet101', 'resnet101-512d'])
    parser.add_argument('--file_ext', default='jpg')

    parser.add_argument('-mm','--multimodel', action='store_true')
    parser.add_argument('-ckptrecon','--ckpt_recon_name', default='')
    parser.add_argument('-ckptdetect','--ckpt_detect_name', default='')
    parser.add_argument('-ckptrecog','--ckpt_recog_name', default='')
    parser.add_argument('-mb','--model_best', default='best.tar')
    parser.add_argument('-ml','--model_latest', default='latest.tar')
    parser.add_argument('-frrecon','--file_root_recon', default=PATHS.recon_model_root)
    parser.add_argument('-frdetect','--file_root_detect', default=PATHS.detect_model_root)
    parser.add_argument('-frrecog','--file_root_recog', default=PATHS.recog_model_root)
    parser.add_argument('-dr','--dataset_root', default=PATHS.dataset_root)
    parser.add_argument('-roc','--saveROC_root', default=PATHS.roc_root)
    
    # Forward model parameters
    parser.add_argument('--fwmodel', type=str, default='')
    parser.add_argument('--skip_imaging', dest='skip_imaging', action='store_true')
    parser.add_argument('--skip_detection', dest='skip_detection', action='store_true')
    parser.add_argument('--lensed', dest='lensed', action='store_true')
    parser.add_argument('--tm_gamma_ip', type=float, default=2.5)
    parser.add_argument('--tm_gamma_op', type=float, default=2.5)
    parser.add_argument('--num_workers', type=int, default=4)
    
    parser.add_argument('--sceneH', default=700, type=int)
    parser.add_argument('--sceneW', default=700, type=int)
    parser.add_argument('--estimateH', default=640, type=int)
    parser.add_argument('--estimateW', default=640, type=int)
    parser.add_argument('--n_filts', default=32, type=int)
    parser.add_argument('--cropHeight', default=1500, type=int)
    parser.add_argument('--cropWidth', default=2000, type=int)
    parser.add_argument('--fullH', default=2120, type=int)
    parser.add_argument('--fullW', default=2324, type=int)
    
    # Logging
    parser.add_argument('--log_file', dest='log_file', action='store_true')
    parser.add_argument('--save_root', default=PATHS.save_root)
    
    parser.set_defaults(skip_imaging=False)
    parser.set_defaults(skip_detection=False)
    parser.set_defaults(lensed=False)
    parser.set_defaults(multimodel=False)
    parser.set_defaults(log_file=False)
    
    args = parser.parse_args()
    
    savedir = os.path.join(args.save_root, args.experiment_name)    
    logdir = os.path.join(savedir, "tensorboard")

    os.makedirs(savedir, exist_ok=True)
    os.makedirs(logdir, exist_ok=True)
        
    args.savedir = savedir
    args.logdir = logdir
    writer = SummaryWriter(log_dir=args.logdir)
    
    if args.log_file:
        sys.stdout = Logger(sys.stdout, os.path.join(savedir, 'train.log'))
        sys.stderr = Logger(sys.stderr, os.path.join(savedir, 'errors.log'))

    print('============== Log ==============')
    print(datetime.now(timezone('Asia/Kolkata')))
    print('\n')
    print("Command ran:\n%s\n\n" % " ".join([x for x in sys.argv]))
    print("Opt:")
    pprint.pprint(vars(args))
    print("\n")
    
    
    #########################
    ## 1. Checkpoint Paths ##
    #########################
    ckpt_recon_path = osp.join(args.file_root_recon, args.ckpt_recon_name, args.model_best)
    ckpt_detect_path = osp.join(args.file_root_detect, args.ckpt_detect_name, args.model_best)
    ckpt_recog_path = osp.join(args.file_root_recog, args.ckpt_recog_name, args.model_best)
    
    ut.mprint(f"## Reconstruction ckpt: {ckpt_recon_path}")
    ut.mprint(f"## Detection ckpt: {ckpt_detect_path}")
    ut.mprint(f"## Recognition ckpt: {ckpt_recog_path}")
    

    #########################
    ## 2. Define Extractor ##
    #########################
    class Extractor(nn.Module):
        def __init__(self, 
                     recon_detect_model, 
                     recog_model, 
                     fwdsep=None, 
                     skip_imaging=False, 
                     skip_detection=False):
            
            super(Extractor, self).__init__()
            
            # Define simulation model
            self.fwdsep = fwdsep
            
            # Define models
            self.recon_detect_model = recon_detect_model
            self.recog_model = recog_model.recog_model
            
            self.mean_bgr = recog_model.mean_bgr
            
            self.fullH = args.fullH
            self.fullW = args.fullW
            self.estimateH = args.estimateH
            self.estimateW = args.estimateW
            self.sceneH = args.sceneH
            self.sceneW = args.sceneW
            
            self.pad = (-(self.estimateW - self.sceneW)//2,-(self.estimateW - self.sceneW)//2,
                        -(self.estimateH - self.sceneH)//2, -(self.estimateH - self.sceneH)//2)
            
            self.recog_face_size = recog_model.opt.recog_face_size
            self.tm_gamma_ip = self.recon_detect_model.opt.tm_gamma_ip
            
            self.skip_imaging = skip_imaging
            self.skip_detection = skip_detection
            
        def forward(self, x):
            if not self.skip_imaging:
                # x: B x C x H X W
                if self.fwdsep is not None:
                    x = ut.inv_gamma(ut.inv_tone(x), self.tm_gamma_ip)
                    
                    x_res = F.interpolate(x, 
                                          size=(self.estimateH, 
                                            self.estimateW), 
                                          mode='bilinear')
                    
                    x_sce = F.pad(x_res, self.pad, 'replicate')
                    x_pad = torch.zeros(x.shape[0], 3, self.fullH, self.fullW).to(x.device)
                    
                    x_pad[:,:,self.fullH//2 - self.sceneH//2:
                        self.fullH//2 + self.sceneH//2,
                        self.fullW//2 - self.sceneW//2:
                        self.fullW//2 + self.sceneW//2] = x_sce
                    
                    meas = self.fwdsep(x_pad)
                    # print(meas.shape, 'meas')
                    # print(x_pad.shape, 'xpad')
                else:
                    meas = x
                
                op, pred = self.recon_detect_model(meas, None, None, None)
                op_crop = []
                if not self.skip_detection:
                    for ii in range(x.shape[0]):
                        pred_scores = pred[ii]['scores']
                        pred_boxes = pred[ii]['boxes']
                        pred_boxes = pred_boxes[pred_scores > 0.9, :]
                        # print(pred_boxes.shape,'predboxes')
                        if pred_boxes.shape[0] != 0:
                            x = pred_boxes[0][0]
                            y = pred_boxes[0][1]
                            w = pred_boxes[0][2] - pred_boxes[0][0]
                            h = pred_boxes[0][3] - pred_boxes[0][1]
                            temp_crop = TF.crop(op[ii,::][None,::], 
                                                int(y), 
                                                int(x), 
                                                int(h), 
                                                int(w))
                            
                            # ut.mprint(f"## op shape, type: {op.shape} | {type(op)}") # [8, 3, 640, 640], <class 'torch.Tensor'>
                            # ut.mprint(f"## temp_crop shape, type: {temp_crop.shape} | {type(temp_crop)}") # 1, 3, 320, 264],  <class 'torch.Tensor'>
                            
                        else: # No Face Detected
                            temp_crop = op[ii,::][None,::]
                        
                        op_crop.append(F.interpolate(
                                temp_crop,
                                size=(self.recog_face_size, 
                                      self.recog_face_size), 
                                mode='bilinear'))
                        
                    op_crop = torch.cat(op_crop)
                    
                else:
                    op_crop = F.interpolate(op, 
                                            size=(self.recog_face_size, 
                                                  self.recog_face_size), 
                                            mode='bilinear')

            else:
                op_crop = x
                
            op_crop = (op_crop * 255.0) - self.mean_bgr
            featr = self.recog_model(op_crop)[:, :, 0, 0]
            # ut.mprint(f"## op_crop shape, type: {op_crop.shape} | {type(op_crop)}") # [8, 3, 224, 224], <class 'torch.Tensor'>
            # ut.mprint(f"## featr shape, type: {featr.shape} | {type(featr)}") # [8, 2048], <class 'torch.Tensor'>

            return featr, meas, op_crop, op
            # return featr
        
    def get_extractor(ckpt_recon_path,
                      ckpt_detect_path,
                      ckpt_recog_path, 
                      skip_imaging, 
                      skip_detection,
                      estimateH=None, 
                      estimateW = None, 
                      tm_gamma_ip=2.5,
                      tm_gamma_op=2.5, 
                      lensed=False,
                      identity=None,
                      multimodel=True,):
        
        ## NO SIMULATION (LENSED SENET EVALUATION)
        if identity == 'Identity':
            # For unified Identity across all (recon, detect, recog)
            ut.mprint(f"## Lensed: {lensed}")
            ut.mprint("## Extractor fwmodel: Identity")
            ckpt_detect = torch.load(ckpt_detect_path, map_location='cpu')
            ckpt_recog = torch.load(ckpt_recog_path, map_location='cpu')
            
            # 1) Detection (Faster R-CNN) Checkpoints
            opt_detect = ckpt_detect['opt']
            opt_detect.pretrained_recon = ''
            # opt_detect.norm_ratio = 0.0
            # opt_detect.shot_noise = 0.0
            # opt_detect.randomize_noise = False
            opt_detect.estimateH = estimateH
            opt_detect.estimateW = estimateW
            opt_detect.tm_gamma_op = tm_gamma_op
                
            # 2) Recognition (SENet) Checkpoints
            opt_recog = ckpt_recog['opt']
            opt_recog.pretrained_recon = ''
            # opt_recog.norm_ratio = 0.0
            # opt_recog.shot_noise = 0.0
            # opt_recog.randomize_noise = False
            
            # Sanity Check (true if it was trained on vggface2)
            # if not hasattr(opt_recog, 'num_classes'):
            #     print("NUM CLASSES ATTRIBUTE!")
            #     opt_recog.num_classes = 3092
            # else:
            #     print("##### ELSE STATEMENT!")
            #     opt_recog.num_classes = 3092
                
            #* fwmodel == Identity -> fwdsep == None
            fwdsep = None
                
            height = opt_detect.estimateH
            width = opt_detect.estimateW
            
            if opt_detect.binning:
                height = int((1/opt_detect.bin_factor) * height)
                width = int((1/opt_detect.bin_factor) * width)
            
            opt_detect.recon_arch = 'Identity'
            
            ut.mprint(f"## FowardModel: {type(fwdsep)}")
            
            pe = FlatRCNN(opt_detect, height, width, 3)
            pe = pe.float()
            ut.mprint(f"## FlatRCNN recon: {type(pe.rec_model)}")
            
            if isinstance(pe, torch.nn.DataParallel):
                ut.my_load_state_dict(pe.module, ckpt_detect['pe_state_dict'])
            else:
                ut.my_load_state_dict(pe, ckpt_detect['pe_state_dict'])
            ut.mprint("## FlatRCNN weights loaded!")
            
            opt_recog.recon_arch = "Identity"
            
            recog_model = FlatSENet(opt_recog, 
                                    height, 
                                    width, 
                                    3, 
                                    senet_path=None, 
                                    include_top=False,)
            ut.mprint(f"## FlatSENet recon: {type(recog_model.rec_model)}")

            recog_model = recog_model.float()
            
            if isinstance(recog_model, torch.nn.DataParallel):
                ut.my_load_state_dict(recog_model.module, ckpt_recog['pe_state_dict'])
            else:
                ut.my_load_state_dict(recog_model, ckpt_recog['pe_state_dict'])
                
            ut.mprint("## FlatSENet weights loaded!")
            ut.mprint(f"## Device: {device}")
            
            extractor = Extractor(pe, 
                                  recog_model, 
                                  fwdsep, 
                                  skip_imaging=skip_imaging, 
                                  skip_detection=skip_detection)
            extractor.eval()
        
        
        ## For simulation, reconstruction, detection (lensless evaluation)
        else:
            if multimodel:
                ut.mprint("## Multimodel!")
                # Load checkpoints 
                ckpt_recon = torch.load(ckpt_recon_path, map_location='cpu')
                ckpt_detect = torch.load(ckpt_detect_path, map_location='cpu')
                ckpt_recog = torch.load(ckpt_recog_path, map_location='cpu')
                
                print(ckpt_recon_path)
                print(ckpt_detect_path)
                print(ckpt_recog_path)

                # 1) Detection (Faster R-CNN) Checkpoints
                opt_detect = ckpt_detect['opt']
                opt_detect.pretrained_recon = ''
                opt_detect.norm_ratio = 0.005
                opt_detect.shot_noise = 0.00001
                opt_detect.randomize_noise = False
                
                # "lensed == False" for lensless experiments
                if (lensed) and (estimateH is not None):
                    opt_detect.estimateH = estimateH
                    
                if (lensed) and (estimateW is not None):
                    opt_detect.estimateW = estimateW
                    
                if lensed:
                    opt_detect.tm_gamma_op = tm_gamma_op

                # 2) Recognition (SENet) Checkpoints
                opt_recog = ckpt_recog['opt']
                opt_recog.pretrained_recon = ''
                opt_recog.norm_ratio = 0.005
                opt_recog.shot_noise = 0.00001
                opt_recog.randomize_noise = False
                
                # 3) Reconstruction (FlatNet) Checkpoints
                opt_recon = ckpt_recon['opt']
                opt_recon.pretrained_recon = ''
                
                opt_recon.norm_ratio = 0.005
                opt_recon.shot_noise = 0.00001
                opt_recon.randomize_noise = False

                # Sanity Check
                if not hasattr(opt_recog, 'num_classes'):
                    print("NUM CLASSES ATTRIBUTE!")
                    opt_recog.num_classes = 3092
                else:
                    print("##### ELSE STATEMENT!")
                    opt_recog.num_classes = 3092

                # FORWARD MODEL
                if not lensed:
                    fwdsep = SimulateFromReal(
                                [opt_recon.fullH, opt_recon.fullW],
                                [opt_recon.sceneH, opt_recon.sceneW], 
                                opt_recon)
                else:
                    fwdsep = None
                    
                if fwdsep is not None:
                    if isinstance(fwdsep, torch.nn.DataParallel):
                        ut.my_load_state_dict(fwdsep.module, ckpt_recon['fwd_state_dict'])
                        print("Data Parallel Module, Loading fwdsep Weights.")  
                    else: # True
                        ut.my_load_state_dict(fwdsep, ckpt_recon['fwd_state_dict'])
                        print("Loading fwdsep Weights.")

                height = opt_detect.estimateH
                width = opt_detect.estimateW
                
                if opt_detect.binning:
                    height = int((1/opt_detect.bin_factor) * height)
                    width = int((1/opt_detect.bin_factor) * width)
                    
                # FlatNet, Faster RCNN
                pe = FlatRCNN(opt_detect, height, width, 3)
                pe = pe.float()
                
                if isinstance(pe, torch.nn.DataParallel):
                    ut.my_load_state_dict(pe.module, ckpt_detect['pe_state_dict'])
                else:
                    ut.my_load_state_dict(pe, ckpt_detect['pe_state_dict'])   
                # pe.load_state_dict(ckpt_detect['pe_state_dict'])
                
                # Overwrite with Reconstruction weights
                # recon_state = ckpt_recon['pe_state_dict']
                # recon_state_dict = {k.replace("module.", ""): v for k, v in recon_state.items()} 
                # pe.rec_model.load_state_dict(recon_state_dict)
                
                if isinstance(pe.rec_model, torch.nn.DataParallel):
                    ut.my_load_state_dict(pe.module.rec_model, ckpt_recon['pe_state_dict'])
                else:
                    ut.my_load_state_dict(pe.rec_model, ckpt_recon['pe_state_dict'])  
                    
                print("Multi Model Checkpoint Loaded")

                height = opt_recog.estimateH
                width = opt_recog.estimateW
                
                if opt_recog.binning:
                    height = int((1/opt_recog.bin_factor) * height)
                    width = int((1/opt_recog.bin_factor) * width)
                    
                ### TODO: ####### Delete Later
                opt_recog.recon_arch = "FlatNet"
                
                recog_model = FlatSENet(opt_recog, 
                                        height, 
                                        width, 
                                        3, 
                                        senet_path=None, 
                                        include_top=False)

                recog_model = recog_model.float()
                
                # TODO: FlatNet + Faster RCNN Separately (done!)
                # pe.load_state_dict(ckpt_detect['pe_state_dict'])
                
                if isinstance(recog_model, torch.nn.DataParallel):
                    ut.my_load_state_dict(recog_model.module, ckpt_recog['pe_state_dict'])  # Load recog weights
                else:
                    ut.my_load_state_dict(recog_model, ckpt_recog['pe_state_dict'])
                    
                ### TODO: ####### Delete Later
                # Need to override this for recog as well
                if isinstance(recog_model.rec_model, torch.nn.DataParallel):
                    ut.my_load_state_dict(recog_model.module.rec_model, ckpt_recon['pe_state_dict'])
                else:
                    ut.my_load_state_dict(recog_model.rec_model, ckpt_recon['pe_state_dict']) 
                    
                    
                # Final Sanity Check
                print(f"Foward Model: {type(fwdsep)}") # simulatefromreal
                print(f"Detect Model: {type(pe)}") # flatrcnn
                print(f"Detect Model Recon Arch: {type(pe.rec_model)}") # identity
                print(f"Recog Model: {type(recog_model)}") # flatsenet
                print(f"Recog Model Recon Arch: {type(recog_model.rec_model)}") # identity
                
                print(f"Device: {device}")

                extractor = Extractor(pe, 
                                    recog_model, 
                                    fwdsep, 
                                    skip_imaging=skip_imaging, 
                                    skip_detection=skip_detection)
                extractor.eval()
                
            else: # FOR SIMULATION (PROTOTYPE1 ETC)
                ut.mprint(f"## Lensed: {lensed}")
                ut.mprint("## Extractor fwmodel: SimFromReal")
                
                # Load checkpoints 
                ckpt_detect = torch.load(ckpt_detect_path, map_location='cpu')
                ckpt_recog = torch.load(ckpt_recog_path, map_location='cpu')

                # 1) Detection (Faster R-CNN) Checkpoints
                opt_detect = ckpt_detect['opt']
                opt_detect.pretrained_recon = ''
                opt_detect.norm_ratio = 0.0
                opt_detect.shot_noise = 0.0
                opt_detect.randomize_noise = False
                opt_detect.estimateH = estimateH
                opt_detect.estimateW = estimateW
                opt_detect.tm_gamma_op = tm_gamma_op

                # 2) Recognition (SENet) Checkpoints
                opt_recog = ckpt_recog['opt']
                opt_recog.pretrained_recon = ''
                opt_recog.norm_ratio = 0.0
                opt_recog.shot_noise = 0.0
                opt_recog.randomize_noise = False
                opt_recog.tm_gamma_ip = tm_gamma_ip
                opt_recog.tm_gamma_op = tm_gamma_op

                # if not hasattr(opt_recog, 'num_classes'):
                #     print("NUM CLASSES ATTRIBUTE!")
                #     opt_recog.num_classes = 3092
                # else:
                #     print("##### ELSE STATEMENT!")
                #     opt_recog.num_classes = 3092

                # FORWARD MODEL
                if not lensed:
                    fwdsep = SimulateFromReal(
                                [opt_detect.fullH, opt_detect.fullW],
                                [opt_detect.sceneH, opt_detect.sceneW], 
                                opt_detect)
                else:
                    fwdsep = None
                    
                if fwdsep is not None:
                    if isinstance(fwdsep, torch.nn.DataParallel):
                        ut.my_load_state_dict(fwdsep.module, ckpt_detect['fwd_state_dict'])
                    else: # True
                        ut.my_load_state_dict(fwdsep, ckpt_detect['fwd_state_dict'])
                        
                ut.mprint(f"## FowardModel: {type(fwdsep)}")

                height = opt_detect.estimateH
                width = opt_detect.estimateW
                
                if opt_detect.binning:
                    height = int((1/opt_detect.bin_factor) * height)
                    width = int((1/opt_detect.bin_factor) * width)
                    
                pe = FlatRCNN(opt_detect, height, width, 3)
                pe = pe.float()
                ut.mprint(f"## FlatRCNN recon: {type(pe.rec_model)}")
                
                if isinstance(pe, torch.nn.DataParallel):
                    ut.my_load_state_dict(pe.module, ckpt_detect['pe_state_dict'])
                else:
                    ut.my_load_state_dict(pe, ckpt_detect['pe_state_dict'])
                ut.mprint("## FlatRCNN weights loaded!")
                
                height = opt_recog.estimateH
                width = opt_recog.estimateW
                
                if opt_recog.binning:
                    height = int((1/opt_recog.bin_factor) * height)
                    width = int((1/opt_recog.bin_factor) * width)
                    
                recog_model = FlatSENet(opt_recog, 
                                        height, 
                                        width, 
                                        3, 
                                        senet_path=None, 
                                        include_top=False)
                ut.mprint(f"## FlatSENet recon: {type(recog_model.rec_model)}")

                recog_model = recog_model.float()
                
                if isinstance(recog_model, torch.nn.DataParallel):
                    ut.my_load_state_dict(recog_model.module, ckpt_recog['pe_state_dict'])  # Load recog weights
                else:
                    ut.my_load_state_dict(recog_model, ckpt_recog['pe_state_dict'])
                
                ut.mprint("## FlatSENet weights loaded!")
                ut.mprint(f"## Device: {device}")

                extractor = Extractor(pe, 
                                    recog_model, 
                                    fwdsep, 
                                    skip_imaging=skip_imaging, 
                                    skip_detection=skip_detection)
                extractor.eval()
         
        return extractor


    ####################
    ### 1. Args Setup ##
    ####################
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1337)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(1337)
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        
    if args.fold == 0: # 600 pairs
        pairs_path = str(REPO_ROOT / 'inference' / 'resnet-face-pytorch' / 'lfw' / 'data' / 'pairsDevTest.txt')
    else: # 6000 pairs
        pairs_path = str(REPO_ROOT / 'inference' / 'resnet-face-pytorch' / 'lfw' / 'data' / 'pairs.txt')

    ################
    ## 2. Dataset ##
    ################
    file_ext = args.file_ext # No '.' before jpg
    
    pairs = ut.read_pairs(pairs_path)
    path_list, issame_list = ut.get_paths(args.dataset_path, pairs, file_ext)
    # print(path_list)
    
    RGB_MEAN = [ 0.485, 0.456, 0.406 ]
    RGB_STD = [ 0.229, 0.224, 0.225 ]
    test_transform = transforms.Compose([
                        transforms.Resize(350),  # make 350x350
                        transforms.ToTensor()
                        ])

    # TODO: lensed == True (for lensed)
    if not args.lensed:
        test_loader = torch.utils.data.DataLoader(
                            data_loader.LFWDataset(
                                path_list, 
                                issame_list, 
                                test_transform), 
                                batch_size=args.batch_size, 
                                shuffle=False, 
                                num_workers=args.num_workers)
        
    else: # True for lensed experiments
        # test_loader = torch.utils.data.DataLoader(
        #                     LFWDatasetReal(
        #                     path_list, issame_list, test_transform), 
        #                     batch_size=args.batch_size, 
        #                     shuffle=False,
        #                     num_workers=args.num_workers)
        test_loader = torch.utils.data.DataLoader(
                            data_loader.LFWDataset(
                                path_list, 
                                issame_list, 
                                test_transform), 
                                batch_size=args.batch_size, 
                                shuffle=False, 
                                num_workers=args.num_workers)

    ##############
    ## 2. Model ##
    ##############
    
    extractor = get_extractor(ckpt_recon_path,
                              ckpt_detect_path,
                              ckpt_recog_path,
                              args.skip_imaging,
                              args.skip_detection,
                              estimateH=args.estimateH, 
                              estimateW=args.estimateW, 
                              tm_gamma_ip = args.tm_gamma_ip,
                              tm_gamma_op = args.tm_gamma_op,
                              lensed=args.lensed,
                              identity=args.fwmodel,
                              multimodel=args.multimodel,)
    
    if torch.cuda.is_available():
        extractor = extractor.to(device)
    
    ###########################
    ## 3. Feature extraction ##
    ###########################
    
    features = []
    with torch.no_grad():
        for batch_idx, x in tqdm.tqdm(enumerate(test_loader), 
                                    total=len(test_loader), 
                                    desc='Extracting features'): 
            
            if torch.cuda.is_available():
                x = x.to(device)
                # print(x.shape, 'x')
                
            # feat = extractor(x)
            # print(feat.shape, 'f')

            feat, meas, op_crop, op = extractor(x)
            
            if batch_idx % 50 == 0:
                # original input
                grid_input = torchvision.utils.make_grid(x[:4], normalize=True, scale_each=True)
                writer.add_image("Input", grid_input, global_step=batch_idx)
                
                # measurements
                grid_meas = torchvision.utils.make_grid(meas[:4], normalize=True, scale_each=True)
                writer.add_image("Measurment", grid_meas, global_step=batch_idx)

                # reconstructed face
                grid_op = torchvision.utils.make_grid(op[:4], normalize=True, scale_each=True)
                writer.add_image("Reconstruction", grid_op, global_step=batch_idx)

                # cropped face
                grid_crop = torchvision.utils.make_grid(op_crop[:4], normalize=True, scale_each=True)
                writer.add_image("FaceCrop", grid_crop, global_step=batch_idx)
            
            if torch.cuda.is_available():
                feat = feat.data.cpu()
            else:
                feat = feat.data

            features.append(feat)
            if feat.shape[0] != args.batch_size:
                import pdb;pdb.set_trace()

        features = torch.stack(features)
        sz = features.size()
        features = features.view(sz[0] * sz[1], sz[2])
        features = F.normalize(features, p=2, dim=1) # L2-normalize

        #####################
        ## 4. Verification ##
        #####################
        num_feat = features.size()[0]
        feat_pair1 = features[np.arange(0, num_feat, 2), :]
        feat_pair2 = features[np.arange(1, num_feat, 2), :]
        feat_dist = (feat_pair1 - feat_pair2).norm(p=2, dim=1)
        
    feat_dist = feat_dist.numpy()

    # Eval metrics
    scores = -feat_dist
    gt = np.asarray(issame_list)
    # roc_auc = sklearn.metrics.roc_auc_score(gt, scores)
    # fpr, tpr, thresholds = sklearn.metrics.roc_curve(gt, scores)
       
    if args.fold == 0:
        roc_auc = sklearn.metrics.roc_auc_score(gt, scores)
        fpr, tpr, thresholds = sklearn.metrics.roc_curve(gt, scores)
        ut.mprint('ROC-AUC: %.04f' % roc_auc)

        fig = plt.figure()
        plot_title = args.experiment_name
        plt.title(plot_title)
        plt.plot(fpr, tpr, lw=2, label='ROC (auc = %0.4f)' % roc_auc)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.grid()
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend(loc='lower right')
        plt.tight_layout()
        
        fig_path = f"{savedir}/{args.ckpt_recog_name}_lfw_roc_10fold.png"
        plt.savefig(fig_path, bbox_inches='tight')
        ut.mprint('## ROC curve saved at: ' + fig_path)
        
        # TODO: Tensorboard
        # writer.add_scalar("Val/ROC_AUC_dev", roc_auc, global_step=0)
        # writer.add_figure("Val/ROC_Curve_dev", fig, global_step=0)
        
    else: # fold == 10
        fold_size = 600
        roc_auc = np.zeros(10)
        roc_eer = np.zeros(10)

        fig = plt.figure()
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.grid()
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')

        for i in tqdm.tqdm(range(10)):
            start = i * fold_size
            end = (i+1) * fold_size
            scores_fold = scores[start:end]
            gt_fold = gt[start:end]
            roc_auc[i] = sklearn.metrics.roc_auc_score(gt_fold, scores_fold)
            fpr, tpr, _ = sklearn.metrics.roc_curve(gt_fold, scores_fold)
            # EER calc: https://yangcha.github.io/EER-ROC/
            roc_eer[i] = brentq(
            lambda x: 1. - x - F.interpolate.interp1d(fpr, tpr)(x), 0., 1.)
            
            plt.plot(fpr, 
                     tpr, 
                     alpha=0.4, 
                     lw=2, 
                     color='darkgreen',
                     label='ROC(auc=%0.4f, eer=%0.4f)' % (roc_auc[i], roc_eer[i]) )

        plt.title('AUC: %0.4f +/- %0.4f, EER: %0.4f +/- %0.4f' % 
                (np.mean(roc_auc), np.std(roc_auc),
                 np.mean(roc_eer), np.std(roc_eer)))
        plt.tight_layout()
        
        fig_path = f"{savedir}/{args.ckpt_recog_name}_lfw_roc_10fold.png"
        plt.savefig(fig_path, bbox_inches='tight')
        ut.mprint('## ROC curve saved at: ' + fig_path)
        
        # TODO: Tensorboard
        # writer.add_scalar("Val/ROC_AUC_10fold/mean", np.mean(roc_auc), global_step=0)
        # writer.add_scalar("Val/ROC_AUC_10fold/std", np.std(roc_auc), global_step=0)
        # writer.add_scalar("Val/ROC_EER_10fold/mean", np.mean(roc_eer), global_step=0)
        # writer.add_scalar("Val/ROC_EER_10fold/std", np.std(roc_eer), global_step=0)
        # writer.add_figure("Val/ROC_Curve_10fold", fig, global_step=0)

    pkl_path = os.path.join(savedir, "pickle.pkl")
    roc_data = {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
        "roc_auc": roc_auc,
        "experiment_name": args.experiment_name if hasattr(args, "experiment_name") else "unknown"
    }

    with open(pkl_path, "wb") as f:
        pickle.dump(roc_data, f)
    ut.mprint(f'## ROC data saved at: {pkl_path}')

if __name__ == '__main__':
    main()