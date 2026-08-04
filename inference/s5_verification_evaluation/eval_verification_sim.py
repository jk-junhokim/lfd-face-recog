import argparse
import os, sys
import os.path as osp
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Inserted in reverse-priority order: `shared/` must come before
# `resnet-face-pytorch/`, whose top-level `models.py` would otherwise shadow
# the `shared/models/` package.
for _p in (REPO_ROOT / "inference" / "resnet-face-pytorch", REPO_ROOT / "shared", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from release_tools.paths import make_path_defaults

PATHS = make_path_defaults(REPO_ROOT)

import torch
import torchvision
from torchvision import models
import torch.nn as nn
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.autograd import Variable
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from models.sensor_models import *
from models.recon_models import *
from models.detect_models import *
from models.recog_models import *
from dataloader import LFWDatasetReal

import tqdm
import numpy as np
import sklearn.metrics
from sklearn import metrics
from scipy.optimize import brentq
from scipy import interpolate

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import utils as ut

here = osp.dirname(osp.abspath(__file__))  # Current directory
root_dir, _ = osp.split(here)  # Parent directory
if root_dir not in sys.path:
    sys.path.append(root_dir)

import data_loader
# import models
# import utils_lfw as utils

'''
Evaluate a network on the LFW verification task
===============================================
Example usage:
# Resnet 101 on 10 folds of LFW
    python lfw/eval_lfw.py -e lfw_eval_resnet101 --model_type resnet101 --fold 10 -m BEST_MODEL_PATH
'''

def main():
    ###################
    ## 0. Parameters ##
    ###################
    parser = argparse.ArgumentParser()
    parser.add_argument('-e', '--experiment_name', default='lfw_eval')
    parser.add_argument('-g', '--gpu', type=int, default=0)
    parser.add_argument('-d', '--dataset_path', 
                        default=str(REPO_ROOT / 'artifacts' / 'datasets' / 'lfw-deepfunneled'))
    parser.add_argument('--fold', type=int, default=0, choices=[0, 10])
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('-m', '--model_path', default=None,
                        help='Path to pre-trained model')
    parser.add_argument('--model_type', default='resnet50',
                        choices=['resnet50', 'resnet101', 'resnet101-512d'])

    # Lensless Args
    parser.add_argument('-ep','--checkpoint_detect_name', default='')
    parser.add_argument('-epr','--checkpoint_recog_name', default='')
    parser.add_argument('-mn','--model_name', default='best.tar')
    parser.add_argument('-frd','--file_root_detect', default=PATHS.detect_model_root)
    parser.add_argument('-frr','--file_root_recog', default=PATHS.recog_model_root)
    parser.add_argument('-dr','--dataset_root', default=PATHS.dataset_root)
    parser.add_argument('-roc','--saveROC_root', default=PATHS.roc_root)
    parser.add_argument('--file_ext', default='png')
    parser.add_argument('--skip_imaging', dest='skip_imaging', action='store_true')
    parser.add_argument('--skip_detection', dest='skip_detection', action='store_true')
    parser.add_argument('--real_data', dest='real_data', action='store_true')
    parser.add_argument('--tm_gamma_op', type=float, default=3.5)
    parser.add_argument('--estimateH', type=int, default=640)
    parser.add_argument('--estimateW', type=int, default=640)
    parser.add_argument('--num_workers', type=int, default=0)


    parser.set_defaults(skip_imaging=False)
    parser.set_defaults(skip_detection=False)
    parser.set_defaults(real_data=False)
    
    args = parser.parse_args()

    ckpt_path = osp.join(args.file_root_detect, args.checkpoint_detect_name, args.model_name)
    # e.g. sim_flatrcnn_prototype2_v100/best.tar
    ckpt_recog_path = osp.join(args.file_root_recog, args.checkpoint_recog_name, args.model_name)
    # e.g. sim_flatsenet_prototype2_v100_ijbcsmall/best.tar

    class Extractor(nn.Module):
        def __init__(self, 
                     recon_det, 
                     recog_model, 
                     fwdsep=None, 
                     skip_imaging=False, 
                     skip_detection=False):
            super(Extractor, self).__init__()
            
            self.recon_det = recon_det
            
            self.recog_model = recog_model.recog_model
            
            self.mean_bgr = recog_model.mean_bgr
            
            self.fwdsep = fwdsep
            
            
            self.fullH = self.recon_det.opt.fullH
            self.fullW = self.recon_det.opt.fullW
            self.estimateH = self.recon_det.opt.estimateH
            self.estimateW = self.recon_det.opt.estimateW
            self.sceneH = self.recon_det.opt.sceneH
            self.sceneW = self.recon_det.opt.sceneW
            
            self.pad = (-(self.estimateW - self.sceneW)//2,-(self.estimateW - self.sceneW)//2,
                        -(self.estimateH - self.sceneH)//2, -(self.estimateH - self.sceneH)//2)
            
            self.recog_face_size = recog_model.opt.recog_face_size
            self.tm_gamma_ip = self.recon_det.opt.tm_gamma_ip
            
            self.skip_imaging = skip_imaging
            self.skip_detection = skip_detection
            
            
        def forward(self,x):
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
                
                op, pred = self.recon_det(meas, None, None, None)
                # print(op.shape,'op')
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
                            # print(temp_crop.shape, 'tempcr1')
                            
                        else:
                            # print('no face detected')
                            temp_crop = op[ii,::][None,::]
                            # print(temp_crop.shape,'tempcr2')
                        
                        op_crop.append(F.interpolate(temp_crop,
                                                     size=(self.recog_face_size, self.recog_face_size), mode='bilinear'))
                        
                    op_crop = torch.cat(op_crop)
                    
                else:
                    op_crop = F.interpolate(op, 
                                            size=(self.recog_face_size, self.recog_face_size), 
                                            mode='bilinear')

            else:
                op_crop = x
                
            op_crop = (op_crop * 255.0) - self.mean_bgr
            featr = self.recog_model(op_crop)[:, :, 0, 0]

            return featr
        
    def get_extractor(ckpt_path,
                      ckpt_recog_path, 
                      skip_imaging, 
                      skip_detection,
                      estimateH=None, 
                      estimateW = None, 
                      tm_gamma_op=3.5, 
                      real_data=False):
        
        ckpt = torch.load(ckpt_path, map_location='cpu')
        ckpt_recog = torch.load(ckpt_recog_path, map_location='cpu')

        opt = ckpt['opt']
        opt.pretrained_recon = ''
        opt.norm_ratio = 0.005
        opt.shot_noise = 0.00001
        opt.randomize_noise = False
        
        if (real_data) and (estimateH is not None):
            opt.estimateH = estimateH
            
        if (real_data) and (estimateW is not None):
            opt.estimateW = estimateW
            
        if real_data:
            opt.tm_gamma_op = tm_gamma_op

        opt_recog = ckpt_recog['opt']
        
        print(opt_recog)

        opt_recog.pretrained_recon = ''
        opt_recog.norm_ratio = 0.005
        opt_recog.shot_noise = 0.00001
        opt_recog.randomize_noise = False

        # Sanity Check
        if not hasattr(opt_recog, 'num_classes'):
            print("NUM CLASSES ATTRIBUTE!")
            opt_recog.num_classes = 3092
        else:
            print("##### ELSE STATEMENT!")
            opt_recog.num_classes = 3092

        if not real_data:
            fwdsep = SimulateFromReal([opt.fullH, opt.fullW],
                                      [opt.sceneH, opt.sceneW], opt)
        else:
            fwdsep = None

        # opt.estimateH = sceneH
        # opt.estimateW = sceneW
        measH = opt.cropHeight
        measW = opt.cropWidth

        height = opt.estimateH
        width = opt.estimateW
        if opt.binning:
            height = int((1/opt.bin_factor) * height)
            width = int((1/opt.bin_factor) * width)
            
        pe = FlatRCNN(opt, height, width, 3)
        pe = pe.float()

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

        recog_model = recog_model.float()
        
        if fwdsep is not None:
            fwdsep.load_state_dict(ckpt['fwd_state_dict'])
            
        # if isinstance(pe, torch.nn.DataParallel):
        #     ut.my_load_state_dict(pe.module, ckpt['pe_state_dict'])  # Load detector weights
        #     ut.my_load_state_dict(pe.module.rec_model, ckpt['pe_state_dict'])  # Load recognition weights
        # else:
        #     ut.my_load_state_dict(pe, ckpt['pe_state_dict'])
        #     ut.my_load_state_dict(pe.rec_model, ckpt['pe_state_dict'])

        # if isinstance(recog_model, torch.nn.DataParallel):
        #     ut.my_load_state_dict(recog_model.module, ckpt_recog['pe_state_dict'])  # Load recog weights
        # else:
        #     ut.my_load_state_dict(recog_model, ckpt_recog['pe_state_dict'])
            
        pe.load_state_dict(ckpt['pe_state_dict'])
        
        if isinstance(recog_model, torch.nn.DataParallel):
            ut.my_load_state_dict(recog_model.module, ckpt_recog['pe_state_dict'])  # Load recog weights
        else:
            ut.my_load_state_dict(recog_model, ckpt_recog['pe_state_dict'])
        
        # Sanity Check
        print(f"##### {device}")

        # recog_model.load_state_dict(ckpt_recog['pe_state_dict'])

        extractor = Extractor(pe, 
                              recog_model, 
                              fwdsep, 
                              skip_imaging=skip_imaging, skip_detection=skip_detection)
        extractor.eval()
         
        return extractor


    ####################
    ## 1. Basic Setup ##
    ####################
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1337)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(1337)
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        
    # TODO: What is the difference between the two?
    lfw_data_dir = Path(__file__).resolve().parents[1] / "resnet-face-pytorch" / "lfw" / "data"
    if args.fold == 0:
        pairs_path = str(lfw_data_dir / 'pairsDevTest.txt')
    else:
        pairs_path = str(lfw_data_dir / 'pairs.txt')

    ################
    ## 2. Dataset ##
    ################
    file_ext = args.file_ext # No '.' before jpg
    
    pairs = ut.read_pairs(pairs_path)
    path_list, issame_list = ut.get_paths(args.dataset_path, pairs, file_ext)
    # print(path_list)
    
    # Define data transforms
    RGB_MEAN = [ 0.485, 0.456, 0.406 ]
    RGB_STD = [ 0.229, 0.224, 0.225 ]
    test_transform = transforms.Compose([
                        # transforms.Resize(160),  # make 250x250
                        transforms.ToTensor()
                        ])

    # Create data loader
    if not args.real_data:
        test_loader = torch.utils.data.DataLoader(
                            data_loader.LFWDataset(
                            path_list, issame_list, test_transform), 
                            batch_size=args.batch_size, 
                            shuffle=False, 
                            num_workers=args.num_workers)
        
    else:
        test_loader = torch.utils.data.DataLoader(
                            LFWDatasetReal(
                            path_list, issame_list, test_transform), 
                            batch_size=args.batch_size, 
                            shuffle=False,
                            num_workers=args.num_workers)


    ##############
    ## 2. Model ##
    ##############
    # if args.model_type == 'resnet50':
    #     model = torchvision.models.resnet50(pretrained=False)
    #     model.fc = torch.nn.Linear(2048, num_class)
    # elif args.model_type == 'resnet101':
    #     model = torchvision.models.resnet101(pretrained=False)
    #     model.fc = torch.nn.Linear(2048, num_class)
    # elif args.model_type == 'resnet101-512d':
    #     model = torchvision.models.resnet101(pretrained=False)
    #     layers = []
    #     layers.append(torch.nn.Linear(2048, 512))
    #     layers.append(torch.nn.Linear(512, num_class))
    #     model.fc = torch.nn.Sequential(*layers)
    # else:
    #     raise NotImplementedError
    
    # checkpoint = torch.load(args.model_path)       

    # if checkpoint['arch'] == 'DataParallel':
    #     # if we trained and saved our model using DataParallel
    #     model = torch.nn.DataParallel(model, device_ids=[0, 1, 2, 3, 4])
    #     model.load_state_dict(checkpoint['model_state_dict'])
    #     model = model.module # get network module from inside its DataParallel wrapper
    # else:
    #     model.load_state_dict(checkpoint['model_state_dict'])

    # if cuda:
    #     model = model.cuda()

    # # Convert the trained network into a "feature extractor"
    # feature_map = list(model.children())
    # if args.model_type == 'resnet101-512d':
    #     model.eval()
    #     extractor = model
    #     extractor.fc = nn.Sequential(extractor.fc[0])
    # else: 
    #     feature_map.pop()
    #     extractor = nn.Sequential(*feature_map)
    
    # Define ROC figure save path
    fig_path = osp.join(args.saveROC_root,
                        args.experiment_name + '/' + args.model_name.replace('.tar','') + '_' + str(int(args.tm_gamma_op * 10))+ '_lfw_roc_devTest_' + args.checkpoint_recog_name +'.png')
    print(fig_path)
    
    extractor = get_extractor(ckpt_path,
                              ckpt_recog_path,
                              args.skip_imaging,
                              args.skip_detection,
                              estimateH=args.estimateH, 
                              estimateW=args.estimateW, 
                              tm_gamma_op = args.tm_gamma_op,
                              real_data=args.real_data)
    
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
            
            # x = Variable(images, volatile=True) # test-time memory conservation
            if torch.cuda.is_available():
                x = x.to(device)
                # print(x.shape, 'x')
                
            feat = extractor(x)
            # print(feat.shape, 'f')
            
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
       
    if args.fold == 0:
        roc_auc = sklearn.metrics.roc_auc_score(gt, scores)
        fpr, tpr, thresholds = sklearn.metrics.roc_curve(gt, scores)
        print('ROC-AUC: %.04f' % roc_auc)
        # Plot and save ROC curve
        fig = plt.figure()
        plt.title('ROC - lfw dev-test')
        plt.plot(fpr, tpr, lw=2, label='ROC (auc = %0.4f)' % roc_auc)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.grid()
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend(loc='lower right')
        plt.tight_layout()
        
    else:
        # 10 fold
        fold_size = 600 # 600 pairs in each fold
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
                            lambda x: 1. - x - interpolate.interp1d(fpr, tpr)(x), 0., 1.)
            
            plt.plot(fpr, 
                     tpr, 
                     alpha=0.4, 
                     lw=2, 
                     color='darkgreen',
                     label='ROC(auc=%0.4f, eer=%0.4f)' % (roc_auc[i], roc_eer[i]) )

        plt.title('AUC: %0.4f +/- %0.4f, EER: %0.4f +/- %0.4f' % 
                (np.mean(roc_auc), np.std(roc_auc),
                 np.mean(roc_eer), np.std(roc_eer)) )
        
        plt.tight_layout()

        fig_path = osp.join(args.file_root_recog, args.checkpoint_recog_name + '/' + args.model_name.replace('.tar','') + '_' + str(int(args.tm_gamma_op * 10))+'_lfw_roc_10fold.png')
    
    
    save_dir = os.path.dirname(fig_path)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir) 
        
    # Save plot figure 
    plt.savefig(fig_path, bbox_inches='tight')
    print('ROC curve saved at: ' + fig_path)


if __name__ == '__main__':
    main()