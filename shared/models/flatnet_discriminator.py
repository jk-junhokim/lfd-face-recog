import torch
import torch.nn as nn
import torch.nn.functional as F
# import skimage
from utils import *
# import numpy as np 
from pytorch_complex import *
# import scipy.io as sio
# from einops import rearrange, reduce, repeat
# from self_attention_cv import TransformerEncoder
# from self_attention_cv.common import expand_to_batch
# import torchvision.models as models
# import math

def swish(x):
	return x * torch.sigmoid(x)


class Discriminator(nn.Module):
	def __init__(self,in_ch):
		super(Discriminator, self).__init__()
		#self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1)

		self.conv2 = nn.Conv2d(in_ch, 128, 3, stride=2, padding=1)
		self.bn2 = nn.BatchNorm2d(128)
		#self.conv3 = nn.Conv2d(64, 128, 3, stride=1, padding=1)
		#self.bn3 = nn.BatchNorm2d(128)
		self.conv4 = nn.Conv2d(128, 256, 3, stride=2, padding=1)
		self.bn4 = nn.BatchNorm2d(256)
		#self.conv5 = nn.Conv2d(128, 256, 3, stride=1, padding=1)
		#self.bn5 = nn.BatchNorm2d(256)
		self.conv6 = nn.Conv2d(256, 512, 3, stride=2, padding=1)
		self.bn6 = nn.BatchNorm2d(512)
		#self.conv7 = nn.Conv2d(256, 512, 3, stride=1, padding=1)
		#self.bn7 = nn.BatchNorm2d(512)
		#self.conv8 = nn.Conv2d(512, 512, 3, stride=2, padding=1)
		#self.bn8 = nn.BatchNorm2d(512)

		# Replaced original paper FC layers with FCN
		self.conv9 = nn.Conv2d(512, 1, 1, stride=1, padding=1)


	def forward(self, x):
		#x = swish(self.conv1(x))

		x = swish(self.bn2(self.conv2(x)))
		#x = swish(self.bn3(self.conv3(x)))
		x = swish(self.bn4(self.conv4(x)))
		#x = swish(self.bn5(self.conv5(x)))
		x = swish(self.bn6(self.conv6(x)))
		#x = swish(self.bn7(self.conv7(x)))
		#x = swish(self.bn8(self.conv8(x)))
		#print(x.shape)
		x = self.conv9(x)
		return F.sigmoid(F.avg_pool2d(x, x.size()[2:])).view(x.size()[0], -1)