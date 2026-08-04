import torch
import torch.nn as nn
import torch.nn.functional as F
import skimage
from utils import *
import numpy as np 
import scipy.io as sio
from einops import rearrange, reduce, repeat
# from self_attention_cv import TransformerEncoder
# from self_attention_cv.common import expand_to_batch
import torchvision.models as models
import math


# 3x3 convolution
def conv3x3(in_channels, out_channels, stride=1):
	return nn.Conv2d(in_channels, out_channels, kernel_size=3, 
					 stride=stride, padding=1, bias=False)
def dilconv3x3(in_channels, out_channels, stride=1,dilation=2):
	return nn.Conv2d(in_channels, out_channels, kernel_size=3, 
					 stride=stride, dilation=dilation, padding=2, bias=False)
# Residual block

def conv1x1(in_channels, out_channels, stride=2):
	return nn.Conv2d(in_channels, out_channels, kernel_size=1, 
					 stride=stride, padding=0, bias=False)

class double_conv(nn.Module):
	'''(conv => BN => ReLU) * 2'''
	def __init__(self, in_ch, out_ch):
		super(double_conv, self).__init__()
		self.conv = nn.Sequential(
			nn.Conv2d(in_ch, out_ch, 3, padding=1),
			nn.BatchNorm2d(out_ch,momentum=0.99),
			nn.ReLU(inplace=True),
			nn.Conv2d(out_ch, out_ch, 3, padding=1),
			nn.BatchNorm2d(out_ch,momentum=0.99),
			nn.ReLU(inplace=True)
		)

	def forward(self, x):
		x = self.conv(x)
		return x
	
class double_conv2(nn.Module):
	'''(conv => BN => ReLU) * 2'''
	def __init__(self, in_ch, out_ch):
		super(double_conv2, self).__init__()
		self.conv = nn.Sequential(
			nn.Conv2d(in_ch, out_ch, 3,stride=2, padding=1),
			nn.BatchNorm2d(out_ch,momentum=0.99),
			nn.ReLU(inplace=True),
			nn.Conv2d(out_ch, out_ch, 3, padding=1),
			nn.BatchNorm2d(out_ch,momentum=0.99),
			nn.ReLU(inplace=True)
		)

	def forward(self, x):
		x = self.conv(x)
		return x    

# class double_conv2(nn.Module):
# 	'''(conv => BN => ReLU) * 2'''
# 	def __init__(self, in_ch, out_ch):
# 		super(double_conv2, self).__init__()
# 		self.conv = nn.Sequential(
# 			nn.Conv2d(in_ch, out_ch, 4,stride=2, padding=1),
# 			nn.BatchNorm2d(out_ch,momentum=0.99),
# 			nn.ReLU(inplace=True),
# 			nn.Conv2d(out_ch, out_ch, 3, padding=1),
# 			nn.BatchNorm2d(out_ch,momentum=0.99),
# 			nn.ReLU(inplace=True)
# 		)

# 	def forward(self, x):
# 		x = self.conv(x)
# 		return x 

class resdouble_conv2(nn.Module):
	'''(conv => BN => ReLU) * 2'''
	def __init__(self, in_ch, out_ch):
		super(resdouble_conv2, self).__init__()
		self.conv = nn.Sequential(
			nn.Conv2d(in_ch, out_ch, 3,stride=2, padding=1),
			nn.BatchNorm2d(out_ch,momentum=0.99),
			nn.ReLU(inplace=True)
		)
		self.resblock=ResidualBlock(out_ch,out_ch)

	def forward(self, x):
		x = self.resblock(self.conv(x))
		return x    
class dilresdouble_conv2(nn.Module):
	'''(conv => BN => ReLU) * 2'''
	def __init__(self, in_ch, out_ch):
		super(dilresdouble_conv2, self).__init__()
		self.conv = nn.Sequential(
			nn.Conv2d(in_ch, out_ch, 3,stride=2, padding=1),
			nn.BatchNorm2d(out_ch,momentum=0.99),
			nn.ReLU(inplace=True)
		)
		self.resblock=DilatedResidualBlock(out_ch,out_ch)

	def forward(self, x):
		x = self.resblock(self.conv(x))
		return x    
class resdouble_conv(nn.Module):
	'''(conv => BN => ReLU) * 2'''
	def __init__(self, in_ch, out_ch):
		super(resdouble_conv, self).__init__()
		self.conv = nn.Sequential(
			nn.Conv2d(in_ch, out_ch, 3, padding=1),
			nn.BatchNorm2d(out_ch,momentum=0.99),
			nn.ReLU(inplace=True)
		)
		self.resblock=ResidualBlock(out_ch,out_ch)

	def forward(self, x):
		x = self.resblock(self.conv(x))
		return x    
class dilresdouble_conv(nn.Module):
	'''(conv => BN => ReLU) * 2'''
	def __init__(self, in_ch, out_ch):
		super(dilresdouble_conv, self).__init__()
		self.conv = nn.Sequential(
			nn.Conv2d(in_ch, out_ch, 3, padding=1),
			nn.BatchNorm2d(out_ch,momentum=0.99),
			nn.ReLU(inplace=True)
		)
		self.resblock=DilatedResidualBlock(out_ch,out_ch)

	def forward(self, x):
		x = self.resblock(self.conv(x))
		return x
class inconv(nn.Module):
	def __init__(self, in_ch, out_ch):
		super(inconv, self).__init__()
		self.conv = double_conv(in_ch, out_ch)

	def forward(self, x):
		x = self.conv(x)
		return x


class down(nn.Module):
	def __init__(self, in_ch, out_ch):
		super(down, self).__init__()
		self.mpconv = nn.Sequential(
			double_conv2(in_ch, out_ch)
		)

	def forward(self, x):
		x = self.mpconv(x)
		return x

class resdown(nn.Module):
	def __init__(self, in_ch, out_ch):
		super(resdown, self).__init__()
		self.mpconv = nn.Sequential(
			resdouble_conv2(in_ch, out_ch)
		)

	def forward(self, x):
		x = self.mpconv(x)
		return x
class dilresdown(nn.Module):
	def __init__(self, in_ch, out_ch):
		super(dilresdown, self).__init__()
		self.mpconv = nn.Sequential(
			dilresdouble_conv2(in_ch, out_ch)
		)

	def forward(self, x):
		x = self.mpconv(x)
		return x
class up(nn.Module):
	def __init__(self, in_ch, out_ch, bilinear=False):
		super(up, self).__init__()

		if bilinear:
			self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
		else:
			self.up = nn.ConvTranspose2d(in_ch//2, in_ch//2, 2, stride=2)

		self.conv = double_conv(in_ch, out_ch)

	def forward(self, x1, x2):
		x1 = self.up(x1)
		diffX = x1.size()[2] - x2.size()[2]
		diffY = x1.size()[3] - x2.size()[3]
		x2 = F.pad(x2, (diffX // 2, int(diffX / 2),
						diffY // 2, int(diffY / 2)))
		x = torch.cat([x2, x1], dim=1)
		x = self.conv(x)
		return x

class resup(nn.Module):
	def __init__(self, in_ch, out_ch, bilinear=False):
		super(resup, self).__init__()

		if bilinear:
			self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
		else:
			self.up = nn.ConvTranspose2d(in_ch//2, in_ch//2, 2, stride=2)

		self.conv = resdouble_conv(in_ch, out_ch)

	def forward(self, x1, x2):
		x1 = self.up(x1)
		diffX = x1.size()[2] - x2.size()[2]
		diffY = x1.size()[3] - x2.size()[3]
		x2 = F.pad(x2, (diffX // 2, int(diffX / 2),
						diffY // 2, int(diffY / 2)))
		x = torch.cat([x2, x1], dim=1)
		x = self.conv(x)
		return x
class dilresup(nn.Module):
	def __init__(self, in_ch, out_ch, bilinear=False):
		super(dilresup, self).__init__()

		if bilinear:
			self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
		else:
			self.up = nn.ConvTranspose2d(in_ch//2, in_ch//2, 2, stride=2)

		self.conv = dilresdouble_conv(in_ch, out_ch)

	def forward(self, x1, x2):
		x1 = self.up(x1)
		diffX = x1.size()[2] - x2.size()[2]
		diffY = x1.size()[3] - x2.size()[3]
		x2 = F.pad(x2, (diffX // 2, int(diffX / 2),
						diffY // 2, int(diffY / 2)))
		x = torch.cat([x2, x1], dim=1)
		x = self.conv(x)
		return x
class upnocat(nn.Module):
	def __init__(self, in_ch, out_ch):
		super(upnocat, self).__init__()

		self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

		self.conv = double_conv(in_ch, out_ch)

	def forward(self, x):
		x = self.up(x)
		x = self.conv(x)
		return x
class resupnocat(nn.Module):
	def __init__(self, in_ch, out_ch):
		super(resupnocat, self).__init__()

		self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

		self.conv = resdouble_conv(in_ch, out_ch)

	def forward(self, x):
		x = self.up(x)
		x = self.conv(x)
		return x
class dilresupnocat(nn.Module):
	def __init__(self, in_ch, out_ch):
		super(dilresupnocat, self).__init__()

		self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

		self.conv = dilresdouble_conv(in_ch, out_ch)

	def forward(self, x):
		x = self.up(x)
		x = self.conv(x)
		return x

class outconv(nn.Module):
	def __init__(self, in_ch, out_ch):
		super(outconv, self).__init__()
		self.conv = nn.Conv2d(in_ch, out_ch, 3,padding=1)

	def forward(self, x):
		x = self.conv(x)
		return x

class UNet(nn.Module):
	def __init__(self, n_channels=1):
		super(UNet, self).__init__()
		self.inc = inconv(n_channels, 128)
		self.down1 = down(128, 256)
		self.down2 = down(256, 512)
		self.down3 = down(512, 1024)
		self.down4 = down(1024, 1024)
		self.up1 = up(2048, 512)
		self.up2 = up(1024, 256)
		self.up3 = up(512, 128)
		self.up4 = up(256, 128)
		self.outc = outconv(128, n_channels)
		self.bn=nn.BatchNorm2d(n_channels,momentum=0.99)

	def forward(self, x):
		x = self.bn((x))
		x1 = self.inc(x)
		x2 = self.down1(x1)
		x3 = self.down2(x2)
		x4 = self.down3(x3)
		x5 = self.down4(x4)
		x = self.up1(x5, x4)
		x = self.up2(x, x3)
		x = self.up3(x, x2)
		x = self.up4(x, x1)
		x = self.outc(x)
		return torch.sigmoid(x)

class UNetSymmetric(nn.Module):
	def __init__(self, opt, height, width, n_channels=3, n_filts = None, in_channels=None):
		super(UNetSymmetric, self).__init__()
		# print(height,'height')
		# print(width,'width')
		# print(n_channels,'n_channels')
		# print(n_filts,'n_filts')
		# print(in_channels,'in_channels')
		if n_filts is None:
			n_filts = opt.n_filts
		first_chan = n_channels if (in_channels is None) else in_channels
		self.inc = inconv(first_chan, n_filts)
		self.down1 = down(n_filts, int(2*n_filts))
		self.down2 = down(int(2*n_filts), int(4*n_filts))
		self.down3 = down(int(4*n_filts), int(8*n_filts))
		self.down4 = down(int(8*n_filts), int(8*n_filts))
		self.up1 = up(int(16*n_filts), int(4*n_filts),False)
		self.up2 = up(int(8*n_filts), int(2*n_filts),False)
		self.up3 = up(int(4*n_filts), n_filts,False)
		self.up4 = up(int(2*n_filts), n_filts,False)
		self.outc = outconv(n_filts, n_channels)
		# self.bn=nn.BatchNorm2d(n_channels,momentum=0.99)
		self.opt = opt
		self.padamtH = 0
		self.padamtW = 0
		self.height = height
		self.width = width
		if self.height%16 != 0:
			self.padamtH = int((np.ceil((self.height/16)) * 16) - self.height)
			print('Input Height is not multiple of 16. Needs Padding of:'+str(self.padamtH)+' pixels')

		if self.width%16 != 0:
			self.padamtW = int((np.ceil((self.width/16)) * 16) - self.width)
			print('Input Width is not multiple of 16. Needs Padding of:'+str(self.padamtW)+' pixels')

		self.padSize = (self.padamtW,0,self.padamtH,0)     
		if opt is not None:   
			self.useRGB = opt.useRGB
			self.estimateH = opt.sceneH
			self.estimateW = opt.sceneW

	def forward(self, x,psf, do_pad=True):
		# print(x.shape)
		if do_pad:
			x = F.pad(x,self.padSize)
		# self.interm = x
		x1 = self.inc(x)
		x2 = self.down1(x1)
		x3 = self.down2(x2)
		x4 = self.down3(x3)
		x5 = self.down4(x4)
		x = self.up1(x5, x4)
		x = self.up2(x, x3)
		x = self.up3(x, x2)
		x = self.up4(x, x1)
		x = self.outc(x)
		# print(x.shape)
		if do_pad:
			x = x[:,:,self.padamtH:,self.padamtW:]
		else:
			x = x[:,:,self.padamtH:,self.padamtW:]
			x = F.pad(x,self.padSize,mode='replicate')
		# print(x.shape)
		# x = torch.sigmoid(x)
		
		self.interm = x
		return x


class VanillaDecoder(nn.Module):
	def __init__(self, n_filts, input_size, rec_size, rec_channels, in_channels):
		super(VanillaDecoder, self).__init__()
	   
		self.fc1 = nn.Linear(input_size, 1024)
		self.bn1 = nn.BatchNorm1d(1024)
		self.inc = inconv(in_channels, n_filts)
		self.conv1 = double_conv(n_filts, int(n_filts//2))
		self.conv2 = double_conv(int(n_filts//2), int(n_filts//4))
		self.conv3 = double_conv(int(n_filts//4), int(n_filts//8))
		self.conv4 = double_conv(int(n_filts//8), int(n_filts//16))
		self.outc = outconv(int(n_filts//16), rec_channels)

		self.rec_size = rec_size

	def forward(self, x):
		
		x = F.relu(self.bn1(self.fc1(x)))
		x = x.reshape(-1,1,32,32)
		x1 = self.inc(x)
	  
		x1 = F.interpolate(x1,scale_factor=2,mode='bilinear',align_corners=True)
		x1 = self.conv1(x1)

		x1 = F.interpolate(x1,scale_factor=2,mode='bilinear',align_corners=True)
		x1 = self.conv2(x1)

		x1 = F.interpolate(x1,scale_factor=2,mode='bilinear',align_corners=True)
		x1 = self.conv3(x1)

		x1 = F.interpolate(x1,scale_factor=2,mode='bilinear',align_corners=True)
		x1 = self.conv4(x1)

		x1 = self.outc(x1)
		
		if self.rec_size != x1.shape[-2]:
			x1 = F.interpolate(x1,size=(self.rec_size,self.rec_size),mode='bilinear', align_corners=True)
		
		
		return x1




class UNetMeasurement(nn.Module):
	def __init__(self, opt, height, width, n_channels=3):
		super(UNetMeasurement, self).__init__()
		self.inc = inconv(n_channels, opt.n_filts)
		self.down1 = down(opt.n_filts, int(2*opt.n_filts))
		self.down2 = down(int(2*opt.n_filts), int(4*opt.n_filts))
		self.down3 = down(int(4*opt.n_filts), int(8*opt.n_filts))
		self.down4 = down(int(8*opt.n_filts), int(8*opt.n_filts))
		self.up1 = up(int(16*opt.n_filts), int(4*opt.n_filts))
		self.up2 = up(int(8*opt.n_filts), int(2*opt.n_filts))
		self.up3 = up(int(4*opt.n_filts), opt.n_filts)
		self.up4 = up(int(2*opt.n_filts), opt.n_filts)
		self.outc = outconv(opt.n_filts, n_channels)
		# self.bn=nn.BatchNorm2d(n_channels,momentum=0.99)
		self.opt = opt
		self.padamtH = 0
		self.padamtW = 0
		self.height = height
		self.width = width
		if self.height%16 != 0:
			self.padamtH = int((np.ceil((self.height/16)) * 16) - self.height)
			print('Input Height is not multiple of 16. Needs Padding of:'+str(self.padamtH)+' pixels')

		if self.width%16 != 0:
			self.padamtW = int((np.ceil((self.width/16)) * 16) - self.width)
			print('Input Width is not multiple of 16. Needs Padding of:'+str(self.padamtW)+' pixels')

		self.padSize = (self.padamtW,0,self.padamtH,0)        
		self.useRGB = opt.useRGB
		self.estimateH = opt.estimateH
		self.estimateW = opt.estimateW
		if opt.binning:
			self.estimateH = int((1/opt.bin_factor)*self.estimateH)
			self.estimateW = int((1/opt.bin_factor)*self.estimateW)

		if self.estimateH % 2 == 0:
			self.top_ = (self.height//2 - self.estimateH//2)
			self.bottom_ = (self.height//2 + self.estimateH//2)
		else:
			self.top_ = (self.height//2 - self.estimateH//2)
			self.bottom_ = (self.height//2 + self.estimateH//2) +1

		if self.estimateW % 2 == 0:
			self.left_ = (self.width//2 - self.estimateW//2)
			self.right_ = (self.width//2 + self.estimateW//2)
		else:
			self.left_ = (self.width//2 - self.estimateW//2)
			self.right_ = (self.width//2 + self.estimateW//2) +1

	


	def forward(self,x,psf):
		# print(x.shape)
		x = F.pad(x,self.padSize)
		# self.interm = x
		x1 = self.inc(x)
		x2 = self.down1(x1)
		x3 = self.down2(x2)
		x4 = self.down3(x3)
		x5 = self.down4(x4)
		x = self.up1(x5, x4)
		x = self.up2(x, x3)
		x = self.up3(x, x2)
		x = self.up4(x, x1)
		x = self.outc(x)
		# print(x.shape)
		x = x[:,:,self.padamtH:,self.padamtW:]
		out = x[:,:,self.top_:self.bottom_,self.left_:self.right_]
		out = F.relu(out)
		# print(x.shape)
		# x = torch.sigmoid(x)
		
		self.interm = out
		return out



import torch
import torch.nn as nn
import torch.nn.functional as F

BN_EPS = 1e-4


class ConvBnRelu2d(nn.Module):
	def __init__(self, in_channels, out_channels, kernel_size=(3, 3), padding=1):
		super(ConvBnRelu2d, self).__init__()
		self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
		self.bn = nn.BatchNorm2d(out_channels, eps=BN_EPS)
		self.relu = nn.ReLU(inplace=True)

	def forward(self, x):
		x = self.conv(x)
		x = self.bn(x)
		x = self.relu(x)
		return x


class StackEncoder(nn.Module):
	def __init__(self, x_channels, y_channels, kernel_size=(3, 3)):
		super(StackEncoder, self).__init__()
		padding = (kernel_size - 1) // 2
		self.encode = nn.Sequential(
			ConvBnRelu2d(x_channels, y_channels, kernel_size=kernel_size, padding=padding),
			ConvBnRelu2d(y_channels, y_channels, kernel_size=kernel_size, padding=padding),
		)

	def forward(self, x):
		x = self.encode(x)
		x_small = F.max_pool2d(x, kernel_size=2, stride=2)
		return x, x_small


class StackDecoder(nn.Module):
	def __init__(self, x_big_channels, x_channels, y_channels, kernel_size=3):
		super(StackDecoder, self).__init__()
		padding = (kernel_size - 1) // 2

		self.decode = nn.Sequential(
			ConvBnRelu2d(x_big_channels + x_channels, y_channels, kernel_size=kernel_size, padding=padding),
			ConvBnRelu2d(y_channels, y_channels, kernel_size=kernel_size, padding=padding),
			ConvBnRelu2d(y_channels, y_channels, kernel_size=kernel_size, padding=padding),
		)

	def forward(self, x, down_tensor):
		_, channels, height, width = down_tensor.size()
		x = F.upsample(x, size=(height, width), mode='bilinear')
		x = torch.cat([x, down_tensor], 1)
		x = self.decode(x)
		return x

	# 32x32
	
class UNet270480(nn.Module):
	def __init__(self, in_shape, opt):
		super(UNet270480, self).__init__()
		channels, height, width = in_shape

		self.down1 = StackEncoder(3, 24, kernel_size=3) ;# 256
		self.down2 = StackEncoder(24, 64, kernel_size=3)  # 128
		self.down3 = StackEncoder(64, 128, kernel_size=3)  # 64
		self.down4 = StackEncoder(128, 256, kernel_size=3)  # 32
		self.down5 = StackEncoder(256, 512, kernel_size=3)  # 16
		

		self.up5 = StackDecoder(512, 512, 256, kernel_size=3)  # 32
		self.up4 = StackDecoder(256, 256, 128, kernel_size=3)  # 64
		self.up3 = StackDecoder(128, 128, 64, kernel_size=3)  # 128
		self.up2 = StackDecoder(64, 64, 24, kernel_size=3)  # 256
		self.up1 = StackDecoder(24, 24, 24, kernel_size=3)  # 512
		self.classify = nn.Conv2d(24, 3, kernel_size=1, bias=True)


		self.center = nn.Sequential(ConvBnRelu2d(512, 512, kernel_size=3, padding=1))

		self.opt = opt
		self.padamtH = 0
		self.padamtW = 0
		if self.opt.fullH%16 != 0:
			self.padamtH = int((np.ceil((self.opt.fullH/16)) * 16) - self.opt.fullH)
			print('Input Height is not multiple of 16. Needs Padding of:'+str(self.padamtH)+' pixels')

		if self.opt.fullW%16 != 0:
			self.padamtW = int((np.ceil((self.opt.fullW/16)) * 16) - self.opt.fullW)
			print('Input Width is not multiple of 16. Needs Padding of:'+str(self.padamtW)+' pixels')

		self.padSize = (self.padamtW,0,self.padamtH,0)   
		
		self.estimateH = opt.estimateH
		self.estimateW = opt.estimateW  


	def forward(self, x,psf):
		x = F.pad(x,self.padSize)
		out = x; 
		down1, out = self.down1(out); 
		down2, out = self.down2(out); 
		down3, out = self.down3(out); 
		down4, out = self.down4(out); 
		down5, out = self.down5(out); 

		out = self.center(out)
		out = self.up5(out, down5); 
		out = self.up4(out, down4); 
		out = self.up3(out, down3); 
		out = self.up2(out, down2); 
		out = self.up1(out, down1); 

		out = self.classify(out); 
		out = torch.squeeze(out, dim=1); 
		out = out[:,:,self.opt.cropHeight//2 - self.estimateH//2:self.opt.cropHeight//2 + self.estimateH//2,
		self.opt.cropWidth//2 - self.estimateW//2:self.opt.cropWidth//2 + self.estimateW//2]
		out_max = out.reshape(out.size(0), -1).max(1)[0].reshape(-1, 1, 1, 1)		
		out = F.relu(out)
				#out = out/(out_max + 1e-7)  
		#out = torch.sigmoid(out)
		self.interm = out
		return out,out
