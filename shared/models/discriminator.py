
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def swish(x):
	return x * torch.sigmoid(x)


# class Discriminator(nn.Module):
# 	def __init__(self,in_channels=3):
# 		super(Discriminator, self).__init__()
# 		self.conv2 = nn.Conv2d(in_channels, 32, 3, stride=2, padding=1)
# 		# self.bn2 = nn.InstanceNorm2d(32)
# 		self.bn2 = nn.SyncBatchNorm(32)
# 		self.conv4 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
# 		# self.bn4 = nn.InstanceNorm2d(64)
# 		self.bn4 = nn.SyncBatchNorm(64)
# 		self.conv6 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
# 		# self.bn6 = nn.InstanceNorm2d(128)
# 		self.bn6 = nn.SyncBatchNorm(128)
# 		self.conv9 = nn.Conv2d(128, 1, 1, stride=1, padding=1)

# 	def forward(self, x):
# 		x = self.conv2(x)
# 		x = self.bn2(x)
# 		x = F.silu(x)
# 		x = self.conv4(x)
# 		x = self.bn4(x)
# 		x = F.silu(x)
# 		x = self.conv6(x)
# 		x = self.bn6(x)
# 		x = F.silu(x)
# 		x = self.conv9(x)
# 		xvg = F.avg_pool2d(x, x.size()[2:])
# 		y = torch.sigmoid(xvg).reshape(xvg.size()[0], -1)
# 		return y


class Discriminator(nn.Module):
	def __init__(self):
		super(Discriminator, self).__init__()
		self.conv2 = nn.Conv2d(3, 32, 3, stride=2, padding=1)
		self.bn2 = nn.BatchNorm2d(32)
		self.conv4 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
		self.bn4 = nn.BatchNorm2d(64)
		self.conv6 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
		self.bn6 = nn.BatchNorm2d(128)
		self.conv9 = nn.Conv2d(128, 1, 1, stride=1, padding=1)

	def forward(self, x):
		x = swish(self.bn2(self.conv2(x)))
		x = swish(self.bn4(self.conv4(x)))
		x = swish(self.bn6(self.conv6(x)))
		x = self.conv9(x)
		return F.sigmoid(F.avg_pool2d(x, x.size()[2:])).view(x.size()[0], -1)


class FGenDiscriminator(nn.Module):
    def __init__(self, args):
        super(FGenDiscriminator, self).__init__()

        self.args = args

        self.disc = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_channels=64, num_groups=args.num_groups),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_channels=128, num_groups=args.num_groups),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_channels=128, num_groups=args.num_groups),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(128, 1, kernel_size=1),
        )

    def forward(self, img):
        pred = F.sigmoid(self.disc(img))[:,:,0,0]
        return pred


class FCDiscriminator(nn.Module):
	def __init__(self,psfH):
		super(FCDiscriminator, self).__init__()
		self.fc1 = nn.Linear(psfH, 256)
		self.bn1 = nn.BatchNorm1d(256)
		self.fc2 = nn.Linear(256, 128)
		self.bn2 = nn.BatchNorm1d(128)
		self.fc3 = nn.Linear(128, 64)
		self.bn3 = nn.BatchNorm1d(64)
		self.fc4 = nn.Linear(64, 8)
		self.bn4 = nn.BatchNorm1d(8)
		self.fc5 = nn.Linear(8,1)


	def forward(self, x):
		x = self.fc1(x)
		x = self.bn1(x)
		x = F.silu(x)
		x = self.fc2(x)
		x = self.bn2(x)
		x = F.silu(x)
		x = self.fc3(x)
		x = self.bn3(x)
		x = F.silu(x)
		x = self.fc4(x)
		x = self.bn4(x)
		x = F.silu(x)
		x = self.fc5(x)
		y = torch.sigmoid(x)
		
		return y