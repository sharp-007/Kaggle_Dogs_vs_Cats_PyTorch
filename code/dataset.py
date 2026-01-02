import os
import random
from PIL import Image
import torch.utils.data as data
import numpy as np 
import torchvision.transforms as transforms

class DogCat(data.Dataset):
	def __init__(self,root,transform=None,train=True,test=False):
		self.test=test
		self.train=train
		self.transform=transform
		imgs=[os.path.join(root,img)for img in os.listdir(root)]

		# test1: data/test1/8973.jpg
		# train: data/train/cat.10004.jpg

		if self.test:
			# 使用 os.path.basename 和 os.path.sep 确保跨平台兼容
			imgs=sorted(imgs,key=lambda x: int(os.path.basename(x).split('.')[-2]))
		else:
			imgs=sorted(imgs,key=lambda x: int(x.split('.')[-2]))

		imgs_num=len(imgs)
		
		if self.test:
			self.imgs=imgs
		else:
			random.shuffle(imgs)
			if self.train:
				self.imgs=imgs[:int(0.7*imgs_num)]
			else:
				self.imgs=imgs[int(0.7*imgs_num):]
				
	def __getitem__(self,index):
		img_path=self.imgs[index]
		if self.test:
			# 使用 os.path.basename 确保跨平台兼容
			label=int(os.path.basename(img_path).split('.')[-2])
		else:
			# 使用 os.path.basename 确保跨平台兼容
			filename=os.path.basename(img_path)
			label=1 if 'dog' in filename else 0
		data=Image.open(img_path)
		data=self.transform(data)
		return data,label
	def __len__(self):
		return len(self.imgs)

