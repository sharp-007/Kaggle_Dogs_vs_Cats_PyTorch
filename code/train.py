import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
from torch.optim.lr_scheduler import *
import torchvision.transforms as transforms
import numpy as np 
import os
import argparse
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import random

from models import resnet101
from dataset import DogCat

def main():
	parser=argparse.ArgumentParser()
	parser.add_argument('--num_workers',type=int,default=8)
	parser.add_argument('--batchSize',type=int,default=64)
	parser.add_argument('--nepoch',type=int,default=5)
	parser.add_argument('--lr',type=float,default=0.001)
	parser.add_argument('--gpu',type=str,default='0')
	parser.add_argument('--log_dir',type=str,default='../results/logs/tensorboard/train',help='TensorBoard log directory')
	parser.add_argument('--no_eval_after_train',action='store_true',help='Skip evaluation after training')
	parser.add_argument('--num_samples',type=int,default=16,help='Number of random samples to visualize')
	parser.add_argument('--early_stop',action='store_true',default=True,help='Enable early stopping based on validation loss')
	parser.add_argument('--patience',type=int,default=2,help='Number of epochs with no improvement after which training will be stopped')
	parser.add_argument('--min_delta',type=float,default=0.001,help='Minimum change in validation loss to qualify as an improvement')
	opt=parser.parse_args()
	print(opt)

	# 自动选择设备，避免非 CUDA 环境直接报错
	use_cuda=torch.cuda.is_available()
	device=torch.device("cuda" if use_cuda else "cpu")
	if use_cuda:
		os.environ["CUDA_VISIBLE_DEVICES"]=opt.gpu
	
	# 确保 TensorBoard 日志目录存在
	os.makedirs(opt.log_dir,exist_ok=True)
	print(f"TensorBoard 日志将保存到: {opt.log_dir}")

	transform_train=transforms.Compose([
		transforms.Resize((256,256)),
		transforms.RandomCrop((224,224)),
		transforms.RandomHorizontalFlip(),
		transforms.ToTensor(),
		transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
	])

	transform_val=transforms.Compose([ 
		transforms.Resize((224,224)),
		transforms.ToTensor(),
		transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
	])
	
	# 用于可视化原始图片的transform（不归一化）
	transform_vis = transforms.Compose([
		transforms.Resize((224, 224)),
		transforms.ToTensor(),
	])

	# 设置随机种子确保划分可复现
	import random
	random.seed(42)
	torch.manual_seed(42)
	# 创建训练集（70%）和验证集（30%）
	# 注意：由于 DogCat 每次初始化都会重新打乱，需要确保两次调用使用相同的随机状态
	trainset=DogCat('../data/train',transform=transform_train,train=True)
	# 重置随机种子以确保验证集从相同的打乱状态中取后30%
	random.seed(42)
	torch.manual_seed(42)
	valset=DogCat('../data/train',transform=transform_val,train=False)
	trainloader=torch.utils.data.DataLoader(
		trainset,
		batch_size=opt.batchSize,
		shuffle=True,
		num_workers=opt.num_workers
	)
	valloader=torch.utils.data.DataLoader(
		valset,
		batch_size=opt.batchSize,
		shuffle=False,
		num_workers=opt.num_workers
	)

	model=resnet101(pretrained=True)
	model.fc=nn.Linear(2048,2)
	model=model.to(device)
	optimizer=torch.optim.SGD(model.parameters(),lr=opt.lr,momentum=0.9,weight_decay=5e-4)
	scheduler=StepLR(optimizer,step_size=3)
	criterion=nn.CrossEntropyLoss().to(device)

	writer=SummaryWriter(opt.log_dir)
	global_step=0
	
	# 跟踪最佳验证结果
	best_val_acc=0.0
	best_epoch=0
	best_val_loss=float('inf')
	ckp_dir='../results'
	os.makedirs(ckp_dir,exist_ok=True)
	
	# 早停相关变量
	early_stop_counter=0
	val_loss_history=[]

	def train(epoch):
		nonlocal global_step
		print('\nEpoch: %d' % epoch)
		model.train()
		running_loss=0.0
		total=0
		correct=0
		for batch_idx,(img,label) in enumerate(trainloader):
			image=Variable(img.to(device))
			label=Variable(label.to(device))
			optimizer.zero_grad()
			out=model(image)
			loss=criterion(out,label)
			loss.backward()
			optimizer.step()
			running_loss+=loss.item()
			
			# 计算训练准确率
			_,predicted=torch.max(out.data,1)
			total+=image.size(0)
			correct+=predicted.eq(label).sum().item()
			
			writer.add_scalar('train/loss',loss.item(),global_step)
			global_step+=1
			if batch_idx % 10 == 0:
				print("Epoch:%d [%d/%d] loss:%f" %(epoch,batch_idx,len(trainloader),loss.item()))
		avg_loss=running_loss/len(trainloader) if len(trainloader)>0 else 0
		train_acc=correct/total if total>0 else 0
		writer.add_scalar('train/epoch_loss',avg_loss,epoch)
		writer.add_scalar('train/epoch_acc',train_acc,epoch)
		print(f"训练准确率: {train_acc:.4f}")

	def val(epoch):
		nonlocal best_val_acc,best_epoch,best_val_loss,early_stop_counter,val_loss_history
		print("\nValidation Epoch: %d" %epoch)
		model.eval()
		total=0
		correct=0
		val_loss=0.0
		with torch.no_grad():
			for batch_idx,(img,label) in enumerate(valloader):
				image=Variable(img.to(device))
				label=Variable(label.to(device))
				out=model(image)
				_,predicted=torch.max(out.data,1)
				total+=image.size(0)
				correct+=predicted.eq(label).sum().item()
				val_loss+=criterion(out,label).item()
		acc=correct/total if total>0 else 0
		avg_val_loss=val_loss/len(valloader) if len(valloader)>0 else 0
		print(f"验证准确率: {acc:.4f}, 验证损失: {avg_val_loss:.4f}")
		writer.add_scalar('val/acc',acc,epoch)
		writer.add_scalar('val/loss',avg_val_loss,epoch)
		
		# 保存最佳模型（基于验证准确率）
		if acc>best_val_acc:
			best_val_acc=acc
			best_epoch=epoch
			best_model_path=os.path.join(ckp_dir,'best_model.pth')
			torch.save(model.state_dict(),best_model_path)
			print(f"✓ 发现更好的模型！验证准确率: {acc:.4f} -> 已保存到 {best_model_path}")
			writer.add_scalar('val/best_acc',best_val_acc,epoch)
		
		# 早停检查（基于验证损失）
		if opt.early_stop:
			val_loss_history.append(avg_val_loss)
			# 检查是否有改善
			if avg_val_loss<best_val_loss-opt.min_delta:
				best_val_loss=avg_val_loss
				early_stop_counter=0
				print(f"✓ 验证损失改善: {avg_val_loss:.4f} (最佳: {best_val_loss:.4f})")
			else:
				early_stop_counter+=1
				print(f"验证损失未改善 ({early_stop_counter}/{opt.patience})")
				
			# 记录早停计数器到TensorBoard
			writer.add_scalar('train/early_stop_counter',early_stop_counter,epoch)
			
			return early_stop_counter>=opt.patience
		return False

	# 训练循环（带早停）
	for epoch in range(opt.nepoch):
		train(epoch)
		should_stop=val(epoch)
		scheduler.step()
		
		# 早停检查
		if opt.early_stop and should_stop:
			print("\n" + "="*60)
			print(f"早停触发！验证损失在 {opt.patience} 个 epoch 内未改善")
			print(f"训练提前结束于 Epoch {epoch+1}/{opt.nepoch}")
			print("="*60)
			break
	
	# 保存最后一个epoch的模型
	last_model_path=os.path.join(ckp_dir,'model.pth')
	torch.save(model.state_dict(),last_model_path)
	print(f"\n最后一个epoch的模型已保存到: {last_model_path}")
	
	# 输出最佳结果
	print("\n" + "="*60)
	print("训练完成！")
	print(f"最佳验证准确率: {best_val_acc:.4f} (Epoch {best_epoch})")
	best_model_path=os.path.join(ckp_dir,'best_model.pth')
	if os.path.exists(best_model_path):
		print(f"最佳模型权重已保存到: {best_model_path}")
		file_size=os.path.getsize(best_model_path)/(1024*1024)  # MB
		print(f"文件大小: {file_size:.2f} MB")
	
	# ========== 训练后评估 ==========
	# 默认进行评估，除非明确指定 --no_eval_after_train
	if not opt.no_eval_after_train:
		print("\n" + "="*60)
		print("开始对验证集进行详细评估...")
		
		# 使用最佳模型进行评估
		if os.path.exists(os.path.join(ckp_dir,'best_model.pth')):
			print("加载最佳模型进行评估...")
			model.load_state_dict(torch.load(os.path.join(ckp_dir,'best_model.pth'),map_location=device))
		
		# 计算详细指标
		all_predictions=[]
		all_true_labels=[]
		val_loss=0.0
		
		model.eval()
		with torch.no_grad():
			for batch_idx,(img,label) in enumerate(valloader):
				image=Variable(img.to(device))
				label=Variable(label.to(device))
				out=model(image)
				_,predicted=torch.max(out.data,1)
				all_predictions.extend(predicted.cpu().numpy().tolist())
				all_true_labels.extend(label.cpu().numpy().tolist())
				val_loss+=criterion(out,label).item()
		
		all_predictions=np.array(all_predictions)
		all_true_labels=np.array(all_true_labels)
		avg_val_loss=val_loss/len(valloader) if len(valloader)>0 else 0
		
		# 计算指标
		accuracy=accuracy_score(all_true_labels,all_predictions)
		precision=precision_score(all_true_labels,all_predictions,average='weighted')
		recall=recall_score(all_true_labels,all_predictions,average='weighted')
		f1=f1_score(all_true_labels,all_predictions,average='weighted')
		
		# 各类别的指标
		precision_per_class=precision_score(all_true_labels,all_predictions,average=None)
		recall_per_class=recall_score(all_true_labels,all_predictions,average=None)
		f1_per_class=f1_score(all_true_labels,all_predictions,average=None)
		
		# 计算混淆矩阵
		cm=confusion_matrix(all_true_labels,all_predictions)
		
		# 记录到 TensorBoard
		writer.add_scalar('metrics/accuracy',accuracy,opt.nepoch)
		writer.add_scalar('metrics/precision_weighted',precision,opt.nepoch)
		writer.add_scalar('metrics/recall_weighted',recall,opt.nepoch)
		writer.add_scalar('metrics/f1_weighted',f1,opt.nepoch)
		writer.add_scalar('metrics/val_loss',avg_val_loss,opt.nepoch)
		writer.add_scalar('metrics/precision_cat',precision_per_class[0],opt.nepoch)
		writer.add_scalar('metrics/recall_cat',recall_per_class[0],opt.nepoch)
		writer.add_scalar('metrics/f1_cat',f1_per_class[0],opt.nepoch)
		writer.add_scalar('metrics/precision_dog',precision_per_class[1],opt.nepoch)
		writer.add_scalar('metrics/recall_dog',recall_per_class[1],opt.nepoch)
		writer.add_scalar('metrics/f1_dog',f1_per_class[1],opt.nepoch)
		
		# 打印结果
		print("\n评估结果（验证集）:")
		print(f"  准确率 (Accuracy): {accuracy:.4f}")
		print(f"  加权精确率 (Precision): {precision:.4f}")
		print(f"  加权召回率 (Recall): {recall:.4f}")
		print(f"  加权F1值 (F1-Score): {f1:.4f}")
		print(f"  验证损失 (Loss): {avg_val_loss:.4f}")
		print(f"\n各类别指标:")
		print(f"  猫 (Cat):")
		print(f"    精确率: {precision_per_class[0]:.4f}")
		print(f"    召回率: {recall_per_class[0]:.4f}")
		print(f"    F1值: {f1_per_class[0]:.4f}")
		print(f"  狗 (Dog):")
		print(f"    精确率: {precision_per_class[1]:.4f}")
		print(f"    召回率: {recall_per_class[1]:.4f}")
		print(f"    F1值: {f1_per_class[1]:.4f}")
		print(f"\n混淆矩阵:")
		print(f"          Predicted")
		print(f"          Cat  Dog")
		print(f"True Cat   {cm[0,0]:4d} {cm[0,1]:4d}")
		print(f"     Dog   {cm[1,0]:4d} {cm[1,1]:4d}")
		
		# 可视化混淆矩阵
		print("\n绘制混淆矩阵...")
		fig,ax=plt.subplots(figsize=(8,6))
		im=ax.imshow(cm,interpolation='nearest',cmap=plt.cm.Blues)
		ax.figure.colorbar(im,ax=ax)
		ax.set(xticks=np.arange(cm.shape[1]),
		       yticks=np.arange(cm.shape[0]),
		       xticklabels=['Cat','Dog'],
		       yticklabels=['Cat','Dog'],
		       title='Confusion Matrix',
		       ylabel='True Label',
		       xlabel='Predicted Label')
		
		# 添加数值标注
		thresh=cm.max()/2.
		for i in range(cm.shape[0]):
			for j in range(cm.shape[1]):
				ax.text(j,i,format(cm[i,j],'d'),
				       ha="center",va="center",
				       color="white" if cm[i,j]>thresh else "black")
		
		plt.tight_layout()
		writer.add_figure('visualization/confusion_matrix',fig,opt.nepoch)
		plt.close(fig)
		print("混淆矩阵已保存到 TensorBoard")
		
		# 随机选择图片可视化
		print("\n随机选择图片进行可视化...")
		valset_vis=DogCat('../data/train',transform=transform_vis,train=False,test=False)
		valloader_vis=torch.utils.data.DataLoader(valset_vis,batch_size=opt.batchSize,shuffle=False,num_workers=0)
		
		all_vis_images=[]
		all_vis_predictions=[]
		all_vis_probs_list=[]
		all_vis_true_labels=[]
		
		with torch.no_grad():
			for idx,(image,label) in enumerate(valloader_vis):
				image_tensor=Variable(image.to(device))
				out=model(image_tensor)
				probs=torch.softmax(out,dim=1)
				_,predicted=torch.max(out.data,1)
				
				# 反归一化图片用于显示
				mean=torch.tensor([0.485,0.456,0.406]).view(3,1,1)
				std=torch.tensor([0.229,0.224,0.225]).view(3,1,1)
				image_denorm=image*std+mean
				image_denorm=torch.clamp(image_denorm,0,1)
				
				all_vis_images.append(image_denorm.cpu())
				all_vis_predictions.extend(predicted.cpu().numpy().tolist())
				all_vis_probs_list.extend(probs.cpu().numpy().tolist())
				all_vis_true_labels.extend(label.numpy().tolist())
		
		# 合并所有图片
		all_vis_images=torch.cat(all_vis_images,dim=0)
		
		# 随机选择样本
		num_samples=min(opt.num_samples,len(all_vis_images))
		sample_indices=random.sample(range(len(all_vis_images)),num_samples)
		
		selected_images=all_vis_images[sample_indices]
		selected_predictions=[all_vis_predictions[i] for i in sample_indices]
		selected_probs=[all_vis_probs_list[i] for i in sample_indices]
		selected_true_labels=[all_vis_true_labels[i] for i in sample_indices]
		
		# 创建可视化网格
		num_cols=4
		num_rows=(num_samples+num_cols-1)//num_cols
		
		fig,axes=plt.subplots(num_rows,num_cols,figsize=(16,4*num_rows))
		axes=axes.flatten() if num_samples>1 else [axes]
		
		class_names=['Cat','Dog']
		
		for idx in range(num_samples):
			ax=axes[idx]
			img=selected_images[idx].permute(1,2,0).numpy()
			pred=selected_predictions[idx]
			true_label=selected_true_labels[idx]
			prob=selected_probs[idx]
			
			ax.imshow(img)
			ax.axis('off')
			
			# 显示预测结果和置信度
			pred_class=class_names[pred]
			true_class=class_names[true_label]
			confidence=prob[pred]*100
			cat_prob=prob[0]*100
			dog_prob=prob[1]*100
			
			# 判断预测是否正确
			is_correct=pred==true_label
			color='green' if is_correct else 'red'
			title=f"True: {true_class}\nPred: {pred_class} {'✓' if is_correct else '✗'}\nConf: {confidence:.1f}%\nCat: {cat_prob:.1f}% Dog: {dog_prob:.1f}%"
			ax.set_title(title,fontsize=10,color=color)
		
		# 隐藏多余的子图
		for idx in range(num_samples,len(axes)):
			axes[idx].axis('off')
		
		plt.tight_layout()
		writer.add_figure('visualization/random_samples',fig,opt.nepoch)
		plt.close(fig)
		
		print(f"已随机选择 {num_samples} 张图片进行可视化")
		print("可视化结果已保存到 TensorBoard")
	
	# 关闭 TensorBoard writer 并提示
	writer.close()
	print("\n" + "="*60)
	print("训练和评估完成！")
	print(f"TensorBoard 日志已保存到: {opt.log_dir}")
	print(f"查看训练过程: tensorboard --logdir {opt.log_dir}")
	print(f"最佳模型已保存到: {os.path.join(ckp_dir,'best_model.pth')}")
	print("="*60)


if __name__ == '__main__':
	# Windows 需要 main 保护以使用多进程 DataLoader
	# 若仍遇到多进程问题，可将 num_workers 设置为 0
	main()
