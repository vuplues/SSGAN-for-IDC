# %matplotlib inline
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.utils as vutils
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc

# ====================== 全局配置 ======================
manualSeed = 999
print("Random Seed: ", manualSeed)
random.seed(manualSeed)
torch.manual_seed(manualSeed)
torch.use_deterministic_algorithms(True)

dataroot = "../数据集/archive"
workers = 0
batch_size = 64
image_size = 50
nc = 3
nz = 128
num_epochs = 50
# WGAN-GP 超参
lr = 0.00005
beta1 = 0.0
ngpu = 1
lambda_gp = 3          # 标准梯度惩罚系数
# 分类损失权重（正样本加权）
cls_weight = torch.tensor([1.0, 2.0])  # 恶性类权重更高

# gan_loss_weight = 0.05
cls_loss_weight_d = 1.6
# 无监督(对抗)损失权重，控制辅助任务强度
unsup_weight = 0.08

sample_num=30000
# 划分比例
test_ratio = 0.2
val_ratio_in_train = 0.125  # 最终7:1:2

# 早停参数
best_val_bac = 0.0
patience = 12
early_stop_counter = 0

# --------------- 【初始学习率：重点修改这里】---------------
lr_D = 2e-4    # 判别器 D 初始学习率（主任务，偏大）
lr_G = 1e-4    # 生成器 G 初始学习率（辅助任务，偏小）

# 生成器一致性正则化系数（让生成图像的分类熵最小化）
consistency_weight = 0

# ====================== 权重初始化 ======================
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

# ====================== 自定义数据集类 ======================
class BreastDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        for patient_id in os.listdir(root_dir):
            patient_dir = os.path.join(root_dir, patient_id)
            if not os.path.isdir(patient_dir):
                continue
            for label_str in ["0", "1"]:
                label_dir = os.path.join(patient_dir, label_str)
                if not os.path.exists(label_dir):
                    continue
                for img_name in os.listdir(label_dir):
                    if img_name.endswith((".png", ".jpg")):
                        self.image_paths.append(os.path.join(label_dir, img_name))
                        self.labels.append(int(label_str))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

# ====================== 生成器 ======================
class Generator(nn.Module):
    def __init__(self, ngpu):
        super(Generator, self).__init__()
        self.ngpu = ngpu
        self.fc = nn.Linear(nz, 16 * 16 * 256)
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ReLU(inplace=True)

        )
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(128,64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)  # 新增轻量Dropout
        )
        # 1. 插值缩放到 50×50（替代自适应池化，梯度比池化更平滑）
        self.interp = nn.Upsample(size=(50, 50), mode='bilinear', align_corners=False)
        # 2. 卷积补特征，抵消插值带来的模糊
        self.refine_conv = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        self.out_conv = nn.Conv2d(64, nc, kernel_size=3, stride=1, padding=1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        b = x.size(0)
        x = x.view(b, -1)
        x = self.fc(x)
        x = x.view(b, 256, 16, 16)
        x = self.deconv1(x)
        x = self.deconv2(x)
        x=self.interp(x)
        x = self.refine_conv(x)
        x = self.out_conv(x)
        return self.tanh(x)

# ====================== CBAM注意力模块 ======================
class CBAM(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // 16, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // 16, channel, 1, bias=False)
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        residual = x
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        ca_weight = self.sigmoid(avg_out + max_out)
        x = x * ca_weight
        avg_sp = torch.mean(x, dim=1, keepdim=True)
        max_sp, _ = torch.max(x, dim=1, keepdim=True)
        sp_in = torch.cat([avg_sp, max_sp], dim=1)
        sa_weight = self.sigmoid(self.spatial_conv(sp_in))
        x = x * sa_weight
        out = residual + x
        return out

# ====================== 判别器（保持不变）======================
class Discriminator(nn.Module):
    def __init__(self, ngpu):
        super().__init__()
        self.ngpu = ngpu
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.01),
            CBAM(64)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.01),
            CBAM(128)
        )
        self.gan_conv = nn.Sequential(
            nn.Conv2d(128, 256, 3, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.01)
        )
        self.cls_conv = nn.Sequential(
            nn.Conv2d(128, 256, 3, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.01)
        )
        self.drop = nn.Dropout(0.45)
        feat_dim = 256 * 4 * 4
        self.fc_gan = nn.Linear(feat_dim, 1)
        self.fc_cls = nn.Linear(feat_dim, 2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        share_feat = self.conv3(x)
        x_gan = self.gan_conv(share_feat)
        x_cls = self.cls_conv(share_feat)
        x_gan = x_gan.flatten(1)
        x_cls = x_cls.flatten(1)
        x_gan = self.drop(x_gan)
        x_cls = self.drop(x_cls)
        out_gan = self.fc_gan(x_gan)
        out_cls = self.fc_cls(x_cls)
        return out_gan, out_cls

# ====================== 梯度惩罚函数 ======================
def compute_gradient_penalty(D, real_samples, fake_samples, device):
    b = real_samples.size(0)
    alpha = torch.rand(b, 1, 1, 1, device=device)
    interpolates = alpha * real_samples + (1 - alpha) * fake_samples
    interpolates.requires_grad = True
    d_score, _ = D(interpolates)
    d_score = d_score.view(-1)
    grad = torch.autograd.grad(outputs=d_score.sum(), inputs=interpolates,
                               create_graph=True, retain_graph=True, only_inputs=True)[0]
    grad_norm = grad.norm(2, dim=(1, 2, 3))
    gp_loss = ((grad_norm - 1.0) ** 2).mean()
    return gp_loss

# ====================== 指标计算 ======================
def calc_metrics(preds, labels):
    tp = ((preds == 1) & (labels == 1)).sum().item()
    tn = ((preds == 0) & (labels == 0)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()
    total = tp + tn + fp + fn
    recall0 = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    recall1 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    bac = (recall0 + recall1) / 2.0
    acc = (tp + tn) / total if total > 0 else 0.0

    recall = recall1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return bac, acc, precision, f1,recall

# ====================== 主程序 ======================
if __name__ == '__main__':
    # 数据增强修改，去掉容易引入伪影的操作
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),0.5)
    ])

    full_dataset = BreastDataset(root_dir=dataroot, transform=transform)
    print(f"数据集总样本数: {len(full_dataset)}")

    # 均衡采样
    all_labels = full_dataset.labels
    label_count = Counter(all_labels)
    print("原数据集类别分布:", label_count)
    min_cnt = min(label_count[0], label_count[1])
    per_cls = min(sample_num, min_cnt)
    idx0 = [i for i, lab in enumerate(all_labels) if lab == 0]
    idx1 = [i for i, lab in enumerate(all_labels) if lab == 1]
    idx0 = np.random.choice(idx0, per_cls, replace=False)
    idx1 = np.random.choice(idx1, per_cls, replace=False)
    select_idx = np.concatenate([idx0, idx1])
    np.random.shuffle(select_idx)
    print(f"✅ 均衡采样完成！每类抽取 {per_cls} 张，总{len(select_idx)}")

    # 划分数据集
    label_sub = [full_dataset.labels[i] for i in select_idx]
    trainval_idx, test_idx = train_test_split(select_idx, test_size=test_ratio, random_state=manualSeed,
                                              stratify=label_sub)
    label_tv = [full_dataset.labels[i] for i in trainval_idx]
    train_idx, val_idx = train_test_split(trainval_idx, test_size=val_ratio_in_train, random_state=manualSeed,
                                          stratify=label_tv)

    train_set = Subset(full_dataset, train_idx)
    val_set = Subset(full_dataset, val_idx)
    test_set = Subset(full_dataset, test_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=workers)

    print(f"训练:{len(train_set)} 验证:{len(val_set)} 测试:{len(test_set)}")

    device = torch.device("cuda:0" if torch.cuda.is_available() and ngpu > 0 else "cpu")
    print("Using device:", device)

    netG = Generator(ngpu).to(device)
    netG.apply(weights_init)
    netD = Discriminator(ngpu).to(device)
    netD.apply(weights_init)

    # 分类损失（带类别权重）
    loss_cls = nn.CrossEntropyLoss(weight=cls_weight.to(device))

    fixed_noise = torch.randn(64, nz, 1, 1, device=device)

    #优化器
    opt_D = optim.AdamW(netD.parameters(), lr=lr_D, betas=(beta1, 0.999), weight_decay=1e-5)
    optimizerG = optim.AdamW(netG.parameters(), lr=lr_G, betas=(beta1, 0.999), weight_decay=1e-5)
    # 学习率调度器 StepLR
    scheduler_D = optim.lr_scheduler.StepLR(opt_D, step_size=10, gamma=0.7)
    scheduler_G = optim.lr_scheduler.StepLR(optimizerG, step_size=10, gamma=0.7)


    img_list = []
    G_losses = []
    D_losses = []
    # 记录指标
    tr_bac_list, tr_acc_list, tr_pre_list, tr_f1_list = [], [], [], []
    val_bac_list, val_acc_list, val_pre_list, val_f1_list = [], [], [], []
    test_bac_list, test_acc_list, test_pre_list, test_f1_list = [], [], [], []
    tr_recall_list = []
    val_recall_list = []
    test_recall_list = []
    iters = 0
    start_epoch = 0

    # 断点续训（可选）
    if os.path.exists("checkpoint.pth"):
        ckpt = torch.load("checkpoint.pth", map_location=device)
        netD.load_state_dict(ckpt["netD"])
        netG.load_state_dict(ckpt["netG"])
        opt_D.load_state_dict(ckpt["opt_D"])
        optimizerG.load_state_dict(ckpt["optG"])
        start_epoch = ckpt["epoch"] + 1
        best_val_bac = ckpt["best_val_bac"]
        early_stop_counter = ckpt["early_stop_counter"]

        # 容错读取，旧断点不存在则初始化为空列表
        tr_bac_list = ckpt.get("tr_bac_list", [])
        val_bac_list = ckpt.get("val_bac_list", [])
        test_bac_list = ckpt.get("test_bac_list", [])

        tr_acc_list = ckpt.get("tr_acc_list", [])
        tr_pre_list = ckpt.get("tr_pre_list", [])
        tr_f1_list = ckpt.get("tr_f1_list", [])

        val_acc_list = ckpt.get("val_acc_list", [])
        val_pre_list = ckpt.get("val_pre_list", [])
        val_f1_list = ckpt.get("val_f1_list", [])

        test_acc_list = ckpt.get("test_acc_list", [])
        test_pre_list = ckpt.get("test_pre_list", [])
        test_f1_list = ckpt.get("test_f1_list", [])

        print(f"\n✅ 载入断点，从Epoch {start_epoch + 1}继续\n")
    print("开始训练...")
    try:

        for epoch in range(start_epoch, num_epochs):
            netD.train()
            netG.train()
            all_preds, all_labs = [], []

            for _, data in enumerate(train_loader):
                real_img, real_label = data
                real_img, real_label = real_img.to(device), real_label.to(device)
                b = real_img.size(0)
                noise = torch.randn(b, nz, 1, 1, device=device)

                # ========== 生成假样本 ==========
                fake_img = netG(noise)

                # ========== 判别器前向 ==========
                out_gan_r, out_cls_r = netD(real_img)
                out_gan_f, out_cls_f = netD(fake_img.detach())  # 假样本仅用于GAN损失，分类梯度不传给生成器

                # 收集分类预测用于计算训练集指标
                pred_cls = torch.argmax(out_cls_r, dim=1)
                all_preds.append(pred_cls.cpu())
                all_labs.append(real_label.cpu())

                # 1. 主损失：有标签样本分类损失
                loss_d_cls = loss_cls(out_cls_r, real_label)

                # 2. 辅助损失：WGAN对抗损失
                loss_wgan = out_gan_f.mean() - out_gan_r.mean()
                gp = compute_gradient_penalty(netD, real_img.data, fake_img.data, device)
                loss_d_gan = loss_wgan + lambda_gp * gp

                # 新总损失：分类为主，对抗为辅
                loss_D_total = cls_loss_weight_d * loss_d_cls + unsup_weight * loss_d_gan

                opt_D.zero_grad()
                torch.nn.utils.clip_grad_norm_(netD.parameters(), max_norm=1.0)
                loss_D_total.backward()
                opt_D.step()

                # ========== 生成器更新 ==========
                out_gan_f_g, out_cls_f_g = netD(fake_img)
                loss_g_gan = -out_gan_f_g.mean()

                probs_fake = torch.softmax(out_cls_f_g, dim=1)
                entropy = -torch.sum(probs_fake * torch.log(probs_fake + 1e-8), dim=1).mean()
                # 鼓励生成样本的分类预测接近 one-hot（低熵），间接辅助判别器的分类分支
                loss_g_consistency = entropy

                # 生成器总损失
                loss_G_total = loss_g_gan + consistency_weight * loss_g_consistency

                optimizerG.zero_grad()
                loss_G_total.backward()
                optimizerG.step()

                # 记录损失
                G_losses.append(loss_g_gan.item())
                D_losses.append(loss_D_total.item())

                if iters % 500 == 0:
                    with torch.no_grad():
                        img_list.append(vutils.make_grid(netG(fixed_noise).cpu(), padding=2, normalize=True))
                iters += 1

            # 计算训练集指标
            tr_pred = torch.cat(all_preds)
            tr_lab = torch.cat(all_labs)
            tr_bac, tr_acc, tr_pre, tr_f1, tr_recall = calc_metrics(tr_pred, tr_lab)
            # 存入列表
            tr_recall_list.append(tr_recall)

            # 验证集
            netD.eval()
            val_preds, val_labs = [], []
            with torch.no_grad():
                for im, lab in val_loader:
                    _, out_cls = netD(im.to(device))
                    val_preds.append(torch.argmax(out_cls, dim=1).cpu())
                    val_labs.append(lab.cpu())
            val_pred = torch.cat(val_preds)
            val_lab = torch.cat(val_labs)
            val_bac, val_acc, val_pre, val_f1, val_recall = calc_metrics(val_pred, val_lab)
            val_recall_list.append(val_recall)

            # 测试集
            te_preds, te_labs = [], []
            with torch.no_grad():
                for im, lab in test_loader:
                    _, out_cls = netD(im.to(device))
                    te_preds.append(torch.argmax(out_cls, dim=1).cpu())
                    te_labs.append(lab.cpu())
            te_pred = torch.cat(te_preds)
            te_lab = torch.cat(te_labs)
            te_bac, te_acc, te_pre, te_f1, te_recall = calc_metrics(te_pred, te_lab)
            test_recall_list.append(te_recall)


            # 保存历史
            tr_bac_list.append(tr_bac)
            tr_acc_list.append(tr_acc)
            tr_pre_list.append(tr_pre)
            tr_f1_list.append(tr_f1)

            val_bac_list.append(val_bac)
            val_acc_list.append(val_acc)
            val_pre_list.append(val_pre)
            val_f1_list.append(val_f1)

            test_bac_list.append(te_bac)
            test_acc_list.append(te_acc)
            test_pre_list.append(te_pre)
            test_f1_list.append(te_f1)

            scheduler_D.step()
            scheduler_G.step()

            print(f"当前 lr_D: {opt_D.param_groups[0]['lr']:.8f}, lr_G: {optimizerG.param_groups[0]['lr']:.8f}")

            # 打印
            print(f"==== Epoch {epoch + 1}/{num_epochs} ====")
            print(f"Train | BAC:{tr_bac:.4f} ACC:{tr_acc:.4f} PRE:{tr_pre:.4f} RECALL:{tr_recall:.4f} F1:{tr_f1:.4f}")
            print(
                f"Val   | BAC:{val_bac:.4f} ACC:{val_acc:.4f} PRE:{val_pre:.4f} RECALL:{val_recall:.4f} F1:{val_f1:.4f}")
            print(f"Test  | BAC:{te_bac:.4f} ACC:{te_acc:.4f} PRE:{te_pre:.4f} RECALL:{te_recall:.4f} F1:{te_f1:.4f}")

            # 早停与模型保存
            if val_bac > best_val_bac:
                best_val_bac = val_bac
                early_stop_counter = 0
                torch.save(netD.state_dict(), "best_disc.pth")
                torch.save(netG.state_dict(), "best_gen.pth")
                # 保存断点（可选）
                ckpt = {
                    "epoch": epoch, "netD": netD.state_dict(), "netG": netG.state_dict(),
                    "opt_D": opt_D.state_dict(), "optG": optimizerG.state_dict(),
                    "best_val_bac": best_val_bac, "early_stop_counter": early_stop_counter,
                    "tr_bac_list": tr_bac_list, "val_bac_list": val_bac_list,
                    # 新增保存test全套指标
                    "test_bac_list": test_bac_list,
                    "tr_acc_list": tr_acc_list, "tr_pre_list": tr_pre_list, "tr_f1_list": tr_f1_list,
                    "val_acc_list": val_acc_list, "val_pre_list": val_pre_list, "val_f1_list": val_f1_list,
                    "test_acc_list": test_acc_list, "test_pre_list": test_pre_list, "test_f1_list": test_f1_list
                }
                torch.save(ckpt, "checkpoint.pth")
                print("✅ 保存最优模型及断点")
            else:
                early_stop_counter += 1
                print(f"⚠️ 连续{early_stop_counter}/{patience}轮验证无提升")
                # 每轮也保存断点（便于中断恢复）
                ckpt = {
                    "epoch": epoch, "netD": netD.state_dict(), "netG": netG.state_dict(),
                    "opt_D": opt_D.state_dict(), "optG": optimizerG.state_dict(),
                    "best_val_bac": best_val_bac, "early_stop_counter": early_stop_counter,
                    "tr_bac_list": tr_bac_list, "val_bac_list": val_bac_list
                }
                torch.save(ckpt, "checkpoint.pth")
                if early_stop_counter >= patience:
                    print("🛑 早停触发")
                    break

    except KeyboardInterrupt:
        print("\n⚠️ 手动中断，保存断点")
        ckpt = {
            "epoch": epoch, "netD": netD.state_dict(), "netG": netG.state_dict(),
            "opt_D": opt_D.state_dict(), "optG": optimizerG.state_dict(),
            "best_val_bac": best_val_bac, "early_stop_counter": early_stop_counter,
            "tr_bac_list": tr_bac_list, "val_bac_list": val_bac_list,
            "test_bac_list": test_bac_list,
            "tr_acc_list": tr_acc_list, "tr_pre_list": tr_pre_list, "tr_f1_list": tr_f1_list,
            "val_acc_list": val_acc_list, "val_pre_list": val_pre_list, "val_f1_list": val_f1_list,
            "test_acc_list": test_acc_list, "test_pre_list": test_pre_list, "test_f1_list": test_f1_list
        }
        torch.save(ckpt, "checkpoint.pth")

    # 保存训练日志

    with open("train_result.txt", "w", encoding="utf-8") as f:
        f.write("=== WGAN-GP + 分类 + 生成器一致性正则 训练记录 ===\n")
        f.write(f"单类样本{per_cls} lr={lr} batch={batch_size}\n")
        f.write(f"最优验证BAC: {best_val_bac:.4f}\n\n")

        # 训练集全部指标
        f.write("=== Train Metrics ===\n")
        f.write("Train BAC: " + str([round(i, 4) for i in tr_bac_list]) + "\n")
        f.write("Train ACC: " + str([round(i, 4) for i in tr_acc_list]) + "\n")
        f.write("Train Precision: " + str([round(i, 4) for i in tr_pre_list]) + "\n")
        f.write("Test Recall: " + str([round(i, 4) for i in test_recall_list]) + "\n")
        f.write("Test F1: " + str([round(i, 4) for i in test_f1_list]) + "\n")
        # 验证集全部指标
        f.write("=== Val Metrics ===\n")
        f.write("Val BAC: " + str([round(i, 4) for i in val_bac_list]) + "\n")
        f.write("Val ACC: " + str([round(i, 4) for i in val_acc_list]) + "\n")
        f.write("Val Precision: " + str([round(i, 4) for i in val_pre_list]) + "\n")
        f.write("Train Recall: " + str([round(i, 4) for i in tr_recall_list]) + "\n")
        f.write("Val F1: " + str([round(i, 4) for i in val_f1_list]) + "\n\n")

        # 测试集全部指标
        f.write("=== Test Metrics ===\n")
        f.write("Test BAC: " + str([round(i, 4) for i in test_bac_list]) + "\n")
        f.write("Test ACC: " + str([round(i, 4) for i in test_acc_list]) + "\n")
        f.write("Test Precision: " + str([round(i, 4) for i in test_pre_list]) + "\n")
        f.write("Val Recall: " + str([round(i, 4) for i in val_recall_list]) + "\n")
        f.write("Test F1: " + str([round(i, 4) for i in test_f1_list]) + "\n")

    # 绘制损失曲线
    plt.figure(figsize=(10,5))
    plt.plot(G_losses, label="G loss (WGAN)")
    plt.plot(D_losses, label="D total loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("loss_curve.png", dpi=300)
    plt.show()

    # 绘制BAC曲线

    ep = list(range(1, len(tr_bac_list) + 1))
    plt.figure(figsize=(10, 5))
    plt.plot(ep, tr_bac_list, "o-", label="Train BAC")
    plt.plot(ep, val_bac_list, "o-", label="Val BAC")
    plt.plot(ep, test_bac_list, "o-", label="Test BAC")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("bac_trend.png", dpi=300)
    plt.show()
    # 测试集ROC曲线（加载最优判别器）
    netD.load_state_dict(torch.load("best_disc.pth", map_location=device))
    netD.eval()
    scores, labels = [], []
    with torch.no_grad():
        for im, lab in test_loader:
            _, out_cls = netD(im.to(device))
            scores.extend(out_cls[:,1].cpu().numpy())
            labels.extend(lab.numpy())
    fpr, tpr, _ = roc_curve(labels, scores)
    auc_val = auc(fpr, tpr)
    plt.figure(figsize=(8,8))
    plt.plot(fpr, tpr, lw=2, label=f"AUC={auc_val:.3f}")
    plt.plot([0,1],[0,1],"--")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.title("ROC on Test Set")
    plt.savefig("roc_curve.png", dpi=300)
    plt.show()

    # 生成样本展示
    with torch.no_grad():
        fake_samples = netG(fixed_noise).cpu()
    grid = vutils.make_grid(fake_samples, padding=2, normalize=True)
    plt.figure(figsize=(10,8))
    plt.imshow(np.transpose(grid, (1,2,0)))
    plt.title("Generated Images")
    plt.axis("off")
    plt.savefig("gen_sample.png", dpi=300)
    plt.show()

    from sklearn.metrics import confusion_matrix
    import seaborn as sns

    # 加载最优模型
    netD.load_state_dict(torch.load("best_disc.pth", map_location=device))
    netD.eval()

    # 收集真实标签 & 预测标签
    all_true = []
    all_pred = []

    with torch.no_grad():
        for im, lab in test_loader:
            im = im.to(device)
            _, out_cls = netD(im)
            pred = torch.argmax(out_cls, dim=1)
            all_true.extend(lab.cpu().numpy())
            all_pred.extend(pred.cpu().numpy())

    # 计算混淆矩阵
    cm = confusion_matrix(all_true, all_pred)
    print("混淆矩阵：")
    print(cm)

    # 绘图
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal(0)", "Malignant(1)"],
                yticklabels=["Normal(0)", "Malignant(1)"])
    plt.xlabel("Predict Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.show()