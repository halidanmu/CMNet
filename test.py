import argparse
import logging
import os
import random
import sys
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets.dataset_synapse import Synapse_dataset
from datasets.dataset_AVT import AVT_dataset
from utils import test_single_volume_Synapse
from utils import test_single_volume_AVT
from model.ParaTransCNN import ParaTransCNN

parser = argparse.ArgumentParser()
parser.add_argument('--volume_path', type=str,
                    default='./datasets/3181/318test', help='root dir for validation volume data')  # for acdc volume_path=root_dir
parser.add_argument('--checkpoint_path', type=str,
                    default='', help='weight root dir for data')
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
parser.add_argument('--list_dir', type=str,
                    default='./lists/lists_Synapse', help='list dir')
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
parser.add_argument('--is_savenii', action="store_true", help='whether to save results during inference')
parser.add_argument('--test_save_dir', type=str, default='', help='saving prediction as nii!')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01, help='segmentation network learning rate')
parser.add_argument('--batch_size', type=int,
                    default=4, help='batch_size per gpu')
parser.add_argument('--max_epochs', type=int,
                    default=50, help='maximum epoch number to train')
parser.add_argument('--seed', type=int, default=1234, help='random seed')
parser.add_argument('--model_name', type=str,
                    default=" ", help='the name of network')
args = parser.parse_args()


def inference_Synapse(args, model, test_save_path=None):
    db_test = args.Dataset(base_dir=args.volume_path, split="test_vol", list_dir=args.list_dir)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    
    model.eval()
    num_classes = args.num_classes - 1  # 类别数量（不包含背景）
    metric_list = np.zeros((num_classes, 2))  # Dice 和 HD95
    total_mIoU = np.zeros(num_classes)  # 每个类别的 mIoU
    total_acc = np.zeros(num_classes)  # 每个类别的 Accuracy
    num_samples = 0  # 统计样本数量

    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        
        # 获取当前 batch 的指标
        metric_i, mean_iou, acc = test_single_volume_Synapse(image, label, model, 
                                                              classes=args.num_classes, 
                                                              patch_size=[args.img_size, args.img_size],
                                                              test_save_path=test_save_path, case=case_name, z_spacing=1)

        metric_list += np.array(metric_i)  # 累加 Dice 和 HD95
        total_mIoU += mean_iou  # 累加 mIoU
        total_acc += acc  # 累加 Accuracy
        num_samples += 1

        logging.info('idx %d case %s mean_dice: %f mean_hd95: %f mIoU: %f Accuracy: %f' % 
                     (i_batch, case_name, np.mean(metric_i, axis=0)[0], np.mean(metric_i, axis=0)[1], mean_iou, acc))

    # 计算各个类别的均值
    mean_dice_per_class = metric_list[:, 0] / num_samples
    mean_hd95_per_class = metric_list[:, 1] / num_samples
    mean_mIoU_per_class = total_mIoU / num_samples
    mean_acc_per_class = total_acc / num_samples

    # 计算整体平均
    mean_dice = np.mean(mean_dice_per_class)
    mean_hd95 = np.mean(mean_hd95_per_class)
    mean_mIoU = np.mean(mean_mIoU_per_class)
    mean_acc = np.mean(mean_acc_per_class)

    logging.info('Overall Testing performance: mean_dice: %f mean_hd95: %f mean_mIoU: %f mean_acc: %f' % 
                 (mean_dice, mean_hd95, mean_mIoU, mean_acc))

    # 输出每个类别的指标
    logging.info("\nPer-Class Performance:")
    for i in range(num_classes):
        logging.info("Class %d - Dice: %f, HD95: %f, mIoU: %f, Accuracy: %f" % 
                     (i + 1, mean_dice_per_class[i], mean_hd95_per_class[i], mean_mIoU_per_class[i], mean_acc_per_class[i]))

    return "Testing Finished!"



def inference_AVT(args, model, test_save_path=None):
    db_test = args.Dataset(base_dir=args.volume_path, split="test_vol", list_dir=args.list_dir)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    model.eval()
    metric_list = 0.0
    for i_batch, sampled_batch in enumerate(testloader):
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        origin, direction, xyz_thickness = sampled_batch["origin"], sampled_batch["direction"], sampled_batch["xyz_thickness"]
        origin = origin.detach().numpy()[0]
        direction = direction.detach().numpy()[0]
        xyz_thickness = xyz_thickness.detach().numpy()[0]
        metric_i = test_single_volume_AVT(image, label, model, classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                                      test_save_path=test_save_path, case=case_name, origin=origin, direction=direction, xyz_thickness=xyz_thickness)
        metric_list += np.array(metric_i)
        logging.info('idx %d case %s mean_dice : %f mean_hd95 : %f' % (i_batch, case_name, np.mean(metric_i, axis=0)[0], np.mean(metric_i, axis=0)[1]))
    metric_list = metric_list / len(db_test)
    performance = np.mean(metric_list, axis=0)[0]
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    logging.info('Testing performance in best val model: mean_dice : %f mean_hd95 : %f' % (performance, mean_hd95))
    return "Testing Finished!"



if __name__ == "__main__":

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_config = {
        'Synapse': {
            'Dataset': Synapse_dataset,
            "checkpoint_path" : './checkpointsparatranscnn/{}_SGD_{}_{}_{}/epoch_49.pth'.format(args.model_name, args.base_lr,
                                                                               args.max_epochs, args.dataset),
            'list_dir': './lists/lists_Synapse',
            'num_classes': 2,
        },
        'AVT': {
            'Dataset': AVT_dataset,
            "checkpoint_path" : './checkpoints/{}_SGD_{}_{}_{}/epoch_146.pth'.format(args.model_name, args.base_lr,
                                                                               args.max_epochs, args.dataset),
            'list_dir': './lists/lists_AVT',
            'num_classes': 2,
        },
    }
    dataset_name = args.dataset
    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.checkpoint_path = dataset_config[dataset_name]['checkpoint_path']
    args.Dataset = dataset_config[dataset_name]['Dataset']
    args.list_dir = dataset_config[dataset_name]['list_dir']

    net = ParaTransCNN(num_classes=args.num_classes).cuda()
    net.load_state_dict(torch.load(args.checkpoint_path))

    log_folder = args.checkpoint_path
    snapshot_name = log_folder[:-4]
    logging.basicConfig(filename=snapshot_name+".txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(snapshot_name)

    if args.is_savenii:
        args.test_save_dir = snapshot_name + "_pre"
        test_save_path = args.test_save_dir
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    if args.dataset == 'Synapse':
        inference_Synapse(args, net, test_save_path)
    if args.dataset == 'AVT':
        inference_AVT(args, net, test_save_path)



