import os
import torch
import torch.optim as optim
from torch.autograd import Variable
from torch.utils.data import DataLoader
import random
from model import TMLOC
from data import Multi_view_data, load_data
import warnings
import numpy as np
from label_utils import special_train_test_split, reassign_labels
from evaluation_metrics import EvaluationMetrics, compute_auroc_auosc, compute_open_acc
warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


# Function for setting random seeds
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# Set random seed
set_seed(3010)


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def train(train_loader, epoch):
    model.train()
    loss_meter = AverageMeter()
    for batch_idx, (data, target) in enumerate(train_loader):
        for v_num in range(len(data)):
            data[v_num] = Variable(data[v_num].cuda())
        target = Variable(target.long().cuda())
        # refresh the optimizer
        optimizer.zero_grad()
        evidences, evidence_a, loss = model(data, target, epoch)
        # compute gradients and take step
        loss.backward()
        optimizer.step()
        loss_meter.update(loss.item())


def test(testLoader, epoch):
    model.eval()
    loss_meter = AverageMeter()
    p_test = []
    label_list = []
    for batch_idx, (data, target) in enumerate(testLoader):
        for v_num in range(len(data)):
            data[v_num] = Variable(data[v_num].cuda())
        with torch.no_grad():
            target = Variable(target.long().cuda())
            evidences, evidence_a, loss = model(data, target, epoch)
            y_num = evidence_a.size(1)
            S = (torch.sum(evidence_a, dim=1) + y_num).unsqueeze(1)
            p = evidence_a / S
            p_test.append(p.cpu().numpy())
            loss_meter.update(loss.item())
            label_list.append(target.cpu().numpy())
    scores = np.concatenate(p_test)
    label = np.concatenate(label_list)
    ccr, fpr, ccrs = EvaluationMetrics.ccr_at_fpr(label, scores, unk_label=-100)
    auroc, auosc = compute_auroc_auosc(label, scores, unknown=-100)
    acc = compute_open_acc(label, scores, unknown_label=-100)
    print('openness: ', args.openness)
    print('====> ccr: ', ccrs)
    print('====> acc: ', acc)
    print('====> AUROC: ', auroc)
    print('====> AUOSC: ', auosc)
    return loss_meter.avg, ccrs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=200, metavar='N',
                        help='input batch size for training [default: 100]')
    parser.add_argument('--epochs', type=int, default=500, metavar='N',
                        help='number of epochs to train [default: 500]')
    parser.add_argument('--lambda-epochs', type=int, default=50, metavar='N',
                        help='gradually increase the value of lambda from 0 to 1')
    parser.add_argument('--lr', type=float, default=0.0001, metavar='LR',
                        help='learning rate')
    parser.add_argument('--openness', type=float, default=0.3, help='openness')
    args = parser.parse_args()

    # args.data_name = 'animal'
    # args.dims = [[4096], [4096]]
    # args.epochs = 500
    # args.classes = 50
    # contrastive_weight = 1
    # temp = 0.1

    # args.data_name = 'AwA'
    # args.dims = [[2688], [2000], [252], [2000], [2000], [2000]]
    # args.classes = 50
    # contrastive_weight = 0.1
    # temp = 0.2

    # args.data_name = 'VGGFace2-50'
    # args.dims = [[944], [576], [512], [640]]
    # args.classes = 50
    # contrastive_weight = 1
    # temp = 0.05

    # args.data_name = 'NUSWIDEOBJ'
    # args.dims = [[65], [226], [145], [74], [129]]
    # args.classes = 31
    # args.lr = 0.001
    # contrastive_weight = 0.01
    # temp = 0.2

    # args.data_name = 'NUSWide20k'
    # args.dims = [[100], [100]]
    # args.classes = 8
    # args.lr = 0.001
    # contrastive_weight = 0.001
    # temp = 0.05

    args.data_name = 'Handwritten'
    args.dims = [[240], [76], [216], [47], [64], [6]]
    args.classes = 10
    args.lr = 0.001
    contrastive_weight = 0.001
    temp = 0.2

    args.views = len(args.dims)
    args.data_path = 'datasets/'

    features, labels = load_data(args.data_name, args.data_path)

    open2 = (1 - args.openness) * (1 - args.openness)
    unseen_num = round((1 - open2 / (2 - open2)) * args.classes)
    seen_labels = list(range(args.classes - unseen_num))
    unseen_label_index = -100
    y_true = reassign_labels(labels, seen_labels, unseen_label_index)
    num_classes = np.max(y_true) + 1
    print('data:{}\tseen_labels:{}\tunseen_num:{}\tnum_classes:{}'.format(
        args.data_name,
        seen_labels,
        unseen_num,
        num_classes))

    training_rate = 0.1
    train_indices, test_indices = special_train_test_split(y_true, unseen_label_index, test_size=1 - training_rate)
    train_data = Multi_view_data(args.views, train_indices, features, y_true)
    test_data = Multi_view_data(args.views, test_indices, features, y_true)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    args.device = '0'
    device = torch.device('cpu' if args.device == 'cpu' else 'cuda:' + args.device)
    labels = torch.from_numpy(labels).long().to(device)
    y_true = torch.from_numpy(y_true).to(device)
    train_indices = torch.LongTensor(train_indices).to(device)

    N_mini_batches = len(train_loader)
    print('The number of training images = %d' % N_mini_batches)

    results = []
    for run_time in range(1):
        model = TMLOC(num_classes, args.views, args.dims, args.lambda_epochs, contrastive_weight, temp)
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

        model.cuda()

        for epoch in range(1, args.epochs + 1):
            train(train_loader, epoch)
            if epoch % 100 == 0:
                print('====> Training ', epoch, 'times!')

        loss, result = test(test_loader, epoch=1)

        print("ccr:", result)
        print('Run ', run_time + 1, 'times!')
        results.append(result)
        print(results)
    print(np.round(np.mean(results, axis=0), 2))

