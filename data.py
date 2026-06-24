import numpy as np
import scipy.io as sio
import scipy.sparse as ssp
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler
import h5py


class Multi_view_data(Dataset):
    """
    load multi-view data
    """

    def __init__(self,view_number,idx,feature_list, labels):
        """
        :param root: data name and path
        :param train: load training set or test set
        """
        super(Multi_view_data, self).__init__()

        self.X = dict()
        for v_num in range(view_number):
            self.X[v_num] = feature_list[v_num][[idx], :].squeeze()
        self.y =labels[idx]

    def __getitem__(self, index):
        data = dict()
        for v_num in range(len(self.X)):
            data[v_num] = (self.X[v_num][index]).astype(np.float32)
        target = self.y[index]

        return {
            'X':  data,
            'y': target,
            'index': index
        }

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        data = dict()
        for v_num in range(len(self.X)):
            data[v_num] = (self.X[v_num][index]).astype(np.float32)
        target = self.y[index]
        return data, target

    def __len__(self):
        return self.X[0].shape[0]


def normalize(x, min=0):
    if min == 0:
        scaler = MinMaxScaler([0, 1])
    else:  # min=-1
        scaler = MinMaxScaler((-1, 1))
    norm_x = scaler.fit_transform(x)
    return norm_x


def load_data(dataset, path="./data/", ):
    feature_list = []
    if dataset == "AwA" or dataset == "Reuters":
        data = h5py.File(path + dataset + '.mat')
        features = data['X']
        for i in range(features.shape[1]):
            feature_list.append(normalize(data[features[0][i]][:].transpose()))
        labels = data['Y'][:].flatten()
    else:
        data = sio.loadmat(path + dataset + '.mat')
        features = data['X']
        if features.shape[1] == 1:
            features = features.T
        for i in range(features.shape[1]):
            features[0][i] = normalize(features[0][i])
            feature = features[0][i]
            if ssp.isspmatrix_csr(feature):
                feature = feature.todense()
                print("sparse")
            # feature = torch.from_numpy(feature).float().to(args.device)
            feature_list.append(feature)
        labels = data['Y'].flatten()
    labels = labels - min(set(labels))
    return feature_list, labels
