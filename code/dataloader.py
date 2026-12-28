import torch
from torch.utils.data import Dataset
import pandas as pd
from parse import args


def read_data(path, device):
    data = pd.read_table(path, header=None, sep=r'\s+')
    if data.shape[1] == 3:
        data = data[data[2] >= 4]
    if data.empty or data.shape[1] not in (2, 3):
        raise ValueError(f'{path} must contain positive user-item interactions')
    ids = data.iloc[:, :2]
    if (ids < 0).any().any() or not all(pd.api.types.is_integer_dtype(t) for t in ids.dtypes):
        raise ValueError(f'{path} requires nonnegative integer IDs')
    return torch.from_numpy(ids.values).long().to(device)


class MyDataset(Dataset):
    def __init__(self, train_file, valid_file, test_file, device):
        self.device = device
        # train dataset
        train_data = read_data(train_file, self.device)
        self.train_data = train_data[torch.argsort(train_data[:, 0]), :]
        self.train_user, self.train_item = self.train_data[:, 0], self.train_data[:, 1]
        # valid dataset
        valid_data = read_data(valid_file, self.device)
        self.valid_data = valid_data[torch.argsort(valid_data[:, 0]), :]
        self.valid_user, self.valid_item = self.valid_data[:, 0], self.valid_data[:, 1]
        # test dataset
        test_data = read_data(test_file, self.device)
        self.test_data = test_data[torch.argsort(test_data[:, 0]), :]
        self.test_user, self.test_item = self.test_data[:, 0], self.test_data[:, 1]
        self.num_users = max(self.train_user.max(), self.valid_user.max(), self.test_user.max()).item()+1
        self.num_items = max(self.train_item.max(), self.valid_item.max(), self.test_item.max()).item()+1
        print(f'{self.num_users:d} users, {self.num_items:d} items.')
        print(f'train: {self.train_user.shape[0]:d}, valid: {self.valid_user.shape[0]:d}, test: {self.test_user.shape[0]:d}.')
        self.build_batch()

    def build_batch(self):
        self.train_degree = torch.zeros(self.num_users).long().to(self.device).index_add(0, self.train_user, torch.ones_like(self.train_user))
        self.test_degree = torch.zeros(self.num_users).long().to(self.device).index_add(0, self.test_user, torch.ones_like(self.test_user))
        self.valid_degree = torch.zeros(self.num_users).long().to(self.device).index_add(0, self.valid_user, torch.ones_like(self.valid_user))
        # Reject users for whom rejection sampling could never finish.
        if self.train_degree.max() >= self.num_items:
            edge_id = self.train_user*self.num_items+self.train_item
            if torch.bincount(edge_id.unique() // self.num_items).max() == self.num_items:
                raise ValueError('a training user has no unseen items to sample')
        self.batch_users = [torch.arange(i, min(i+args.test_batch_size, self.num_users)).to(self.device) for i in range(0, self.num_users, args.test_batch_size)]
        self.train_batch = list(self.train_data.split([self.train_degree[batch_user].sum() for batch_user in self.batch_users]))
        self.test_batch = list(self.test_data.split([self.test_degree[batch_user].sum() for batch_user in self.batch_users]))
        self.valid_batch = list(self.valid_data.split([self.valid_degree[batch_user].sum() for batch_user in self.batch_users]))


dataset = MyDataset(args.train_file, args.valid_file, args.test_file, args.device)
