from parse import args
import torch
from torch import nn
import torch.nn.functional as F
from rec import LiSA


def test(pred, test, recall_n):
    pred = torch.isin(pred[recall_n > 0], test)
    recall_n = recall_n[recall_n > 0]
    pre, recall, ndcg = [], [], []
    for k in args.topks:
        right_pred = pred[:, :k].sum(1)
        recall_k = recall_n.clamp(max=k)
        # precision
        pre.append((right_pred/k).sum())
        # recall
        recall.append((right_pred/recall_k).sum())
        # ndcg
        dcg = (pred[:, :k]/torch.arange(2, min(k, pred.shape[1])+2).to(args.device).unsqueeze(0).log2()).sum(1)
        d_val = (1/torch.arange(2, k+2).to(args.device).log2()).cumsum(0)
        idcg = d_val[recall_k-1]
        ndcg.append((dcg / idcg).sum())
    return recall_n.shape[0], torch.tensor(pre), torch.tensor(recall), torch.tensor(ndcg)


def negative_sampling(u, i, m):
    edge_id = u*m+i
    j = torch.randint_like(i, 0, m)
    mask = torch.isin(u*m+j, edge_id)
    while mask.sum() > 0:
        j[mask] = torch.randint_like(j[mask], 0, m)
        mask = torch.isin(u*m+j, edge_id)
    return j


class Model(nn.Module):
    def __init__(self, dataset):
        super(Model, self).__init__()
        self.dataset = dataset
        self.hidden_dim = args.hidden_dim
        self.embedding_user = nn.Embedding(self.dataset.num_users, self.hidden_dim)
        self.embedding_item = nn.Embedding(self.dataset.num_items, self.hidden_dim)
        nn.init.normal_(self.embedding_user.weight, std=0.1)
        nn.init.normal_(self.embedding_item.weight, std=0.1)
        self.to(args.device)
        self.my_parameters = [
            {'params': self.embedding_user.parameters()},
            {'params': self.embedding_item.parameters()},
        ]
        self.LiSA = LiSA(dataset, args.alpha, args.beta)
        self._users, self._items = None, None
        self.optimizer = torch.optim.Adam(self.my_parameters, lr=args.learning_rate)

    def computer(self):
        u, i = self.dataset.train_user, self.dataset.train_item
        users_emb, items_emb = self.embedding_user.weight, self.embedding_item.weight
        all_emb = torch.cat([users_emb, items_emb])
        for _ in range(args.layers):
            all_emb = self.LiSA(all_emb, u, i)
        self._users, self._items = torch.split(all_emb, [self.dataset.num_users, self.dataset.num_items])

    @torch.no_grad()
    def evaluate(self, test_batch, test_degree):
        self.eval()
        if self._users is None:
            self.computer()
        user_emb, item_emb = self._users, self._items
        max_K = max(args.topks)
        all_pre = torch.zeros(len(args.topks))
        all_recall = torch.zeros(len(args.topks))
        all_ndcg = torch.zeros(len(args.topks))
        all_cnt = 0
        for batch_users, batch_train, ground_true in zip(self.dataset.batch_users, self.dataset.train_batch, test_batch):
            user_e = user_emb[batch_users]
            rating = torch.mm(user_e, item_emb.t())
            rating[batch_train[:, 0]-batch_users[0], batch_train[:, 1]] = -torch.inf
            scores, pred_items = torch.topk(rating, k=min(max_K, self.dataset.num_items))
            pred_items = batch_users.unsqueeze(1)*self.dataset.num_items+pred_items
            pred_items[~scores.isfinite()] = -1
            cnt, pre, recall, ndcg = test(
                pred_items,
                ground_true[:, 0]*self.dataset.num_items+ground_true[:, 1],
                test_degree[batch_users])
            all_pre += pre
            all_recall += recall
            all_ndcg += ndcg
            all_cnt += cnt
        all_pre /= all_cnt
        all_recall /= all_cnt
        all_ndcg /= all_cnt
        return all_pre, all_recall, all_ndcg

    def valid_func(self):
        return self.evaluate(self.dataset.valid_batch, self.dataset.valid_degree)

    def test_func(self):
        return self.evaluate(self.dataset.test_batch, self.dataset.test_degree)

    def train_func(self):
        self.train()
        return self.train_func_one_batch(self.dataset.train_user, self.dataset.train_item)

    def train_func_one_batch(self, u, i):
        self.computer()
        train_loss = self.loss_bpr(u, i)
        if not train_loss.isfinite():
            raise FloatingPointError('non-finite BPR loss')
        self.optimizer.zero_grad()
        train_loss.backward()
        self.optimizer.step()
        # Validation must use the updated embedding tables.
        self._users, self._items = None, None
        return train_loss

    def loss_bpr(self, u, i):
        j = negative_sampling(u, i, self.dataset.num_items)
        u_emb0, u_emb = self.embedding_user(u), self._users[u]
        i_emb0, i_emb = self.embedding_item(i), self._items[i]
        j_emb0, j_emb = self.embedding_item(j), self._items[j]
        scores_ui = torch.sum(torch.mul(u_emb, i_emb), dim=-1)
        scores_uj = torch.sum(torch.mul(u_emb, j_emb), dim=-1)
        loss = torch.mean(F.softplus(scores_uj-scores_ui))
        reg_loss = (1/2)*(u_emb0.norm(2).pow(2)+i_emb0.norm(2).pow(2)+j_emb0.norm(2).pow(2))/float(u.shape[0])
        return loss+args.reg_lambda*reg_loss
