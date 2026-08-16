"""Bias-aware matrix factorization for implicit-feedback ranking.

Reference
---------
Yehuda Koren, Robert Bell, and Chris Volinsky. Matrix Factorization
Techniques for Recommender Systems. Computer, 42(8), 2009.
"""

import torch
import torch.nn as nn

from daisy.model.AbstractRecommender import GeneralRecommender


class BiasMF(GeneralRecommender):
    """Matrix factorization with a learned item-popularity bias."""

    tunable_param_names = [
        'num_ng', 'factors', 'lr', 'batch_size', 'reg_1', 'reg_2',
        'reg_bias'
    ]

    def __init__(self, config):
        super(BiasMF, self).__init__(config)

        self.lr = config['lr']
        self.reg_1 = config['reg_1']
        self.reg_2 = config['reg_2']
        self.reg_bias = config.get('reg_bias', 0.0)
        self.epochs = config['epochs']
        self.topk = config['topk']

        self.embed_user = nn.Embedding(config['user_num'], config['factors'])
        self.embed_item = nn.Embedding(config['item_num'], config['factors'])
        self.item_bias = nn.Embedding(config['item_num'], 1)

        self.loss_type = config['loss_type']
        self.optimizer = (
            config['optimizer'] if config['optimizer'] != 'default' else 'sgd'
        )
        self.initializer = (
            config['init_method']
            if config['init_method'] != 'default'
            else 'normal'
        )
        self.early_stop = config['early_stop']

        self.apply(self._init_weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user, item):
        user_embedding = self.embed_user(user)
        item_embedding = self.embed_item(item)
        interaction = (user_embedding * item_embedding).sum(dim=-1)
        return interaction + self.item_bias(item).squeeze(dim=-1)

    def calc_loss(self, batch):
        user = batch[0].to(self.device)
        pos_item = batch[1].to(self.device)
        pos_pred = self.forward(user, pos_item)

        if self.loss_type.upper() in ['CL', 'SL']:
            label = batch[2].to(self.device).float()
            loss = self.criterion(pos_pred, label)
            items = [pos_item]
        elif self.loss_type.upper() in ['BPR', 'TL', 'HL']:
            neg_item = batch[2].to(self.device)
            neg_pred = self.forward(user, neg_item)
            loss = self.criterion(pos_pred, neg_pred)
            items = [pos_item, neg_item]
        else:
            raise NotImplementedError(f'Invalid loss type: {self.loss_type}')

        loss += self.reg_1 * self.embed_user(user).norm(p=1)
        loss += self.reg_2 * self.embed_user(user).norm()
        for item in items:
            loss += self.reg_1 * self.embed_item(item).norm(p=1)
            loss += self.reg_2 * self.embed_item(item).norm()
            loss += self.reg_bias * self.item_bias(item).norm()

        return loss

    def predict(self, u, i):
        user = torch.tensor(u, device=self.device)
        item = torch.tensor(i, device=self.device)
        return self.forward(user, item).cpu().item()

    def rank(self, test_loader):
        rank_lists = []

        for users, candidate_items in test_loader:
            users = users.to(self.device)
            candidate_items = candidate_items.to(self.device)

            user_embedding = self.embed_user(users).unsqueeze(dim=1)
            item_embedding = self.embed_item(candidate_items).transpose(1, 2)
            scores = torch.bmm(user_embedding, item_embedding).squeeze(dim=1)
            scores += self.item_bias(candidate_items).squeeze(dim=-1)

            rank_indices = torch.argsort(scores, descending=True)
            ranked_items = torch.gather(candidate_items, 1, rank_indices)
            rank_lists.append(ranked_items[:, :self.topk])

        return torch.cat(rank_lists, dim=0).cpu().numpy()

    def full_rank(self, u):
        user = torch.tensor(u, device=self.device)
        scores = torch.matmul(
            self.embed_user(user), self.embed_item.weight.transpose(1, 0)
        )
        scores += self.item_bias.weight.squeeze(dim=-1)
        return torch.argsort(scores, descending=True)[:self.topk].cpu().numpy()
