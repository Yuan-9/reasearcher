import torch
import torch.utils.data as data
import os
import numpy as np
import random
import json



class FewRelDataset(data.Dataset):
    """
    FewRel Dataset
    """

    def __init__(self, name, pid2name, encoder, N, K, Q, root, ispubmed=False, originalN=None, originalK=None):
        self.root = root
        path = os.path.join(root, name + ".json")
        pid2name_path = os.path.join(root, pid2name + ".json")
        if not os.path.exists(path) or not os.path.exists(pid2name_path):
            print("[ERROR] Data file does not exist!")
            assert 0
        self.json_data = json.load(open(path))
        self.pid2name = json.load(open(pid2name_path))
        self.classes = list(self.json_data.keys())
        self.N = N
        self.K = K
        self.Q = Q
        # 添加原始N和K的默认值
        self.originalN = originalN if originalN is not None else N
        self.originalK = originalK if originalK is not None else K
        self.ispubmed = ispubmed
        self.encoder = encoder

    def __getraw__(self, item):
        word, pos1, pos2, mask = self.encoder.tokenize(item['tokens'],
                                                       item['h'][2][0],
                                                       item['t'][2][0])
        return word, pos1, pos2, mask

    def __getrel__(self, item):
        word, mask = self.encoder.tokenize_rel(item)
        return word, mask

    def __getname__(self, name):
        word, mask = self.encoder.tokenize_name(name)
        return word, mask

    def __additem__(self, d, word, pos1, pos2, mask):
        d['word'].append(word)
        d['pos1'].append(pos1)
        d['pos2'].append(pos2)
        d['mask'].append(mask)

    def __getitemorigin__(self, index):
        """
        1.随机选出N个关系
        2.对于每个关系：
            1）添加到关系集
            2）随机取该关系的K+Q个样本
            3）将前K个加入支持集
            4）将剩下Q个加入查询集
        """
        # 随机选择N个类别
        target_classes = random.sample(self.classes, self.N)
        # 初始化关系集
        relation_set = {'word': [], 'mask': []}
        # 初始化支持集
        support_set = {'word': [], 'pos1': [], 'pos2': [], 'mask': []}
        # 初始化查询集
        query_set = {'word': [], 'pos1': [], 'pos2': [], 'mask': []}
        # 初始化查询标签
        query_label = []
        # 遍历选定的类别
        for i, class_name in enumerate(target_classes):
            # 如果是pubmed数据集
            if self.ispubmed:
                # 如果类名在pid2name的键中
                if class_name in self.pid2name.keys():
                    # 获取类名和对应的mask
                    name, _ = self.pid2name[class_name]
                    rel_text, rel_text_mask = self.__getname__(name)
                else:
                    # 否则直接获取类名和对应的mask
                    rel_text, rel_text_mask = self.__getname__(class_name)
            else:
                # 如果不是pubmed数据集，直接获取关系
                rel_text, rel_text_mask = self.__getrel__(self.pid2name[class_name])
            # 将关系和mask转换为tensor
            rel_text, rel_text_mask = torch.tensor(rel_text).long(), torch.tensor(rel_text_mask).long()
            # 将关系和mask添加到关系集中
            relation_set['word'].append(rel_text)
            relation_set['mask'].append(rel_text_mask)

            # 从类别对应的数据中随机选择K+Q个样本
            indices = np.random.choice(list(range(len(self.json_data[class_name]))), self.K + self.Q, False)
            count = 0
            # 遍历选定的样本
            for j in indices:
                # 获取样本的word, pos1, pos2, mask
                word, pos1, pos2, mask = self.__getraw__(self.json_data[class_name][j])
                # 将word, pos1, pos2, mask转换为tensor
                word = torch.tensor(word).long()
                pos1 = torch.tensor(pos1).long()
                pos2 = torch.tensor(pos2).long()
                mask = torch.tensor(mask).long()
                # 如果count小于K，将样本添加到支持集中
                if count < self.K:
                    self.__additem__(support_set, word, pos1, pos2, mask)
                else:
                    # 否则将样本添加到查询集中
                    self.__additem__(query_set, word, pos1, pos2, mask)
                count += 1

            # 将类别标签添加到查询标签中
            query_label += [i] * self.Q

        # 返回支持集，查询集，查询标签，关系集
        return support_set, query_set, query_label, relation_set

    

    def __getitem__(self, index):

        # 动态生成文件路径，支持两种命名模式
        if self.originalN != self.N or self.originalK != self.K:
            # 有上层简化情况
            test_file = f'./data/test_pubmed_input-{self.originalN}-{self.originalK}={self.N}-{self.K}.json'#TODO
        else:
            # 无上层简化情况
            test_file = f'./data/test_pubmed_input-{self.N}-{self.K}.json'#TODO
        
        # 打开并读取json文件
        with open(test_file, 'r',encoding="utf-8") as f:
            data = json.load(f)


        # 随机选择一个类别
        # episode = random.choice(data)
        episode=data[index]
        # print("index:",index)
        meta_train = episode['meta_train']
        meta_test = episode['meta_test']
        type_list = episode['relation']

        # 将该样本加入查询集
        query_set = {'word': [], 'pos1': [], 'pos2': [], 'mask': []}
        word, pos1, pos2, mask = self.__getraw__(meta_test)
        # 将word, pos1, pos2, mask转换为tensor
        word = torch.tensor(word).long()
        pos1 = torch.tensor(pos1).long()
        pos2 = torch.tensor(pos2).long()
        mask = torch.tensor(mask).long()
        self.__additem__(query_set, word, pos1, pos2, mask)


        # 初始化关系集
        relation_set = {'word': [], 'mask': []}
        # 初始化支持集
        support_set = {'word': [], 'pos1': [], 'pos2': [], 'mask': []}
        # 初始化查询标签
        query_label = [index]

        # 遍历选定的类别
        for i, class_name in enumerate(type_list):
            # 如果是pubmed数据集
            if self.ispubmed:
                # 如果类名在pid2name的键中
                if class_name in self.pid2name.keys():
                    # 获取类名和对应的mask
                    name, _ = self.pid2name[class_name]
                    rel_text, rel_text_mask = self.__getname__(name)
                else:
                    # 否则直接获取类名和对应的mask
                    rel_text, rel_text_mask = self.__getname__(class_name)
            else:
                # 如果不是pubmed数据集，直接获取关系
                rel_text, rel_text_mask = self.__getrel__(self.pid2name[class_name])


            # 将关系和mask转换为tensor
            rel_text, rel_text_mask = torch.tensor(rel_text).long(), torch.tensor(rel_text_mask).long()

            # 将关系和mask添加到关系集中
            relation_set['word'].append(rel_text)
            relation_set['mask'].append(rel_text_mask)

        # 遍历选定的样本
        for i in meta_train:
            for j in i:
                # 获取样本的word, pos1, pos2, mask
                word, pos1, pos2, mask = self.__getraw__(j)
                # 将word, pos1, pos2, mask转换为tensor
                word = torch.tensor(word).long()
                pos1 = torch.tensor(pos1).long()
                pos2 = torch.tensor(pos2).long()
                mask = torch.tensor(mask).long()
                # 将样本添加到支持集中
                self.__additem__(support_set, word, pos1, pos2, mask)
            # if query_class==class_name:
            #     # 将类别标签添加到查询标签中
            #     query_label[0]=i

        # 返回支持集，查询集，关系集
        return support_set, query_set, query_label, relation_set

    def __len__(self):
        return 1000000000

    



def collate_fn(data):
    batch_support = {'word': [], 'pos1': [], 'pos2': [], 'mask': []}
    batch_query = {'word': [], 'pos1': [], 'pos2': [], 'mask': []}
    batch_relation = {'word': [], 'mask': []}
    batch_label = []
    support_sets, query_sets, query_labels, relation_sets = zip(*data)

    for i in range(len(support_sets)):
        for k in support_sets[i]:
            batch_support[k] += support_sets[i][k]
        for k in query_sets[i]:
            batch_query[k] += query_sets[i][k]
        for k in relation_sets[i]:
            batch_relation[k] += relation_sets[i][k]
        batch_label += query_labels[i]

    for k in batch_support:
        batch_support[k] = torch.stack(batch_support[k], 0)
    for k in batch_query:
        batch_query[k] = torch.stack(batch_query[k], 0)
    for k in batch_relation:
        batch_relation[k] = torch.stack(batch_relation[k], 0)
    batch_label = torch.tensor(batch_label)
    return batch_support, batch_query, batch_label, batch_relation


def get_loader(name, pid2name, encoder, N, K, Q, batch_size,
               num_workers=0, collate_fn=collate_fn, ispubmed=False, root='./data', 
               originalN=None, originalK=None):
    dataset = FewRelDataset(name, pid2name, encoder, N, K, Q, root, ispubmed, originalN, originalK)
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batch_size,
                                  shuffle=False,
                                  pin_memory=True,
                                  num_workers=num_workers,
                                  collate_fn=collate_fn)
    return iter(data_loader)
