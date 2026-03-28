import torch
import torch.nn as nn
import numpy as np
from transformers import BertTokenizer, BertModel, BertConfig


class BERTSentenceEncoder(nn.Module):

    def __init__(self, pretrain_path, max_length, path):

        nn.Module.__init__(self)
        # 尝试加载BERT模型，处理可能的兼容性问题
        try:
            self.bert = BertModel.from_pretrained(pretrain_path)
        except ValueError as e:
            if "torch.load" in str(e) and "v2.6" in str(e):
                # 处理torch版本兼容性问题
                print(f"警告: 由于torch版本兼容性问题，尝试使用本地BERT模型文件: {e}")
                try:
                    # 尝试直接加载本地模型文件
                    self.bert = BertModel.from_pretrained(pretrain_path, local_files_only=True)
                except Exception as e2:
                    print(f"无法加载BERT模型: {e2}")
                    # 创建一个最小的BERT模型用于测试
                    self.bert = BertModel(BertConfig())
            else:
                raise
                
        if path is not None and path != "None":
            try:
                self.bert.load_state_dict(torch.load(path)["bert-base"])
                print("We load " + path + " to train!")
            except Exception as e:
                print(f"警告: 无法加载模型权重 {path}: {e}")
                
        self.max_length = max_length
        self.max_length_name = 8
        self.tokenizer = BertTokenizer.from_pretrained(pretrain_path)

    def forward(self, inputs, cat=True):
        outputs = self.bert(inputs['word'], attention_mask=inputs['mask'], return_dict=True)
        if cat:
            tensor_range = torch.arange(inputs['word'].size()[0])
            h_state = outputs.last_hidden_state[tensor_range, inputs["pos1"]]
            t_state = outputs.last_hidden_state[tensor_range, inputs["pos2"]]
            state = torch.cat((h_state, t_state), -1)
            return state, outputs.last_hidden_state
        else:
            return outputs.pooler_output, outputs.last_hidden_state

    def tokenize(self, raw_tokens, pos_head, pos_tail):
        # token -> index
        tokens = ['[CLS]']
        cur_pos = 0
        pos1_in_index = 0
        pos2_in_index = 0
        for token in raw_tokens:
            token = token.lower()
            if cur_pos == pos_head[0]:
                tokens.append('[unused0]')
                pos1_in_index = len(tokens)
            if cur_pos == pos_tail[0]:
                tokens.append('[unused1]')
                pos2_in_index = len(tokens)
            tokens += self.tokenizer.tokenize(token)
            if cur_pos == pos_head[-1]:
                tokens.append('[unused2]')
            if cur_pos == pos_tail[-1]:
                tokens.append('[unused3]')
            cur_pos += 1

        indexed_tokens = self.tokenizer.convert_tokens_to_ids(tokens)
        
        # padding
        while len(indexed_tokens) < self.max_length:
            indexed_tokens.append(0)
        indexed_tokens = indexed_tokens[:self.max_length]
    
        # pos
        pos1 = np.zeros(self.max_length, dtype=np.int32)
        pos2 = np.zeros(self.max_length, dtype=np.int32)
        for i in range(self.max_length):
            pos1[i] = i - pos1_in_index + self.max_length
            pos2[i] = i - pos2_in_index + self.max_length
    
        # mask
        mask = np.zeros(self.max_length, dtype=np.int32)
        mask[:len(tokens)] = 1
        
        if pos1_in_index == 0:
            pos1_in_index = 1
        if pos2_in_index == 0:
            pos2_in_index = 1
        pos1_in_index = min(self.max_length, pos1_in_index)
        pos2_in_index = min(self.max_length, pos2_in_index)
    
        return indexed_tokens, pos1_in_index - 1, pos2_in_index - 1, mask

    def tokenize_rel(self, raw_tokens):
        # token -> index
        tokens = ['[CLS]']
        name, description = raw_tokens
        for token in name.split(' '):
            token = token.lower()
            tokens += self.tokenizer.tokenize(token)
        tokens.append('[SEP]')
        for token in description.split(' '):
            token = token.lower()
            tokens += self.tokenizer.tokenize(token)
        indexed_tokens = self.tokenizer.convert_tokens_to_ids(tokens)

        # padding
        while len(indexed_tokens) < self.max_length:
            indexed_tokens.append(0)
        indexed_tokens = indexed_tokens[:self.max_length]

        # mask
        mask = np.zeros(self.max_length, dtype=np.int32)
        mask[:len(tokens)] = 1

        return indexed_tokens, mask

    def tokenize_name(self, name):
        # for FewRel 2.0
        # token -> index
        tokens = ['[CLS]']
        for token in name.split('_'):
            token = token.lower()
            tokens += self.tokenizer.tokenize(token)
        indexed_tokens = self.tokenizer.convert_tokens_to_ids(tokens)

        # padding
        while len(indexed_tokens) < self.max_length_name:
            indexed_tokens.append(0)
        indexed_tokens = indexed_tokens[:self.max_length_name]

        # mask
        mask = np.zeros(self.max_length_name, dtype=np.int32)
        mask[:len(tokens)] = 1

        return indexed_tokens, mask
