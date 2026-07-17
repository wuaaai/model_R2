import torch.nn as nn
import torch.nn
import torch.nn.functional as F
from pyhealth.medcode import InnerMap
from torch.nn.utils.rnn import unpack_sequence


class Base1_3(nn.Module):
    def __init__(
            self,
            Tokenizers_visit_event,
            Tokenizers_monitor_event,
            output_size,
            device,
            embedding_dim=128,
            dropout=0.7
    ):
        super(Base1_3, self).__init__()
        self.embedding_dim = embedding_dim
        self.visit_event_token = Tokenizers_visit_event
        self.monitor_event_token = Tokenizers_monitor_event

        self.feature_visit_evnet_keys = Tokenizers_visit_event.keys()
        self.feature_monitor_event_keys = Tokenizers_monitor_event.keys()
        self.dropout = torch.nn.Dropout(p=dropout)

        self.device = device

        self.embeddings = nn.ModuleDict()
        # 为每种feature添加一种嵌入
        for feature_key in self.feature_visit_evnet_keys:
            tokenizer = self.visit_event_token[feature_key]
            self.embeddings[feature_key] = nn.Embedding(
                tokenizer.get_vocabulary_size(),
                self.embedding_dim,
                padding_idx=tokenizer.get_padding_index(),
            )
            # torch.nn.init.xavier_uniform_(self.embeddings[feature_key].weight)
        for feature_key in self.feature_monitor_event_keys:
            tokenizer = self.monitor_event_token[feature_key]
            self.embeddings[feature_key] = nn.Embedding(
                tokenizer.get_vocabulary_size(),
                self.embedding_dim,
                padding_idx=tokenizer.get_padding_index(),
            )
            # torch.nn.init.xavier_uniform_(self.embeddings[feature_key].weight)

        self.monitor_combine = nn.ModuleDict()
        # 为monitor融合的时候添加一个全连接层
        for feature_key in self.feature_monitor_event_keys:
            self.monitor_combine[feature_key] = nn.Sequential(
                torch.nn.ReLU(),
                torch.nn.Linear(self.embedding_dim * 2, self.embedding_dim)
            )

        self.monitor_fc = nn.ModuleDict()
        # 为monitor输出的时候添加一个全连接层
        for feature_key in self.feature_monitor_event_keys:
            self.monitor_fc[feature_key] = nn.Sequential(
                torch.nn.ReLU(),
                torch.nn.Linear(self.embedding_dim * 2, self.embedding_dim)
            )

        self.visit_gru = nn.ModuleDict()
        # 为每种feature添加一种gru
        for feature_key in self.feature_visit_evnet_keys:
            self.visit_gru[feature_key] = torch.nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)
        for feature_key in self.feature_monitor_event_keys:
            self.visit_gru[feature_key] = torch.nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)

        self.monitor_gru = nn.ModuleDict()
        # 为每种feature添加一种gru
        for feature_key in self.feature_monitor_event_keys:
            self.monitor_gru[feature_key] = torch.nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)

        item_num = int(len(Tokenizers_monitor_event.keys()) / 2) + 3
        self.fc_patient = nn.Sequential(
            torch.nn.ReLU(),
            nn.Linear(2 * item_num * self.embedding_dim, output_size)
        )

    def forward(self, batchdata):

        patient_num = len(batchdata['procedures'])
        visit_emb_list = []

        """处理lab, inj"""
        feature_paris = list(zip(*[iter(self.feature_monitor_event_keys)] * 2))
        # 迭代处理每一对
        for feature_key1, feature_key2 in feature_paris:
            monitor_emb_list = []
            # 先聚合monitor层面，生成batch_size个病人的多次就诊的表征，batch_size * (1, visit, embedding)
            for patient in range(patient_num):
                x1 = self.monitor_event_token[feature_key1].batch_encode_3d(
                    batchdata[feature_key1][patient], max_length=(400, 1024)
                )
                x1 = torch.tensor(x1, dtype=torch.long, device=self.device)
                x2 = self.monitor_event_token[feature_key2].batch_encode_3d(
                    batchdata[feature_key2][patient], max_length=(400, 1024)
                )
                x2 = torch.tensor(x2, dtype=torch.long, device=self.device)
                # (visit, monitor, event)

                # 计算每个样本的有效长度，并将最小值设置为 1
                lengths = (x1.sum(dim=-1) != 0).sum(dim=-1)
                lengths = torch.clamp(lengths, min=1)

                x1 = self.dropout(self.embeddings[feature_key1](x1))
                x2 = self.dropout(self.embeddings[feature_key2](x2))
                # (visit, monitor, event, embedding_dim)

                # 和上面的二选一
                x = torch.mul(x1, x2)
                # (visit, monitor, event, embedding_dim)

                x = torch.sum(x, dim=2)
                # (visit, monitor, embedding_dim)

                packed_x = nn.utils.rnn.pack_padded_sequence(x, lengths.to('cpu'), batch_first=True,
                                                             enforce_sorted=False)
                packed_output, hidden = self.monitor_gru[feature_key1](packed_x)
                output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
                # output: (visit, monitor, embedding_dim), hidden: (1, visit, embedding_dim)

                # output, hidden = self.monitor_gru[feature_key1](x)
                # output:(visit, monitor, embedding_dim), hidden:(1, visit, embedding_dim)

                # 这里不加入线性层会好一些
                # hidden = torch.cat([hidden, hidden], dim=-1)
                # hidden = self.monitor_fc[feature_key1](hidden)
                # (1, visit, embedding_dim)
                monitor_emb_list.append(hidden.squeeze(dim=0))

            # 聚合visit层面
            x = torch.nn.utils.rnn.pad_sequence(monitor_emb_list, batch_first=True)
            # (patient, max_visit, embedding_dim)

            output, hidden = self.visit_gru[feature_key1](x)
            # output:(patient, visit, embedding_dim), hidden:(1, patient, embedding_dim)

            visit_emb_list.append(hidden.squeeze(dim=0))
            # (patient, visit, monitor, event)

        """处理cond, proc, drug"""
        # visit_emb_list = []
        for feature_key in self.feature_visit_evnet_keys:
            x = self.visit_event_token[feature_key].batch_encode_3d(
                batchdata[feature_key]
            )
            x = torch.tensor(x, dtype=torch.long, device=self.device)
            # (patient, visit, event)

            x = self.dropout(self.embeddings[feature_key](x))
            # (patient, visit, event, embedding_dim)

            x = torch.sum(x, dim=2)
            # (patient, visit, embedding_dim)

            output, hidden = self.visit_gru[feature_key](x)
            # output:(patient, visit, embedding_dim), hidden:(1, patient, embedding_dim)

            visit_emb_list.append(hidden.squeeze(dim=0))

        patient_emb = torch.cat(visit_emb_list, dim=-1)
        patient_emb = torch.cat([patient_emb, patient_emb], dim=-1)
        # (patient, 2 * embedding_dim)

        logits = self.fc_patient(patient_emb)
        # (patient, label_size)
        return logits
