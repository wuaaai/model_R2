import torch.nn as nn
import torch.nn
import torch.nn.functional as F
from pyhealth.medcode import InnerMap
from torch.nn.utils.rnn import unpack_sequence


class Base1_2(nn.Module):
    def __init__(
            self,
            Tokenizers_visit_event,
            Tokenizers_monitor_event,
            output_size,
            device,
            embedding_dim=128,
            dropout=0.7
    ):
        super(Base1_2, self).__init__()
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

        self.gru_layers_visit = nn.ModuleDict()
        # 为每种feature添加一种gru
        for feature_key in self.feature_visit_evnet_keys:
            self.gru_layers_visit[feature_key] = torch.nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)
        for feature_key in self.feature_monitor_event_keys:
            self.gru_layers_visit[feature_key] = torch.nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)

        self.gru_layers_monitor = nn.ModuleDict()
        # 为每种feature添加一种gru
        for feature_key in self.feature_monitor_event_keys:
            self.gru_layers_monitor[feature_key] = torch.nn.GRU(self.embedding_dim, self.embedding_dim,
                                                                batch_first=True)

        self.fc_patient = nn.Linear(4 * self.embedding_dim, output_size)

    def forward(self, batchdata):
        patient_num = len(batchdata['lab_item'])
        patient_emb = []
        lab_emb = []
        inj_emb = []

        for patient in range(patient_num):
            # 本来想弄成4d的batch，但是容易造成猪脑过载，而且后续加上一些其他的概念，过大的batch可能没有更好的效果
            """处理lab"""
            x1 = self.monitor_event_token['lab_item'].batch_encode_3d(
                batchdata['lab_item'][patient],
            )
            x2 = self.monitor_event_token['lab_flag'].batch_encode_3d(
                batchdata['lab_flag'][patient],
            )
            x1 = torch.tensor(x1, dtype=torch.long, device=self.device)
            x2 = torch.tensor(x2, dtype=torch.long, device=self.device)
            # (visit, monitor, event)

            # # 计算每个样本的有效长度，并将最小值设置为 1
            # lengths = (x1.sum(dim=-1) != 0).sum(dim=-1)
            # lengths = torch.clamp(lengths, min=1)

            x1 = self.dropout(self.embeddings['lab_item'](x1))
            x2 = self.dropout(self.embeddings['lab_flag'](x2))
            # (visit, monitor, event, embedding_dim)

            x = torch.mul(x1, x2)
            # (visit, monitor, event, embedding_dim)

            x = torch.sum(x, dim=2)
            # (visit, monitor, embedding_dim)

            output, hidden = self.gru_layers_monitor['lab_item'](x)
            # packed_input = nn.utils.rnn.pack_padded_sequence(x, lengths.to('cpu'), batch_first=True,
            #                                                  enforce_sorted=False)
            # packed_output, _ = self.gru_layers_monitor['lab_item'](packed_input)
            # output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
            # output:(visit, monitor, embedding_dim), hidden:(1, visit, embedding_dim)

            # # 利用effective_indices只取每条记录的最后一次结果
            # effective_indices = (lengths - 1).unsqueeze(1).expand(-1, output.size(2)).to(dtype=torch.int64)
            # output = output.gather(1, effective_indices.unsqueeze(1)).squeeze(dim=1).unsqueeze(dim=0)
            # (1, visit, embedding)

            lab_emb.append(hidden)

            """处理inj"""
            # 还没处理好这个文件

        # 整合lab
        max_len = max(lab.size(1) for lab in lab_emb)
        # 填充张量并堆叠
        lab_emb2 = []
        lengths = []
        for lab in lab_emb:
            lengths.append(lab.size(1))
            padding = (0, 0, 0, max_len - lab.size(1))  # (left, right, top, bottom)
            padded_tensor = torch.nn.functional.pad(lab, padding)
            lab_emb2.append(padded_tensor)
        x = torch.cat(lab_emb2, dim=0)
        # (patient,visit,embedding)

        # lengths = torch.tensor(lengths, dtype=torch.int, device=self.device)
        output, hidden = self.gru_layers_visit['lab_item'](x)
        # packed_input = nn.utils.rnn.pack_padded_sequence(x, lengths.to('cpu'), batch_first=True, enforce_sorted=False)
        # packed_output, hidden = self.gru_layers_visit['lab_item'](packed_input)
        # output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        # output:(patient, visit, embedding_dim), hidden:(1, patient, embedding_dim)

        # # 利用effective_indices只取每条记录的最后一次结果
        # effective_indices = (lengths - 1).unsqueeze(1).expand(-1, output.size(2)).to(dtype=torch.int64)
        # output = output.gather(1, effective_indices.unsqueeze(1)).squeeze(1)
        # (patient, embedding)

        patient_emb.append(hidden.squeeze(dim=0))

        for feature_key in self.feature_visit_evnet_keys:
            x = self.visit_event_token[feature_key].batch_encode_3d(
                batchdata[feature_key],
            )
            x = torch.tensor(x, dtype=torch.long, device=self.device)
            # (patient, visit, event)

            # # 计算每个样本的有效长度，并将最小值设置为 1
            # lengths = (x.sum(dim=-1) != 0).sum(dim=-1)
            # lengths = torch.clamp(lengths, min=1)

            x = self.dropout(self.embeddings[feature_key](x))
            # (patient, visit, event, embedding_dim)

            x = torch.sum(x, dim=2)
            # (patient, visit, embedding_dim)

            output, hidden = self.gru_layers_visit[feature_key](x)
            # packed_input = nn.utils.rnn.pack_padded_sequence(x, lengths.to('cpu'), batch_first=True,
            #                                                  enforce_sorted=False)
            # packed_output, _ = self.gru_layers_visit[feature_key](packed_input)
            # output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
            #
            # # 利用effective_indices只取每条记录的最后一次结果
            # effective_indices = (lengths - 1).unsqueeze(1).expand(-1, output.size(2)).to(dtype=torch.int64)
            # output = output.gather(1, effective_indices.unsqueeze(1)).squeeze(1)
            # (patient, embedding)

            patient_emb.append(hidden.squeeze(dim=0))

        patient_emb = torch.cat(patient_emb, dim=-1)
        # (patient, label_size)
        logits = self.fc_patient(patient_emb)
        # obtain y_true, loss, y_prob
        return logits
