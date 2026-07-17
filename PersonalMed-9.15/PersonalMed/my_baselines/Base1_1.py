import torch.nn as nn
import torch.nn
import torch.nn.functional as F
from pyhealth.medcode import InnerMap
from torch.nn.utils.rnn import unpack_sequence


class Base1_1(nn.Module):
    def __init__(
            self,
            Tokenizers,
            Tokenizers_lab,
            output_size,
            device,
            embedding_dim=128,
            dropout=0.7
    ):
        super(Base1_1, self).__init__()
        self.embedding_dim = embedding_dim
        self.event_token = Tokenizers
        self.lab_token = Tokenizers_lab

        self.feature_keys = Tokenizers.keys()
        self.lab_keys = Tokenizers_lab.keys()
        self.dropout = torch.nn.Dropout(p=dropout)

        self.device = device

        self.embeddings = nn.ModuleDict()
        # 为每种feature添加一种嵌入
        for feature_key in self.feature_keys:
            self.add_embedding_layer(feature_key)
        for feature_key in self.lab_keys:
            self.add_lab_embedding_layer(feature_key)

        self.gru_layers_visit = nn.ModuleDict()
        self.lstm_layers_time = nn.ModuleDict()
        # 为每种feature添加一种gru
        for feature_key in list(self.feature_keys) + ['lab_item']:
            self.add_gru_layer(feature_key)
        for feature_key in self.lab_keys:
            self.add_lstm_layer(feature_key)

        self.fc_lstm = nn.Linear(2 * self.embedding_dim, self.embedding_dim)

        self.fc_patient = nn.Linear(4 * self.embedding_dim, output_size)

    def add_embedding_layer(self, feature_key: str):
        tokenizer = self.event_token[feature_key]
        self.embeddings[feature_key] = nn.Embedding(
            tokenizer.get_vocabulary_size(),
            self.embedding_dim,
            padding_idx=tokenizer.get_padding_index(),
        )

    def add_lab_embedding_layer(self, feature_key: str):
        tokenizer = self.lab_token[feature_key]
        self.embeddings[feature_key] = nn.Embedding(
            tokenizer.get_vocabulary_size(),
            self.embedding_dim,
            padding_idx=tokenizer.get_padding_index(),
        )

    def add_gru_layer(self, feature_key: str):
        self.gru_layers_visit[feature_key] = torch.nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)

    def add_lstm_layer(self, feature_key: str):
        self.lstm_layers_time[feature_key] = \
            nn.LSTM(self.embedding_dim, self.embedding_dim, bidirectional=True, batch_first=True)

    def forward(self, batchdata):
        patient_num = len(batchdata['conditions'])
        patient_emb = []

        for patient in range(patient_num):
            all_emb_seq = {
                'conditions': [],
                'procedures': [],
                'drugs_hist': [],
                'lab_item': [],
            }
            visit_num = len(batchdata['conditions'][patient])
            for visit in range(visit_num):
                # 生成三个主要event的嵌入
                for feature_key in self.feature_keys:
                    x = self.event_token[feature_key].convert_tokens_to_indices(batchdata[feature_key][patient][visit])
                    x = torch.tensor(x, dtype=torch.long, device=self.device)
                    # (,event)
                    x = self.dropout(self.embeddings[feature_key](x))
                    # (event, embedding_dim)
                    x = torch.sum(x, dim=0).unsqueeze(dim=0)
                    # (visit, embedding_dim)
                    all_emb_seq[feature_key].append(x)

                lab_seq = []
                time_num = len(batchdata['lab_item'][patient][visit])
                for time in range(time_num):
                    # 生成lab的嵌入
                    x1 = self.lab_token['lab_item'].convert_tokens_to_indices(
                        batchdata['lab_item'][patient][visit][time])
                    x1 = torch.tensor(x1, dtype=torch.long, device=self.device)
                    # (,event)
                    x1 = self.dropout(self.embeddings['lab_item'](x1))
                    # (event, embedding_dim)

                    # 生成lab_flag的嵌入
                    x2 = self.lab_token['lab_flag'].convert_tokens_to_indices(
                        batchdata['lab_flag'][patient][visit][time])
                    x2 = torch.tensor(x2, dtype=torch.long, device=self.device)
                    # (,event)
                    x2 = self.dropout(self.embeddings['lab_flag'](x2))
                    # (event, embedding_dim)

                    # 将item和flag乘起来
                    x = torch.mul(x1, x2)
                    # (event, embedding_dim)

                    x = torch.sum(x, dim=0).unsqueeze(dim=0)
                    # (time, embedding_dim)
                    lab_seq.append(x)
                x = torch.cat(lab_seq, dim=0).unsqueeze(0)
                # (visit, time, embedding)
                lstm_out, _ = self.lstm_layers_time['lab_item'](x)
                x = lstm_out[:, -1, :]
                x = self.fc_lstm(x)
                # (visit, embedding)
                all_emb_seq['lab_item'].append(x)

            for feature_key in list(self.feature_keys) + ['lab_item']:
                all_emb_seq[feature_key] = torch.cat(all_emb_seq[feature_key], dim=0).unsqueeze(dim=0)
                _, x = self.gru_layers_visit[feature_key](all_emb_seq[feature_key])
                # (patient,visit,embedding)
                all_emb_seq[feature_key] = x.squeeze(dim=1)
                # (patient,embedding)

            # (patient,embedding)
            patient_repr = torch.cat(
                [all_emb_seq[feature_key] for feature_key in list(self.feature_keys) + ['lab_item']], dim=-1)
            # (patient,4*embedding)
            patient_emb.append(patient_repr)

        patient_emb = torch.cat(patient_emb, dim=0)
        # (patient, label_size)
        logits = self.fc_patient(patient_emb).squeeze(dim=1)

        return logits