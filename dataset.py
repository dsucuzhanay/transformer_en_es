import torch

from tokenizers import Tokenizer
from torch.utils.data import Dataset

class BilingualDataset(Dataset):

    def __init__(
            self,
            data,
            src_tokenizer: Tokenizer,
            tgt_tokenizer: Tokenizer,
            src_lang: str,
            tgt_lang: str,
            seq_length: int
        ):
        super().__init__()

        self.data = data
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.seq_length = seq_length

        # SOS, EOS, PAD tokens have the same IDs in both tokenizers
        self.sos_id = self.src_tokenizer.token_to_id("[SOS]")
        self.eos_id = self.src_tokenizer.token_to_id("[EOS]")
        self.pad_id = self.src_tokenizer.token_to_id("[PAD]")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        src_sentence = item['translation'][self.src_lang]
        tgt_sentence = item['translation'][self.tgt_lang]

        src_ids = self.src_tokenizer.encode(src_sentence).ids
        tgt_ids = self.tgt_tokenizer.encode(tgt_sentence).ids
        label_ids = self.tgt_tokenizer.encode(tgt_sentence).ids

        # number of padding tokens to add
        src_pad_length = self.seq_length - len(src_ids) - 2
        tgt_pad_length = self.seq_length - len(tgt_ids) - 1

        # add SOS and EOS tokens, and padding to source input
        src_ids = [self.sos_id] + src_ids + [self.eos_id] + ([self.pad_id] * src_pad_length)
        # add SOS token and padding to target input
        tgt_ids = [self.sos_id] + tgt_ids + ([self.pad_id] * tgt_pad_length)
        # add EOS token and padding to target label
        label_ids = label_ids + [self.eos_id] + ([self.pad_id] * tgt_pad_length)

        assert len(src_ids) == self.seq_length
        assert len(tgt_ids) == self.seq_length
        assert len(label_ids) == self.seq_length

        src_mask = [1 if id != self.pad_id else 0 for id in src_ids]
        tgt_mask = [1 if id != self.pad_id else 0 for id in tgt_ids]
        causal_mask = torch.tril(torch.ones((self.seq_length, self.seq_length), dtype=torch.uint8))     # lower triangular matrix
        tgt_mask = torch.tensor(tgt_mask, dtype=torch.uint8).unsqueeze(0).expand(self.seq_length, -1)   # square matrix
        combined_mask = causal_mask * tgt_mask

        return {
            'src_ids': torch.tensor(src_ids, dtype=torch.long),                                 # (seq_len)
            'src_mask': torch.tensor(src_mask, dtype=torch.uint8).unsqueeze(0).unsqueeze(0),    # (1, 1, seq_len)
            "src_sentence": src_sentence,
            'tgt_ids': torch.tensor(tgt_ids, dtype=torch.long),                                 # (seq_len)
            'tgt_mask': combined_mask.unsqueeze(0),                                             # (1, seq_len, seq_len)
            "tgt_sentence": tgt_sentence,
            'label_ids': torch.tensor(label_ids, dtype=torch.long)                              # (seq_len)
        }