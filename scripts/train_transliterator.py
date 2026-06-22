import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import random
import argparse
import os

class TransliterationDataset(Dataset):
    def __init__(self, pairs, hebrew_char2idx, english_char2idx):
        self.pairs = pairs
        self.h_char2idx = hebrew_char2idx
        self.e_char2idx = english_char2idx

    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        hebrew, english = self.pairs[idx]
        src = [self.h_char2idx[c] for c in hebrew]
        trg = [self.e_char2idx['<SOS>']] + [self.e_char2idx[c] for c in english] + [self.e_char2idx['<EOS>']]
        return torch.tensor(src, dtype=torch.long), torch.tensor(trg, dtype=torch.long)
    
def collate_fn(batch):
    src_batch, trg_batch = zip(*batch)
    src_lens = [len(x) for x in src_batch]
    trg_lens = [len(x) for x in trg_batch]
    src_padded = nn.utils.rnn.pad_sequence(src_batch, padding_value=0)
    trg_padded = nn.utils.rnn.pad_sequence(trg_batch, padding_value=0)
    return src_padded, trg_padded, src_lens, trg_lens


class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim=32, hid_dim=128, n_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, n_layers, bidirectional=True)
        self.fc = nn.Linear(hid_dim * 2, hid_dim)
    
    def forward(self, src):
        embedded = self.embedding(src)
        outputs, hidden = self.rnn(embedded)
        hidden = torch.tanh(self.fc(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)))
        return outputs, hidden

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim=32, hid_dim=128, n_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, n_layers)
        self.fc_out = nn.Linear(hid_dim, output_dim)

    def forward(self, input, hidden):
        input = input.unsqueeze(0)
        embedded = self.embedding(input)
        output, hidden = self.rnn(embedded, hidden.unsqueeze(0))
        return self.fc_out(output.squeeze(0)), hidden.squeeze(0)
    
def train(model, dataloader, optimizer, criterion, device, teacher_forcing_ratio=0.5):
    model.train()
    epoch_loss = 0
    for src, trg, _, _ in dataloader:
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()
        batch_size = src.shape[1]
        max_trg_len = trg.shape[0]

        encoder = model['encoder']
        decoder = model['decoder']

        _, hidden = encoder(src)

        input = trg[0,:] # <SOS>
        loss = 0
        for t in range(1, max_trg_len):
            output, hidden = decoder(input, hidden)
            loss += criterion(output, trg[t])
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = trg[t] if teacher_force else top1
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() / (max_trg_len - 1)
    return epoch_loss / len(dataloader)

def evaluate(model, dataloader, criterion, device):
    model['encoder'].eval()
    model['decoder'].eval()
    epoch_loss = 0
    with torch.no_grad():
        for src, trg, _, _ in dataloader:
            src, trg = src.to(device), trg.to(device)
            batch_size = src.shape[1]
            max_trg_len = trg.shape[0]
            encoder = model['encoder']
            decoder = model['decoder']
            _, hidden = encoder(src)
            input = trg[0,:] # <SOS>
            loss = 0
            for t in range(1, max_trg_len):
                output, hidden = decoder(input, hidden)
                top1 = output.argmax(1)
                input = top1
                loss += criterion(output, trg[t])
            epoch_loss += loss.item() / (max_trg_len - 1)
    return epoch_loss / len(dataloader)

# DATA LOADING HELPERS

def read_pairs(path):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                hebrew, english = line.split('\t')
                pairs.append((hebrew, english))
            except ValueError:
                continue
    return pairs

def build_vocab(pairs):
    h_chars = set(c for w, _ in pairs for c in w)
    e_chars = set(c for _, w in pairs for c in w)
    e_chars.update(['<SOS>', '<EOS>'])
    h_char2idx = {c: i+1 for i, c in enumerate(sorted(h_chars))}
    h_char2idx['<PAD>'] = 0
    e_char2idx = {c: i+1 for i, c in enumerate(sorted(e_chars))}
    e_char2idx['<PAD>'] = 0
    return h_char2idx, e_char2idx

# MAIN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/clean_pairs.tsv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--save", default="seq2seq_model.pt")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    pairs = read_pairs(args.data)
    random.shuffle(pairs)
    n = len(pairs)
    train_pairs = pairs[:int(0.8*n)]
    val_pairs = pairs[int(0.8*n):int(0.9*n)]
    test_pairs = pairs[int(0.9*n):]

    h_char2idx, e_char2idx = build_vocab(pairs)
    idx2e = {i: c for c, i in e_char2idx.items()}

    train_ds = TransliterationDataset(train_pairs, h_char2idx, e_char2idx)
    val_ds = TransliterationDataset(val_pairs, h_char2idx, e_char2idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate_fn)

    encoder = Encoder(len(h_char2idx)).to(device)
    decoder = Decoder(len(e_char2idx)).to(device)

    model = {'encoder': encoder, 'decoder': decoder}
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(1, args.epochs + 1):
        train_loss = train(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    torch.save({
        'encoder_state': encoder.state_dict(),
        'decoder_state': decoder.state_dict(),
        'h_char2idx': h_char2idx,
        'e_char2idx': e_char2idx
    }, args.save)
    print(f"Model saved to {args.save}")


if __name__ == "__main__":
    main()


#FINISH