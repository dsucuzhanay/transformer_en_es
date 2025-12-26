import os
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torch.optim import Adam
from torchmetrics.text import BLEUScore, WordErrorRate, CharErrorRate

from dataset import BilingualDataset
from model import Transformer

from datasets import load_dataset, load_from_disk
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

from typing import Optional
from tqdm import tqdm
from pathlib import Path

def beam_search_decode(
        model: Transformer,
        encoder_input: torch.Tensor,
        encoder_mask: torch.Tensor,
        seq_length: int,
        sos_id: int,
        eos_id: int,
        beam_size: int,
        device: torch.device
    ) -> torch.Tensor:

    encoder_output = model.encode(src=encoder_input, src_mask=encoder_mask)     # (1, seq_len, d_model)
    decoder_input = torch.full((1, 1), sos_id, dtype=torch.long).to(device)     # (1, 1)

    candidates = [(decoder_input, 0.0)]   # list of tuples (decoder_input, score)

    for _ in range(seq_length - 1):
        all_candidates = []

        for seq, score in candidates:

            # if the sequence already ended with eos token, skip expanding it
            if seq[0][-1].item() == eos_id:
                all_candidates.append((seq, score))
                continue

            # decoder_input.size(1) increments by 1 each iteration
            # lower triangular matrix
            decoder_mask = torch.tril(
                torch.ones((seq.size(1), seq.size(1)), dtype=torch.uint8)   # (1, 1, decoder_input.size(1), decoder_input.size(1))
            ).unsqueeze(0).unsqueeze(0).to(device)

            decoder_output = model.decode(      # (1, decoder_input.size(1), d_model)
                tgt=seq,
                memory=encoder_output,
                src_mask=encoder_mask,
                tgt_mask=decoder_mask
            )

            # only the last token is passed to the projection layer
            # decoder_output[:, -1]: (1, d_model)
            model_output = model.project(decoder_output[:, -1])             # (1, d_model) -> (1, tgt_vocab_size)
            log_probs = nn.functional.log_softmax(model_output, dim=-1)     # (1, tgt_vocab_size)

            topk_log_probs, topk_indices = torch.topk(log_probs, beam_size, dim=-1)   # (1, beam_size)

            for k in range(beam_size):
                next_token = topk_indices[0, k].unsqueeze(0).unsqueeze(0)    # (1, 1)
                new_seq = torch.cat([seq, next_token], dim=1)                # (1, seq.size(1) + 1)
                new_score = score + topk_log_probs[0, k].item()
                all_candidates.append((new_seq, new_score))

        # select top beam_size sequences
        ordered = sorted(all_candidates, key=lambda x: x[1], reverse=True)
        candidates = ordered[:beam_size]

        # check if all the candidates have reached the eos token
        if all([candidate[0][-1].item() == eos_id for candidate, _ in candidates]):
            break
    
    return candidates[0][0].squeeze() # (seq.size(1))

def greedy_search_decode(
        model: Transformer,
        encoder_input: torch.Tensor,
        encoder_mask: torch.Tensor,
        seq_length: int,
        sos_id: int,
        eos_id: int,
        device: torch.device
    ) -> torch.Tensor:

    encoder_output = model.encode(src=encoder_input, src_mask=encoder_mask)     # (1, seq_len, d_model)
    decoder_input = torch.full((1, 1), sos_id, dtype=torch.long).to(device)     # (1, 1)

    for _ in range(seq_length - 1):

        # decoder_input.size(1) increments by 1 each iteration
        # lower triangular matrix
        decoder_mask = torch.tril(
            torch.ones((decoder_input.size(1), decoder_input.size(1)), dtype=torch.uint8)   # (1, 1, decoder_input.size(1), decoder_input.size(1))
        ).unsqueeze(0).unsqueeze(0).to(device)

        decoder_output = model.decode(      # (1, decoder_input.size(1), d_model)
            tgt=decoder_input,
            memory=encoder_output,
            src_mask=encoder_mask,
            tgt_mask=decoder_mask
        )

        # only the last token is passed to the projection layer
        # decoder_output[:, -1]: (1, d_model)
        model_output = model.project(decoder_output[:, -1])             # (1, d_model) -> (1, tgt_vocab_size)
        next_token = model_output.argmax(dim=-1, keepdim=True)          # (1, 1)
        decoder_input = torch.cat([decoder_input, next_token], dim=1)   # (1, decoder_input.size(1) + 1)

        if next_token.item() == eos_id:
            break
    
    return decoder_input.squeeze(0)     # (decoder_input.size(1))

def validate_model(
        model: Transformer,
        val_dataloader: DataLoader,
        tgt_tokenizer: Tokenizer,
        seq_length: int,
        print_msg: callable,
        device: torch.device,
        greedy_search: bool = False,
        beam_search: bool = True,
        beam_size: int = 3,
        number_examples: int = 5,
        writer: Optional[SummaryWriter] = None,
        global_step: Optional[int] = None
    ):
    
    count = 0
    max_prints = 5
    target_sentences = []
    predicted_sentences = []

    model.eval()
    with torch.no_grad():
        
        for batch in val_dataloader:
            count += 1
            encoder_input = batch['src_ids'].to(device)     # (1, seq_len)
            encoder_mask = batch['src_mask'].to(device)     # (1, 1, 1, seq_len)

            model_output_greedy = None
            model_output_beam = None
            predicted_sentence_greedy = None
            predicted_sentence_beam = None

            if greedy_search:
                model_output_greedy = greedy_search_decode(
                    model,
                    encoder_input,
                    encoder_mask,
                    seq_length,
                    sos_id=tgt_tokenizer.token_to_id("[SOS]"),
                    eos_id=tgt_tokenizer.token_to_id("[EOS]"),
                    device=device
                )

            if beam_search:
                model_output_beam = beam_search_decode(
                    model,
                    encoder_input,
                    encoder_mask,
                    seq_length,
                    sos_id=tgt_tokenizer.token_to_id("[SOS]"),
                    eos_id=tgt_tokenizer.token_to_id("[EOS]"),
                    beam_size=beam_size,
                    device=device
                )

            source_sentence = batch['src_sentence'][0]
            target_sentence = batch['tgt_sentence'][0]
            if model_output_greedy is not None:
                predicted_sentence_greedy = tgt_tokenizer.decode(model_output_greedy.detach().cpu().numpy())
            if model_output_beam is not None:
                predicted_sentence_beam = tgt_tokenizer.decode(model_output_beam.detach().cpu().numpy())

            target_sentences.append(target_sentence)
            predicted_sentences.append(predicted_sentence_beam if predicted_sentence_beam is not None else predicted_sentence_greedy)

            if count <= max_prints:
                print_msg('='*50)
                print_msg(f"{'SOURCE:':>20}{source_sentence}")
                print_msg(f"{'TARGET:':>20}{target_sentence}")
                if predicted_sentence_greedy is not None:
                    print_msg(f"{'PREDICTED (Greedy):':>20}{predicted_sentence_greedy}")
                if predicted_sentence_beam is not None:
                    print_msg(f"{'PREDICTED (Beam):':>20}{predicted_sentence_beam}")

            if count == number_examples:
                break
    
    cer = CharErrorRate()(predicted_sentences, target_sentences)
    wer = WordErrorRate()(predicted_sentences, target_sentences)
    bleu = BLEUScore()(predicted_sentences, [[t] for t in target_sentences])

    print_msg('='*50)
    print_msg(f"{'Char Error Rate: ':>17}{cer:.3f}")
    print_msg(f"{'Word Error Rate: ':>17}{wer:.3f}")
    print_msg(f"{'BLEU Score: ':>17}{bleu:.3f}")
    print_msg('='*50)

    if writer:
        writer.add_scalar('Char Error Rate', cer, global_step)
        writer.flush()

        writer.add_scalar('Word Error Rate', wer, global_step)
        writer.flush()

        writer.add_scalar('BLEU Score', bleu, global_step)
        writer.flush()

def get_all_sentences(dataset, lang):
    for item in dataset:
        yield item['translation'][lang]

def get_tokenizer(
        tokenizer_path: Path,
        dataset: Optional[object] = None,
        lang: Optional[str] = None
    ) -> Tokenizer:

    if tokenizer_path.exists():
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    else:
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[SOS]", "[EOS]"], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(dataset, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    return tokenizer

def get_datasets(
        src_lang: str,
        tgt_lang: str,
        batch_size: int,
        seq_length: int,
        base_path: Path
    ) -> tuple[DataLoader, DataLoader, Tokenizer, Tokenizer]:

    folder_name = base_path / f"datasets/{src_lang}_{tgt_lang}"
    train_data_path = Path(f"{folder_name}/train")
    val_data_path = Path(f"{folder_name}/val")
    src_tokenizer_path = Path(f"{folder_name}/tokenizer_{src_lang}.json")
    tgt_tokenizer_path = Path(f"{folder_name}/tokenizer_{tgt_lang}.json")

    if train_data_path.exists() and val_data_path.exists():
        # load from disk
        train_data = load_from_disk(train_data_path)
        val_data = load_from_disk(val_data_path)
        src_tokenizer = get_tokenizer(src_tokenizer_path)
        tgt_tokenizer = get_tokenizer(tgt_tokenizer_path)

    else:
        # download dataset from Hugging Face
        raw_data = load_dataset("opus_books", f'{src_lang}-{tgt_lang}', split="train")

        # remove first translation (wrong)
        raw_data = raw_data.select(range(1, len(raw_data)))

        # filter out sentences by length
        max_length = seq_length - 2     # account for sos and eos tokens
        raw_data = raw_data.filter(
            lambda x: len(x["translation"][src_lang]) < max_length and len(x["translation"][tgt_lang]) < max_length
        )

        # re-index
        raw_data = raw_data.map(lambda x, i: {**x, "id": i}, with_indices=True)

        # split into training and validation sets
        train_size = int(0.9 * len(raw_data))
        val_size = len(raw_data) - train_size
        train_data, val_data = random_split(raw_data, [train_size, val_size])

        # save train and val data to disk
        raw_data.select(train_data.indices).save_to_disk(train_data_path)
        raw_data.select(val_data.indices).save_to_disk(val_data_path)

        # create tokenizers
        src_tokenizer = get_tokenizer(src_tokenizer_path, raw_data, src_lang)
        tgt_tokenizer = get_tokenizer(tgt_tokenizer_path, raw_data, tgt_lang)

    train_dataset = BilingualDataset(train_data, src_tokenizer, tgt_tokenizer, src_lang, tgt_lang, seq_length)
    val_dataset = BilingualDataset(val_data, src_tokenizer, tgt_tokenizer, src_lang, tgt_lang, seq_length)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=True)

    return train_dataloader, val_dataloader, src_tokenizer, tgt_tokenizer

def train_model(
        src_lang: str,
        tgt_lang: str,
        num_epochs: int,
        batch_size: int,
        seq_length: int,
        train_in_colab: bool
    ):

    # region paths

    base_path = Path('.')
    if train_in_colab:
        base_path = Path('/content/drive/MyDrive/transformer')
        os.makedirs(base_path, exist_ok=True)

    summary_folder = base_path / 'runs'
    os.makedirs(summary_folder, exist_ok=True)
    model_folder = base_path / 'models'
    os.makedirs(model_folder, exist_ok=True)

    files = sorted(model_folder.glob('model_epoch_*.pt'))
    model_path = files[-1] if files else None

    # endregion paths
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    train_dataloader, val_dataloader, src_tokenizer, tgt_tokenizer = get_datasets(
        src_lang,
        tgt_lang,
        batch_size,
        seq_length,
        base_path
    )
    
    model = Transformer(
        src_vocab_size=src_tokenizer.get_vocab_size(),
        tgt_vocab_size=tgt_tokenizer.get_vocab_size()
    ).to(device)

    writer = SummaryWriter(str(summary_folder))
    optimizer = Adam(model.parameters(), lr=0.0001, eps=1e-9)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_tokenizer.token_to_id("[PAD]"), label_smoothing=0.1).to(device)

    initial_epoch = 0
    global_step = 0

    if model_path is not None and model_path.exists():
        print(f'Loading model {str(model_path)}')
        state = torch.load(str(model_path))
        initial_epoch = state['epoch'] + 1
        global_step = state['global_step']
        model.load_state_dict(state['model_state'])
        optimizer.load_state_dict(state['optimizer_state'])

    for epoch in range(initial_epoch, num_epochs):
        torch.cuda.empty_cache()
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f'Processing Epoch {epoch:02d}')

        for batch in batch_iterator:

            encoder_input = batch['src_ids'].to(device)     # (b, seq_len)
            decoder_input = batch['tgt_ids'].to(device)     # (b, seq_len)
            encoder_mask = batch['src_mask'].to(device)     # (b, 1, 1, seq_len)
            decoder_mask = batch['tgt_mask'].to(device)     # (b, 1, seq_len, seq_len)
            labels = batch['label_ids'].to(device)          # (b, seq_len)

            model_output = model(encoder_input, decoder_input, encoder_mask, decoder_mask)  # (b, seq_len, tgt_vocab_size)

            # CrossEntropyLoss expects model_output as logits
            # model_output: (b * seq_length, tgt_vocab_size)
            # labels: (b * seq_length)
            loss = loss_fn(model_output.view(-1, model_output.size(-1)), labels.view(-1))

            # print on tqdm bar and TensorBoard
            batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})
            writer.add_scalar('Training Loss', loss.item(), global_step)
            writer.flush()

            # backpropagation
            loss.backward()

            # weight update
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
        
        batch_iterator.disable = True   # disable to avoid interleaved prints
        validate_model(
            model=model,
            val_dataloader=val_dataloader,
            tgt_tokenizer=tgt_tokenizer,
            seq_length=seq_length,
            print_msg=lambda msg: batch_iterator.write(msg),
            device=device,
            writer=writer,
            global_step=global_step
        )
        batch_iterator.disable = False

        model_path = model_folder / f'model_epoch_{epoch:03d}.pt'

        torch.save({
            'epoch': epoch,
            'global_step': global_step,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
        }, str(model_path))

def translate_sentence(
        model: Transformer,
        sentence: str,
        src_tokenizer: Tokenizer,
        tgt_tokenizer: Tokenizer,
        seq_length: int,
        device: torch.device,
        greedy_search: bool = False,
        beam_search: bool = True,
        beam_size: int = 3
    ) -> str:

    sos_id = src_tokenizer.token_to_id("[SOS]")
    eos_id = src_tokenizer.token_to_id("[EOS]")
    pad_id = src_tokenizer.token_to_id("[PAD]")

    # tokenize the input sentence
    src_ids = src_tokenizer.encode(sentence).ids
    # truncate if longer than seq_length - 2
    src_ids = src_ids[:(seq_length - 2)]
    # add sos and eos tokens, and pad if necessary
    src_ids = [sos_id] + src_ids + [eos_id] + ([pad_id] * (seq_length - len(src_ids) - 2))
    # create the source mask
    src_mask = [1 if id != pad_id else 0 for id in src_ids]

    model.eval()
    with torch.no_grad():
        encoder_input = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)                 # (1, seq_length)
        encoder_mask = torch.tensor(src_mask, dtype=torch.uint8).unsqueeze(0).unsqueeze(0).to(device)   # (1, 1, 1, seq_length)

        output = None
        if greedy_search:
            output = greedy_search_decode(
                model,
                encoder_input,
                encoder_mask,
                seq_length,
                sos_id,
                eos_id,
                device
            )
        
        if beam_search:
            output = beam_search_decode(
                model,
                encoder_input,
                encoder_mask,
                seq_length,
                sos_id,
                eos_id,
                beam_size,
                device
            )

        return tgt_tokenizer.decode(output.detach().cpu().numpy())