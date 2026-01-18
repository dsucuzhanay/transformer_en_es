# Transformer-based Neural Machine Translation (from scratch)

This project implements a Transformer-based neural machine translation model trained from scratch. The dataset is downloaded from Hugging Face (opus_books).

![Transformer Architecture](https://machinelearningmastery.com/wp-content/uploads/2021/08/attention_research_1-727x1024.png)

---

## Notebooks

### 1. train_model.ipynb

**Parameters:**

- src_lang: Source language (input language)  
- tgt_lang: Target language (output language)  
- num_epochs: Number of training epochs  
- batch_size: Batch size for training  
- seq_length: Maximum sequence length (the dataset will be filtered accordingly)  
- train_in_colab: If True, the main path will be set to the mounted Google Drive in Colab  

---

### 2. validate_model.ipynb

**Parameters:**

- greedy_search: Performs greedy search decoding  
- beam_search: Performs beam search decoding  
- beam_size: Beam size for beam search decoding  

**Notes:**

- By default, validate_model(...) uses beam search with beam_size=3.  
- If both greedy_search=True and beam_search=True, outputs for both decoding methods will be printed, but only beam search decoding is used for evaluation metrics.

---

### 3. translate.ipynb

**Parameters:**

- sentence: Sentence to translate
