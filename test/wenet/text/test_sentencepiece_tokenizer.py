from wenet.text.sentencepiece_tokenizer import SentencepieceTokenizer


def test_vocab_size_after_tokenization():
    tokenizer = SentencepieceTokenizer(
        "test/resources/librispeech.train_960_unigram5000.bpemodel")
    tokenizer.tokenize("LIFE IS SHORT")
    assert tokenizer.vocab_size() == len(tokenizer.symbol_table)
    assert tokenizer.vocab_size() == 5000
