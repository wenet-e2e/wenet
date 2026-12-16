from pathlib import Path

from wenet.text.bpe_tokenizer import BpeTokenizer
from wenet.text.sentencepiece_tokenizer import SentencepieceTokenizer


def test_vocab_size_after_tokenization():
    tokenizer = SentencepieceTokenizer(
        "test/resources/librispeech.train_960_unigram5000.bpemodel")
    tokenizer.tokenize("LIFE IS SHORT")
    assert tokenizer.vocab_size() == len(tokenizer.symbol_table)
    assert tokenizer.vocab_size() == 5000


def test_sentencepiece_model_path():
    model = "test/resources/librispeech.train_960_unigram5000.bpemodel"
    expected = SentencepieceTokenizer(model).tokenize("LIFE IS SHORT")
    assert SentencepieceTokenizer(Path(model)).tokenize("LIFE IS SHORT") == expected


def test_bpe_model_path():
    model = "test/resources/librispeech.train_960_unigram5000.bpemodel"
    symbols = "test/resources/librispeech.words.txt"
    expected = BpeTokenizer(model, symbols).tokenize("LIFE IS SHORT")
    assert BpeTokenizer(Path(model), symbols).tokenize("LIFE IS SHORT") == expected
