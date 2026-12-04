"""Decoders for the common byte-level tokenizer experiment."""
from tokenizers import decoders


def decoder_for(name):
    if name == 'wordpiece':
        # WordPiece inserts separator spaces; ByteLevel already encodes original spaces.
        return decoders.Sequence([decoders.WordPiece(cleanup=False), decoders.Replace(' ', ''), decoders.ByteLevel()])
    return decoders.ByteLevel()
