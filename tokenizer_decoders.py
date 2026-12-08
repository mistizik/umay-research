"""Decoders for the common byte-level tokenizer experiment."""
from tokenizers import decoders

WORDPIECE_CONTINUATION_PREFIX = '\ue000'


def decoder_for(name):
    if name == 'wordpiece':
        # WordPiece inserts separator spaces; ByteLevel already encodes original spaces.
        return decoders.Sequence([decoders.WordPiece(prefix=WORDPIECE_CONTINUATION_PREFIX, cleanup=False),
                                  decoders.Replace(' ', ''), decoders.ByteLevel()])
    return decoders.ByteLevel()
