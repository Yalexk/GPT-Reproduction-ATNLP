# BPE Tokenizer, written by Alex Yecies 3/12/2026

import regex as re
from collections import Counter
import json

EOS_TOKEN = "<|eos|>"
SEQ_LEN = 256

class BPETokenizer:
    def __init__(self):
        # pretokenisation regex pattern used by gpt 2 
        # https://github.com/openai/gpt-2/blob/master/src/encoder.py
        self.PATTERN = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

        # map merges to new ids
        self.merges = {}

        # map token ids to bytes
        self.vocab = {i: bytes([i]) for i in range(SEQ_LEN)}

        # id of the eos token
        self.eos_id = None 

        # maps chunk string to tuple of ids
        self._chunk_cache = {}

    def train(self, texts, vocab_size):
        # pretokenise the data first
        words = self._pretokenize(texts)

        # merge until the vocabulary size is reached (-1 to account for eos token)
        for new_id in range(SEQ_LEN, vocab_size - 1):
            # count the occurences of token pairs
            pairs = self._get_pair_counts(words)

            # stop if there are no adjacent pairs
            if not pairs:
                break

            # find the most commonly occuring token pair
            most_common = max(pairs, key=pairs.get)

            # merge them and assign a new id
            words = self._merge_pair(words, most_common, new_id)

            # store the pair to id mapping
            self.merges[most_common] = new_id

            # add the concatenated bytes to the vocabulary
            self.vocab[new_id] = self.vocab[most_common[0]] + self.vocab[most_common[1]]

        # after merging is complete add the end of sequence token
        self.eos_id = SEQ_LEN + len(self.merges)
        self.vocab[self.eos_id] = EOS_TOKEN.encode("utf-8")


    def _pretokenize(self, texts):
        chunk_counts = Counter()
        for text in texts: 
            # split the row into pretoken chunks, count each
            chunk_counts.update(self.PATTERN.findall(text)) 

        # convert each chunk into a tuple of UTF-8 byte values and keep track of the count
        words =  {tuple(c.encode("utf-8")): n for c, n in chunk_counts.items()}
        return words


    def _get_pair_counts(self, words):
        pairs = Counter()
        for tokens, count in words.items():
            # check neighbouring tokens to count pairs
            neighbours = tokens[1:]
            for pair in zip(tokens, neighbours): # (t0,t1), (t1, t2), ...
                pairs[pair] += count # add how often the chunk occurs to the pair count
        return pairs

    def _merge_tokens(self, tokens, pair, id):
        # iterate over each token in a chunk until we come across a pair match, and merge them
        i = 0
        new_tokens = []
        while i < len(tokens): 
            if i + 1 < len(tokens) and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                new_tokens.append(id)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1

        return new_tokens


    def _merge_pair(self, words, pair, id):        
        # create a new dict to store the chunk counts with updated tokens
        new_words = {}
        # iterate over each chunk
        for tokens, count in words.items(): 
            # merge tokens that appear as the given pair
            new_tokens = self._merge_tokens(tokens, pair, id)

            # store the merged chunk as a tuple with original count
            new_words[tuple(new_tokens)] = count
        return new_words

    def _encode_chunk(self, chunk):
        # return saved result if we've previously seen the chunk
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached

        tokens = list(chunk.encode("utf-8"))

        # merge tokens until we can no longer
        while len(tokens) >= 2:
            # find the adjacent pair with the earliest merge
            neighbours = tokens[1:]
            pairs = set(zip(tokens, neighbours))
            learned = [p for p in pairs if p in self.merges] # pairs seen during training
            best = min(learned, key=lambda p: self.merges[p]) if learned else None # pair with the earliest merge

            # stop when none of the pairs have been learned
            if best is None:
                break

            # replace every occurence of the pair with the id learned during training
            new_id = self.merges[best]
            tokens = self._merge_tokens(tokens, best, new_id)

        # cache the encoding 
        result = tuple(tokens)
        self._chunk_cache[chunk] = result

        return result


    def encode(self, text):
        ids = []
        # go through each chunk and encode it
        for chunk in self.PATTERN.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids):
        # look up each id to find the corresponding byte
        raw = b"".join(self.vocab[i] for i in ids)

        # convert the bytes back into text
        return raw.decode("utf-8", errors="replace")

    def save(self, path):
        # write merges in learned order: [[a, b, new_id], ...]
        merges = sorted(self.merges.items(), key=lambda kv: kv[1])
        with open(path, "w") as f:
            json.dump([[a, b, new_id] for (a, b), new_id in merges], f)

    @classmethod
    def load(cls, path):
        # rebuild a trained tokenizer from saved merges
        tok = cls()
        with open(path) as f:
            for a, b, new_id in json.load(f):  # in order, so both parts exist before the merge
                tok.merges[(a, b)] = new_id
                tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok.eos_id = SEQ_LEN + len(tok.merges)
        tok.vocab[tok.eos_id] = EOS_TOKEN.encode("utf-8")
        return tok

