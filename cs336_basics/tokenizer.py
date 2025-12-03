import regex as re
import pickle
from typing import Tuple, Iterable, Iterator, List
from cs336_basics.train_bpe import split_bytes
import functools
def load_vocab(vocab_filepath: str) -> dict[int,bytes]: 
    with open(vocab_filepath, "rb") as f:
        obj = pickle.load(f)
    return obj['vocab']

def load_merges(merges_filepath: str) -> list[tuple[bytes,...]]:
    with open(merges_filepath, "rb") as f:
        obj = pickle.load(f)
        return obj['merges']

def merge_subtuple(seq: list[bytes], pair: tuple[bytes, bytes]) -> list[bytes]:
    first, second = pair
    out = []
    i = 0
    while i < len(seq):
        # 检查是否匹配当前的合并对 (first, second)
        if i < len(seq) - 1 and seq[i] == first and seq[i+1] == second:
            out.append(first + second) # 直接字节合并
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out

class tokenizer:
    def __init__(self, vocab=None, merges=None, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        self.init_tokenizer(special_tokens)
    
    @classmethod # 类方法，不需要创建示例就可以使用的方法
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        vocab = load_vocab(vocab_filepath)
        merges = load_merges(merges_filepath)
        return cls(vocab, merges, special_tokens)
        
    def pre_tokenize(self, text: str) -> list[str, ...]:
        CORE_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        special_tokens = self.special_tokens
        if special_tokens:
            escaped = sorted((re.escape(t) for t in special_tokens), key=len, reverse=True)
            delimiter_pat = re.compile('(' + '|'.join(escaped) + ')')
            parts = delimiter_pat.split(text)
        else:
            parts = [text]
    
        core_re = re.compile(CORE_PAT)
        out = []
        for part in parts:
            if not part:
                continue
            if special_tokens and part in special_tokens:
                out.append(part)                  # 直接收 special token
            else:
                out.extend(core_re.findall(part)) # 其它部分再用 CORE_PAT 分词
        return out
    
    # @profile
    def encode(self, text: str) -> list[int]:
        # 首先进行pre-tokenize
        words = self.pre_tokenize(text)
        ids = []
        for word in words:
            ids.extend(self.encode_word(word))
        return ids
    
    @functools.lru_cache(maxsize=None)
    def encode_word(self, word):
        b = word.encode('utf-8')
        token2id = self.token2id
        merges_rank = self.merges_rank
        special_tokens = self.special_tokens
        out = []
        split_word = split_bytes(word,special_tokens = special_tokens)
        while True:
            bps_to_merge = {}
            for first, second in zip(split_word, split_word[1:]):
                bp = (first, second)
                if bp in merges_rank:
                    bps_to_merge[bp] = merges_rank[bp]
            if bps_to_merge:   
                bp_to_merge = min(bps_to_merge, key=bps_to_merge.get)
                split_word = merge_subtuple(split_word, bp_to_merge)
            else:
                break
        out = [token2id[t] for t in split_word]
        return out

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[List[int]]:
        # 如果传进来的是单个字符串，就先变成一个只有它的列表
        if isinstance(iterable, str):
            iterable = iterable.split('.')  # 或者传入 chunker 函数
    
        for piece in iterable:
            if not piece:
                continue
            for i in self.encode(piece):
                yield i
            
    def decode(self, ids: list[int]) -> str:
        return b''.join(self.vocab[i] for i in ids).decode('utf-8', errors='replace')
    
    def init_tokenizer(self, special_tokens: list[str]=None):
        if self.vocab is None:
            vocab = {}
            if special_tokens is not None:
                for st in special_tokens:
                    vocab[len(vocab)] = st.encode('utf-8')
            for i in range(256):
                vocab[len(vocab)] = bytes([i])
            self.vocab, self.merges, self.special_tokens = vocab, [], special_tokens
        self.token2id = {v: k for k, v in self.vocab.items()}
        self.max_token_len = max([len(v) for v in self.vocab.values()])
        if self.merges:
            self.merges_rank = {pair: i for i, pair in enumerate(self.merges)}
        else:
            self.merges_rank = {}