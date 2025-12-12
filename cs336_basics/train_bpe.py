import os
import regex as re
import multiprocessing
import heapq
from typing import BinaryIO
from collections import Counter
from typing import Tuple
from tqdm import tqdm

class MaxHeapItem:
    __slots__ = ('freq', 'pair')
    def __init__(self, freq, pair):
        self.freq = freq
        self.pair = pair

    def __lt__(self, other):
        # 1. 频率不同：频率高的优先
        # 我们希望 pop 出频率大的，而 heapq 是最小堆（pop 出"小"的）
        # 所以如果 self 频率大，我们要返回 True（装作自己很小）
        if self.freq != other.freq:
            return self.freq > other.freq
        # 2. 频率相同：字典序大的优先 (Tie-breaking: Lexicographically Last)
        # 参考答案倾向于选字典序大的（比如 'z' 排在 'a' 前面）
        # 我们希望 pop 出字典序大的
        # 所以如果 self 字典序大，我们要返回 True（装作自己很小）
        return self.pair > other.pair

def find_chunk_boundaries(
    file: BinaryIO, 
    desired_num_chunks: int, 
    split_special_token: bytes
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), (
        "Must represent special token as a bytestring"
    )

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def split_bytes(obj,encoding="utf-8", special_tokens=None):
    """
    接受 str 或 bytes，返回每个单字节的 bytes 元组。
    """
    if isinstance(obj, str):
        b = obj.encode(encoding)
    elif isinstance(obj, bytes):
        b = obj
    else:
        raise TypeError("obj 必须是 str 或 bytes")
    if special_tokens and b.decode('utf-8') in special_tokens:
        return (b,)
    return tuple(b[i:i+1] for i in range(len(b)))
        
def pairs(tokens):
    return [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]

def process_chunk(input_path: str,
                  start: int,
                  end: int,
                  special_tokens: list[str],) -> dict[str, int]:
    with open(input_path, 'rb') as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="replace")
    # 利用special token对文章进行分块
    if special_tokens is not None:
        escaped = [re.escape(t) for t in special_tokens]       
        delimiter_pat = re.compile('|'.join(escaped))
        segments = re.split(delimiter_pat, chunk)  
    else:
        segments = [chunk]
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pat = re.compile(PAT)
    slices = []
    for seg in segments:
        if not seg:               # split 会产生空串，跳过
            continue
        slices.extend(pat.findall(seg))
    return dict(Counter(slices)) 

def pre_tokenize(input_path: str, num_process: int=1, special_tokens: list[str]=None) -> dict[tuple, int]:
    with open(input_path,'rb') as f:
        boundaries = find_chunk_boundaries(
        f, num_process, "<|endoftext|>".encode("utf-8"))
    with multiprocessing.Pool(processes=num_process) as pool:
        works = [(input_path,start,end,special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]
        chunk_word_freqs = []
        for result in tqdm(pool.starmap(process_chunk, works), total=len(works), desc="预分词处理"):
            chunk_word_freqs.append(result)
    word_freqs = {}
    for result in tqdm(chunk_word_freqs, desc="合并词频统计"):
        for key, value in result.items():
            split_word = split_bytes(key,special_tokens=special_tokens)
            word_freqs[split_word] = word_freqs.get(split_word,0) + result[key] # {(b,i,g):10, ...}
    return word_freqs

def merge_pair(seq: Tuple[bytes, ...], sub: Tuple[bytes, ...]) -> Tuple[bytes, ...]:
    i = 0
    L_seq = len(seq)
    out = []
    byte_sub = sub[0] + sub[1]
    byte_seq = b''.join(seq)
    is_change = 0 
    if byte_sub not in byte_seq:
        return seq, is_change
        
    while i < L_seq - 1:
        bp = seq[i], seq[i+1]
        if bp == sub:
            is_change=1
            out.append(byte_sub)
            i = i + 2 
        else:
            out.append(seq[i])
            i = i + 1
    if  i == L_seq - 1:
        out.append(seq[-1])
    return tuple(out), is_change

def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]=None):
    # vacab init
    vocab = {}
    if special_tokens is not None:
        for st in special_tokens:
            vocab[len(vocab)] = st.encode('utf-8')
    for i in range(256):
        vocab[len(vocab)] = bytes([i])
    merges = []
    # pre-tokenization
    word_freqs = pre_tokenize(input_path, num_process=64, special_tokens=special_tokens)
    # 进行合并
    bp_freqs = {}
    bp_of_word = {}
    for word, freq in word_freqs.items():
        l = len(word)
        for i in range(l-1):
            bp = word[i],word[i+1]
            bp_freqs[bp] = bp_freqs.get(bp,0) + freq
            bp_of_word[bp] = bp_of_word.get(bp,set())
            bp_of_word[bp].add(word)
    # 初始化堆
    heap = [MaxHeapItem(freq, bp) for bp, freq in bp_freqs.items()]
    heapq.heapify(heap)

    pbar = tqdm(total=vocab_size - len(vocab), desc="BPE合并训练")
    while True:
        ## 选取频度最大的字节对进行合并
        bp_to_merge = None
        while heap:
            item = heapq.heappop(heap)
            if item.freq != bp_freqs.get(item.pair, 0):
                continue # 跳过过期的条目
            bp_to_merge = item.pair
            break
        if bp_to_merge is None:
            break
        ## 在vocab中添加新的token，merges中添加合并的两个token
        vocab[len(vocab)] = b''.join(bp_to_merge)
        merges.append(bp_to_merge)
        pbar.update(1)
        ## 更新原有的预分词元组
        word_to_update = {}
        for word in list(bp_of_word[bp_to_merge]):
            if word not in word_freqs:
                continue
            merged, ischange = merge_pair(word, bp_to_merge)
            if ischange:
                word_to_update[word] = merged
        for word, updated_word in word_to_update.items():
            freq = word_freqs.pop(word)
            word_freqs[updated_word] = word_freqs.get(updated_word, 0) + freq
            before = Counter(pairs(word))
            after  = Counter(pairs(updated_word))
            bps_to_add = after - before
            bps_to_minus = before - after
            
            for bp, c in bps_to_add.items():
                bp_freqs[bp] = bp_freqs.get(bp, 0) + c * freq
                heapq.heappush(heap, MaxHeapItem(bp_freqs[bp], bp))
            
            for bp in after:
                bp_of_word[bp] = bp_of_word.get(bp, set())
                bp_of_word[bp].add(updated_word)

            for bp, c in bps_to_minus.items():
                bp_freqs[bp] = bp_freqs.get(bp, 0) - c * freq
                if bp_freqs[bp] == 0:
                    del bp_freqs[bp]
                else:
                    heapq.heappush(heap, MaxHeapItem(bp_freqs[bp], bp))
        if len(heap) > len(bp_freqs) * 2:
            heap = [MaxHeapItem(freq, bp) for bp, freq in bp_freqs.items()]
            heapq.heapify(heap)
            bp_of_word[bp_to_merge] = set()
        if len(vocab) >= vocab_size:
            break
    pbar.close()
    return vocab, merges

if __name__ == '__main__':
    input_path = '/home/huangjianuo-20250903/assignment1-basics/data/owt_train.txt'
    vocab_size = 32000
    special_tokens = ['<|endoftext|>']
    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    # 保存为pkl
    import pickle
    with open('/home/huangjianuo-20250903/assignment1-basics/cs336_basics/weight/tokenizer/test.pkl','wb') as f:
        pickle.dump((vocab, merges), f)

    
