import numpy as np
import json
import sys
import os
sys.path.append("/home/huangjianuo-20250903/assignment1-basics")
from tqdm import tqdm
from cs336_basics.tokenizer import tokenizer
def load_data(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        buffer = []
        buffer_size = 0
        TARGET_SIZE = 1024*128
        total_size = os.path.getsize(file_path)
        with tqdm(total=total_size, unit='B', unit_scale=True, desc="Reading") as pbar:
            for line in f:
                # line 是一行完整的文本，绝对不会切断单词
                buffer.append(line)
                line_bytes = len(line.encode('utf-8'))
                buffer_size += line_bytes
                pbar.update(line_bytes) # 更新进度条
                if buffer_size >= TARGET_SIZE:
                    yield "".join(buffer)
                    buffer = []
                    buffer_size = 0
        
            # yield 剩下的部分
            if buffer:
                yield "".join(buffer)
        
        
def main(input_path, out_name, tokenizer_path,dtype='uint16',special_tokens=['<|endoftext|>']):
    tok = tokenizer.from_files(tokenizer_path, tokenizer_path, special_tokens)
    fp = np.memmap(out_name+".bin",dtype=dtype, mode='w+', shape=(1000000000,))
    offset = 0
    for d in load_data(input_path):
        ids = tok.encode(d)
        size = len(ids)
        fp[offset:offset+size] = ids
        offset += size
    fp.flush()
    # 存入元信息
    meta_data = {
        "dtype": dtype,
        "shape": (offset,)
    }
    with open(out_name+".json", "w") as f:
        json.dump(meta_data, f)

if __name__ == "__main__":
    data_path = "/home/huangjianuo-20250903/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt"
    tokenizer_path = "/home/huangjianuo-20250903/assignment1-basics/cs336_basics/tinystory.pkl"
    main(data_path, "valid", tokenizer_path)



