import os
import math
import concurrent.futures

import librosa
import numpy as np

def __separate_one_p(y: np.ndarray, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    return librosa.effects.hpss(y, **kwargs)



# 故意制造重叠，缓解结果的接缝处出现的杂音
def split_anti_noise(arr: np.ndarray, n: int) -> list[np.ndarray]:
    chunk_len = math.ceil(float(len(arr)) / n)
    result = list()
    for i in range(0, n):
        #不仅包含这一块，还包含前面一块和后面一块（如果有）
        start = max(chunk_len * (i - 1), 0)
        end = min(chunk_len * (i + 2), len(arr))
        result.append(arr[start:end])
    return result



# 与上面的split_anti_noise()配合使用
def concatenate_anti_noise(chunks: list[np.ndarray]) -> np.ndarray:
    #取第二块作为块长度的标准
    chunk_len = int(len(chunks[1]) / 3)
    n = len(chunks)
    temp = list()

    # 开始移除重叠部分
    # 特殊处理第一块，只移除后面一块
    temp.append((chunks[0])[0:chunk_len])
    for i in range(1, n):
        c = chunks[i]
        # 去除上一块
        c = c[chunk_len:]
        # 去除下一块（如果有）
        c = c[0:min(len(c), chunk_len)]
        temp.append(c)
    return np.concatenate(temp)



def separate(y: np.ndarray, multi_p: bool=False, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    # 至少3线程才有意义，并且不足3线程上面的函数会出问题
    if multi_p:
        if os.cpu_count() < 3:
            raise RuntimeError(
                "Multi-process requires at least 3 CPU cores. Change your cpu or turn off multi-process"
            )
        # 分工
        n = os.cpu_count()
        # chunks = np.array_split(y, n)
        chunks = split_anti_noise(y, n)

        # 运算（多进程）

        result = None
        if __name__ == 'separate_func':
            with concurrent.futures.ProcessPoolExecutor() as e:
                temp = [e.submit(__separate_one_p, c, **kwargs) for c in chunks]
                result = [t.result() for t in temp]

        # 提取
        result_h = [x[0] for x in result]
        result_p = [x[1] for x in result]

        # 合成
        y_h = concatenate_anti_noise(result_h)
        y_p = concatenate_anti_noise(result_p)

        # y_h = np.concatenate(result_h)
        # y_p = np.concatenate(result_p)

        return y_h, y_p
    else:
        return __separate_one_p(y, **kwargs)

