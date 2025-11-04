# Copyright (c) 2024, DeepSeek-AI. All rights reserved.
#
# See LICENSE for license information.
import re

def parse(s:str) -> str:
    
    res = re.findall(r"<answer>(.*)</answer>", s)
    if len(res) > 0:
        return res[-1]
    return s

def verify(pred:str, gt:str) -> bool:
    return parse(pred) == parse(gt)