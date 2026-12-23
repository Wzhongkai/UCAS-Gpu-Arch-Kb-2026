"""Numerical grid size or SM residency under explicit assumptions."""

import re

from arithmetic import tidy


def check(c):
    if not c:
        return
    s = tidy(c["stem"])
    if (
        re.search(
            r"not|except|invalid|incorrect|wrong|false|错误|有误|不正确|不成立|[\d][.,]\d|[负\-]\d|register|sharedmemory|寄存器|共享内存",
            s,
        )
        or c["selectFalse"]
    ):
        return

    def find(pattern):
        hits = re.findall(pattern, s)
        if len(hits) == 1 and 0 < int(hits[0]) <= 10**9 and not re.search(r"\d{11}", s):
            return int(hits[0])

    n = find(r"(?:vectorlength(?:is|of|=)?|向量长度(?:为|是|=)?)(\d{1,10})")
    w = find(
        r"(?:threadblocksize(?:is|of|=)?|blocksize(?:is|of|=)?|每(?:个)?(?:线程)?块(?:有|为|含)?|块大小(?:为|=)?)(\d{1,10})"
    )
    t = find(
        r"(?:upto|atmost|最多(?:支持|容纳|驻留)?|上限为)(\d{1,10})(?:个)?(?:threads|线程)(?!块)"
    )
    b = find(
        r"(?:upto|atmost|最多(?:支持|容纳|驻留)?|上限为|、|和)(\d{1,10})(?:个)?(?:threadblocks|blocks|线程块|块)"
    )
    opts = [tidy(o["text"]) for o in c["options"]]
    if (
        n
        and w
        and w <= 1024
        and re.search(
            "eachthread(?:calculates|computes|processes)(?:one|1)(?:output)?element|每个?线程(?:处理|计算)(?:一个|1个)(?:输出)?元素",
            s,
        )
        and not re.search(
            "active|idle|valid|useful|effective|有效|活跃|空闲|多余|越界|atleast|atmost|stride|步长",
            s,
        )
    ):
        if re.search(
            "howmanythreads(?:willbe|arethere|are)inthegrid|totalthreadsinthegrid|网格.{0,8}(?:多少|总).{0,6}线程|总线程数",
            s,
        ):
            correct = ((n + w - 1) // w) * w
            unit = r"(?:个?线程|threads)?"
        elif re.search("howmany(?:thread)?blocks|需要多少.{0,3}块", s):
            correct = (n + w - 1) // w
            unit = r"(?:个?(?:线程)?块|(?:thread)?blocks)?"
        else:
            return
        if not all(re.fullmatch(r"\d{1,10}" + unit, o) for o in opts):
            return
        picks = [
            o["letter"]
            for o, s0 in zip(c["options"], opts)
            if int(re.match(r"\d+", s0)[0]) == correct
        ]
        note = f"按最少整块启动。块数 ceil({n}/{w}) = {(n + w - 1) // w}，总线程数 {(n + w - 1) // w * w}，其中 {n} 个处理有效元素。"
    elif (
        t
        and b
        and "sm" in s
        and re.search(
            "most(?:numberof)?threads|maximi[sz]e.{0,15}threads|最多.{0,6}线程的配置|哪.{0,12}线程数最多",
            s,
        )
    ):
        nums = []
        for o in opts:
            m = re.fullmatch(
                r"(?:每(?:个)?(?:线程)?块)?([0-9]{1,4})(?:threads(?:in(?:each|a)|per)block|threads|个?线程)?",
                o,
            )
            if not m or not 1 <= int(m[1]) <= min(1024, t):
                return
            nums.append(int(m[1]))
        occupancy = [min(t // v, b) * v for v in nums]
        picks = [
            o["letter"]
            for o, num in zip(c["options"], occupancy)
            if num == max(occupancy)
        ]
        note = (
            "仅考虑题给的线程和块上限。每块线程数乘以可常驻的整块数。\\n"
            + "，".join(
                f"每块 {w} 时为 {min(t // w, b)}×{w} = {r}"
                for w, r in zip(nums, occupancy)
            )
            + "。"
        )
    else:
        return
    if not picks or ("单选" in s and len(picks) != 1):
        return
    return {
        "answer": "建议选择 " + "".join(picks) + "\n" + note.replace("\\n", "\n"),
        "mode": "本机公式验算",
        "calculator": True,
        "pick": "".join(picks),
        "pending": "",
        "math": "",
    }
