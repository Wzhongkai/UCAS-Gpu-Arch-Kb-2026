"""Conservative integer checks. No code or expressions are evaluated from user text."""

import re
import unicodedata


def tidy(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).lower()).strip(
        "。;?！!"
    )


def number(s, pattern, limit=10**9):
    hits = re.findall(pattern, s)
    if len(hits) != 1 or len(hits[0]) > 10:
        return None
    v = int(hits[0])
    return v if 0 <= v <= limit else None


def rules(stem):
    s = tidy(stem)
    if re.search(
        r"[\d][.,]\d|[负\-]\d|不超过|至多|至少有|假如改|或是|不等|不连续|非连续|不足|不包括|排除|不参与|停用|退出|禁用|向下取整|除外|稀疏|同时驻留|并发|三维|blockdim\.[yz]|threadidx\.[yz]|blockidx\.[yz]",
        s,
    ):
        return
    s = (
        s.replace("线程块", "块")
        .replace("block", "块")
        .replace("warps", "warp")
        .replace("线程束", "warp")
    )
    if re.search(
        r"\d{11}|(?:^|[^a-z])0[xb][0-9a-f]+|\d[eE]\d|[+*/]\d|不含|排在|不是|不为|不符合|不能|不对|没有|不满足|反例|不可能|无效|不等于|高于|小于|大于|低于|至多|不少于",
        s,
    ):
        return
    n = r"([0-9]{1,10})"

    def get(p, k=10**9):
        return number(s, p, k)

    def valid(t):
        return t is not None and t > 0

    # Match an entire quantity and its dimension, never just a numeral.
    obs = []

    def add(pattern, v, label):
        obs.append((pattern, v, label))

    explain = ""
    s = s.replace("每个块", "每块")
    if "warp" in s and ("每块" in s or "一个块" in s):
        if re.search(
            r"半warp|warp组|wavefront|amd|可变|2d|二维|混合|每个?sm|每块.{0,10}\d+[x×*]\d+",
            s,
        ):
            return
        nthreads = get(
            r"(?:每块|一个块)(?:中|有|含有|含|配置|大小为|分配|启动)*"
            + n
            + r"个?线程(?!块)",
            1024,
        )
        nb = get(r"(?<!\d)" + n + r"个?(?:这样的)?块(?!内|中|有|含)")
        if nb is None:
            if re.search(r"(?:两|二)个(?:这样的)?块", s):
                nb = 2
            elif re.search(r"一个块", s) and not re.search(
                r"总共|一共|合计|合起来|[三四五六七八九十]个", s
            ):
                nb = 1
        if not valid(nthreads) or not valid(nb):
            return
        if re.search(
            r"warp.{0,8}?(?:等于|是|为|宽度|大小|包含|含|有|=)(?!32(?:个?线程|[^0-9]|$))\d+",
            s,
        ) or re.search(r"(?:64|16)个?线程(?:组成|为|构成)", s):
            return
        sizes = re.findall(
            r"(?:warp(?:宽度|大小|的宽度|的大小)?(?:为|是|含有|包含|有|=)?)(\d+)", s
        )
        if any(x != "32" for x in sizes) or re.search(
            r"(?<!\d)(?!32个?线程的warp)\d+个?线程的warp", s
        ):
            return
        if (
            "warp" in s
            and re.search(r"warp.{0,6}(?:个?线程|宽度|大小)", s)
            and not sizes
            and "32" not in s
        ):
            return
        w = (nthreads + 31) // 32
        last = (nthreads - 1) % 32 + 1
        explain = f"按 CUDA 每个 warp 32 个线程、每块独立划分计算。每块 ceil({nthreads}/32) = {w} 个 warp，{nb} 块共 {nb * w} 个。每块末组有 {last} 个有效线程和 {32 - last} 个空位。"
        add(
            r"每(?:个)?(?:线程)?(?:块|block)(?:需要|需|有|包含)?#个?warp",
            w,
            "每块 warp 数",
        )
        add(
            r"(?:合起来|一共|总共|共|总计|合计)(?:只需|需要|需|有|包含)?#个?warp",
            w * nb,
            "合计 warp 数",
        )
        if re.search(
            r"(?:一共|总共|合计|总计|共需|合起来).{0,10}(?:多少|几个|几)个?warp", s
        ):
            add(r"#(?:个)?(?:warp)?", w * nb, "合计 warp 数")
        for word, value in [("有效线程", last), ("空位", 32 - last)]:
            add(
                r"每(?:个)?(?:线程)?(?:块|block)(?:中|的)?(?:末组|最后一个warp|末个warp)(?:中)?(?:有|包含)?#个?"
                + word,
                value,
                "末组" + word,
            )
    elif "pitch" in s and "行主序" in s:
        if not re.search(r"(?:零|0)(?:起算|开始|起|编号)", s) or re.search(
            r"列主序|基址偏移", s
        ):
            return
        pitch = get(r"pitch(?:为|是|=)?" + n + r"个?元素")
        r = get(r"行号(?:为|=)?" + n)
        c = get(r"列号(?:为|=)?" + n)
        size = get(
            r"(?:每个?|每个?元素占|元素占|单个元素占|每个?元素)" + n + r"字节", 1024
        )
        if None in [pitch, r, c, size] or not pitch or not size or c >= pitch:
            return
        idx = r * pitch + c
        explain = f"行主序按元素计，行号 × Pitch + 列号 = {r} × {pitch} + {c} = {idx}。再乘 {size}，字节偏移为 {idx * size}。"
        add(r"元素偏移(?:量)?(?:为|=|是)?#(?:个?元素)?", idx, "元素偏移")
        add(r"字节偏移(?:量)?(?:为|=|是)?#(?:字节)?", idx * size, "字节偏移")
    elif "二维卷积" in s:
        if (
            not re.search(r"步长(?:为|是|=)?1(?!\d)", s)
            or "无膨胀" not in s
            or not re.search("图像内部|忽略边界|不涉及边界", s)
            or re.search("多通道|带填充|补零|转置|分离卷积", s)
        ):
            return

        def dims(label):
            a = re.findall(label + r"(?:为|大小为|=)?(\d{1,6})[×x*](\d{1,6})", s)
            if len(a) == 1 and a[0][0] == a[0][1]:
                return int(a[0][0])

        w = dims("输出块")
        m = dims("(?:掩码|mask|卷积核)")
        if not w or not m:
            return
        e = w + m - 1
        explain = f"单通道、单位步长且无膨胀时，输入块边长 {w}+{m}−1 = {e}，整个输入块有 {e * e} 个元素。每个输出覆盖 {m * m} 个输入元素。"
        add(r"输入块(?:的)?边长(?:为|是|=)?#", e, "输入边长")
        add(
            r"(?:整个)?输入块(?:有|含|需要|只要|需加载)?#个?(?:输入)?元素",
            e * e,
            "输入元素数",
        )
        add(r"每个输出(?:元素)?(?:需要|访问|覆盖)#个?输入元素", m * m, "每输出的输入数")
    elif "连续读" in s and "段" in s:
        cnt = get(r"(?<!\d)" + n + r"个?(?:相邻|活跃)?线程连续读")
        u = get(r"每(?:个)?线程(?:读|读取)?" + n + r"字节")
        seg = get(r"(?:首个|每个)" + n + r"字节段")
        off = get(r"(?:起点|段首)偏移" + n + r"字节")
        if not all((cnt, u, seg)) or off is None or off >= seg or "跨步" in s:
            return
        end = off + cnt * u - 1
        explain = f"连续读取 {cnt} × {u} = {cnt * u} 字节。末字节相对首段起点的偏移是 {off} + {cnt * u} − 1 = {end}。覆盖 {end // seg + 1} 个 {seg} 字节段。"
        add(r"(?:共|总共)?读(?:取|出)?#字节", cnt * u, "读取字节")
        add(
            r"(?:最末|末|最后一)字节(?:的)?偏移(?:量)?(?:为|是|=)?#(?:字节)?",
            end,
            "末字节偏移",
        )
        add(r"(?:仅|共|一共)?覆盖#个?段", end // seg + 1, "段数")
    elif "块idx.x" in s and "一维" in s:
        b = get(r"块idx\.x(?:为|=)" + n)
        w = get(r"块dim\.x(?:为|=)" + n, 1024)
        t = get(r"threadidx\.x(?:为|=)" + n, 1023)
        if None in [b, w, t] or t >= w:
            return
        explain = f"一维全局下标为 {b} × {w} + {t} = {b * w + t}。本块全局下标从 {b * w} 到 {b * w + w - 1}，块内最大下标为 {w - 1}。"
        for word, val in [
            ("全局下标", b * w + t),
            ("本块起始下标", b * w),
            ("本块最大全局下标", b * w + w - 1),
            ("块内最大下标", w - 1),
        ]:
            add(word + r"(?:为|是|=)?#", val, word)
    elif ("数组" in s or "向量" in s) and "最少" in s:
        if not re.search(
            r"每个?线程(?:只)?(?:处理|负责)(?:一个|1个)元素", s
        ) or re.search(r"跨步|跳过|保留|每块.{0,10}\d+[x×*]\d+", s):
            return
        count = get(r"(?:长度(?:为|是|=)?|共有)" + n)
        d = get(r"每个?块(?:中|有|含|为)?" + n + r"个?线程", 1024)
        if not d or not count:
            return
        b = (count - 1) // d + 1
        last = (count - 1) % d + 1
        explain = f"块数 ceil({count}/{d}) = {b}，启动 {b * d} 个线程，末块有 {last} 个有效线程，空余 {b * d - count} 个位置。"
        add(r"(?:至少)?(?:需|需要|使用|共)#个?(?:线程)?块", b, "块数")
        add(r"(?:一共|总共|共)?启动#个?线程", b * d, "总线程数")
        add(r"(?:最后一块|末块)(?:有|只需)#个?有效线程", last, "末块有效线程")
        add(r"(?:空余|空出)#个?线程位置", b * d - count, "空余位置")
        add(r"(?:最后一块|末块)(?:有|只需)#个?越界线程", b * d - count, "末块越界线程")
    if not explain:
        return
    return explain, obs


def evaluate(c):
    if not c or not (r := rules(c["stem"])):
        return
    if not c["selectFalse"] and re.search(
        "错误|不正确|有误|不成立|不恰当|不合理", c["stem"]
    ):
        return
    explanation, obs = r
    detail = []
    correct = []
    for o in c["options"]:
        opt = tidy(o["text"])
        hits = [
            (int(m[1]), val, word)
            for pattern, val, word in obs
            if (m := re.fullmatch(pattern.replace("#", r"(\d{1,24})"), opt))
        ]
        if len(hits) != 1:
            return
        num, ref, word = hits[0]
        if (num == ref) != c["selectFalse"]:
            correct.append(o["letter"])
        detail.append(
            o["letter"]
            + " "
            + word
            + "应为 "
            + str(ref)
            + ("，符合" if num == ref else "，不符")
        )
    if not correct or ("单选" in c["stem"] and len(correct) != 1):
        return
    pick = "".join(correct)
    return {
        "answer": "建议选择 "
        + pick
        + "\n"
        + ("题目要求选错误项。" if c["selectFalse"] else "")
        + "\n".join(detail),
        "pick": pick,
        "pending": "",
        "math": explanation,
        "mode": "本机公式验算",
        "calculator": True,
    }
