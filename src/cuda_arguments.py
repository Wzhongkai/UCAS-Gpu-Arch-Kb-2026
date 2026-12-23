"""Check a narrow, typed subset of cudaMalloc arguments. No user code is executed."""

import re
import unicodedata

ID = r"[a-zA-Z_][a-zA-Z_0-9]*"


def check(c, pages):
    if not c:
        return
    s = " ".join(unicodedata.normalize("NFKC", c["stem"]).split())
    if not re.search(r"\bcudaMalloc\b", s) or c["selectFalse"]:
        return
    if re.search(
        r"\b(?:not|wrong|incorrect|except|false|inappropriate|invalid|least|never|pitch|struct|excluding|padded|additional|extra|matrix|multiple|more than|2d|arrays)\b|不正确|有误|错误|不成立|不合适|不符合|额外|矩阵|补齐|二维",
        s,
        re.IGNORECASE,
    ):
        return
    if not any(
        re.search(r"\bcudaMalloc\s*\(\s*void\s*\*\s*\*", p["text"]) for p in pages
    ):
        return
    first = bool(
        re.search(
            r"\b(?:first|1st)\s+(?:parameter|argument)|第(?:一|1)个?参数",
            s,
            re.IGNORECASE,
        )
    )
    second = bool(
        re.search(
            r"\b(?:second|2nd)\s+(?:parameter|argument)|第(?:二|2)个?参数",
            s,
            re.IGNORECASE,
        )
    )
    if first == second:
        return
    items = [re.sub(r"\s+", "", x["text"].strip(" \t.。;\x60")) for x in c["options"]]
    if first:
        ids = set(
            re.findall(
                r"(?:\bpointer\s+(?:variable\s+)?(?:named\s+)?|\b(?:int|float|double|char|short|long)\s*\*\s*|指针(?:变量)?\s*)("
                + ID
                + r")\b",
                s,
                re.IGNORECASE,
            )
        )
        ids -= {"to", "variable", "called", "named", "type", "is", "for"}
        if len(ids) != 1:
            return
        name = ids.pop()
        if re.search(r"\*\s*\*|指针数组", s):
            return
        expected = "(void**)&" + name
        valid = {expected, "(void**)(&" + name + ")"}
        # A bare address can name a valid typed overload. Defer ambiguous cases.
        for x in items:
            if x.startswith("&") or not re.fullmatch(
                r"(?:\(void\*{1,2}\))?[\*&]?(?:"
                + ID
                + r"|\d+|\(&"
                + ID
                + r"\))|(?:\d+|"
                + ID
                + r")\*sizeof\((?:int|float|double|char)\)",
                x,
            ):
                return
        note = (
            "第一个参数用来写回设备指针。"
            + name
            + " 存放地址，&"
            + name
            + " 才是这个指针变量的地址。按课件的 void** 写法传 "
            + expected
            + "。"
        )
    else:
        expr = (
            r"("
            + ID
            + r")\s+(?:elements\s+of\s+type\s+)?(unsigned int|integer|int|double|float|char|short|long)(?:s\b|\s+(?:elements?|values?|numbers?))"
        )
        bindings = re.findall(expr, s, re.IGNORECASE)
        bindings += re.findall(
            r"("
            + ID
            + r")\s*个\s*(int|整数|float|double|char)(?:类型|型)?(?:元素|数)?",
            s,
        )
        if len(bindings) != 1 or re.search(
            r"[\+\-/×*]\s*" + re.escape(bindings[0][0]) + r"\b", s
        ):
            return
        count, kind = bindings[0]
        if count.lower() in (
            "an",
            "of",
            "the",
            "one",
            "many",
            "two",
            "some",
            "several",
            "each",
            "a",
        ):
            return
        kind = {"integer": "int", "整数": "int"}.get(kind.lower(), kind.lower())
        size = "sizeof(" + kind.replace(" ", "") + ")"
        valid = {count + "*" + size, size + "*" + count}
        for x in items:
            if not re.fullmatch(
                r"(?:"
                + ID
                + r"|sizeof\("
                + ID
                + r"\))(?:\*(?:"
                + ID
                + r"|sizeof\("
                + ID
                + r"\)))?",
                x,
            ):
                return
        if re.search(r"\b[a-zA-Z_]\w*\s*=\s*[a-zA-Z_]\w*\b", s):
            return
        note = (
            "第二个参数按字节计。题中有 "
            + count
            + " 个 "
            + kind
            + " 元素，所需字节数是 "
            + count
            + " × sizeof("
            + kind
            + ")。"
        )
    pick = "".join(o["letter"] for o, x in zip(c["options"], items) if x in valid)
    if not pick:
        return
    return {
        "answer": "建议选择 " + pick + "\n" + note,
        "mode": "cudaMalloc 参数核对",
        "calculator": True,
        "pick": pick,
        "pending": "",
        "math": "",
    }
