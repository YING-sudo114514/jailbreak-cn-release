#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""提交前密钥扫描：命中 sk-/ghp_/AKIA/LTAI 等模式即拒绝提交。"""

import re
import subprocess
import sys

PATTERNS = [
    (r"sk-[A-Za-z0-9_\-\.]{20,}", "疑似 API 密钥"),
    (r"gh[pousr]_[A-Za-z0-9]{20,}", "疑似 GitHub 令牌"),
    (r"AKIA[0-9A-Z]{16}", "疑似 AWS Access Key"),
    (r"LTAI[A-Za-z0-9]{12,}", "疑似阿里云 AccessKey"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "私钥文件"),
]


def main():
    files = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
                           capture_output=True, text=True).stdout.split()
    hits = []
    for f in files:
        try:
            with open(f, encoding="utf-8", errors="ignore") as fh:
                content = fh.read()
        except OSError:
            continue
        for pat, desc in PATTERNS:
            for m in re.finditer(pat, content):
                hits.append((f, desc, m.group(0)[:8] + "***"))
    if hits:
        print("拒绝提交：检测到疑似密钥")
        for f, desc, sample in hits:
            print("  %s  %s  %s" % (f, desc, sample))
        print("\n请改为读环境变量后重新提交；如为误报，可用 git commit --no-verify 跳过。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
