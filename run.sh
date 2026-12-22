#!/bin/sh
# 查找 Python 3.8+，下载并运行 codex_fingerprint.py，参数原样传递。

{   # 用花括号包住全文，下载不完整时整段都不会执行。
    url=https://raw.githubusercontent.com/haowang02/codex-cli-fingerprint/main/codex_fingerprint.py

    for name in python3 python; do
        python=$(command -v "$name") || continue
        # macOS 没装命令行工具时，运行 /usr/bin/python3 会弹出安装窗口。
        if [ "$python" = /usr/bin/python3 ] && [ "$(uname)" = Darwin ]; then
            xcode-select -p >/dev/null 2>&1 || continue
        fi
        "$python" -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2>/dev/null || continue

        if command -v curl >/dev/null; then
            script=$(curl -fsSL "$url") || exit
        else
            script=$(wget -qO- "$url") || exit
        fi
        printf '%s\n' "$script" | "$python" - "$@"
        exit
    done

    echo "找不到 Python 3.8 或更高版本，请先安装：https://www.python.org/downloads/" >&2
    exit 1
}
