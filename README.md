# Codex CLI 指纹检测

根据 Codex CLI 的回答，判断实际使用的模型是否与你指定的模型一致。

## 快速开始

需要 Python 3.8+ 和已配置好的 [Codex CLI](https://github.com/openai/codex)。将 `gpt-6.3-astra` 换成要检测的模型名。

**macOS / Linux**

```bash
# curl
curl -fsSL https://da.gd/codex-fp-s | sh -s -- -m gpt-6.3-astra

# wget
wget -qO- https://da.gd/codex-fp-s | sh -s -- -m gpt-6.3-astra
```

**Windows（PowerShell 或 CMD）**

```powershell
powershell -nop -c "& ([scriptblock]::Create((irm https://da.gd/codex-fp-p))) -m gpt-6.3-astra"
```

以上命令会自动查找 Python。如果短链打不开，可换成 GitHub 直链：[run.sh](https://raw.githubusercontent.com/haowang02/codex-cli-fingerprint/main/run.sh)、[run.ps1](https://raw.githubusercontent.com/haowang02/codex-cli-fingerprint/main/run.ps1)。

<details>
<summary>在仓库目录中运行</summary>

```bash
python3 codex_fingerprint.py -m gpt-6.3-astra
```

Windows 上将 `python3` 换成 `python` 或 `py -3`。

</details>

- `-m`（`--model`）指定模型，必填。
- `-r`（`--reasoning-effort`）设置推理强度，默认 `low`。
- `--retries` 设置每题失败后的重试次数，默认 `1`，设为 `0` 关闭。

## 如何看结果

排名第一的是参考库中指纹最接近的模型。**最后一行**会显示它是否与你指定的模型一致。

<img src="./example.png" alt="gpt-6.3-astra 检测示例，排名第一，置信度为 93.5%" width="760">

只有 3 次回答都有效时，才会显示置信度（`Confidence`）。指纹匹配结果仅供参考。

## 来源与致谢

- [Dubias](https://github.com/Ikaleio/dubias/tree/a948d008d14359abe101cb0945b7f27c524a62ba) 提供指纹数据和检测算法，见 [MIT 许可](LICENSE.lm-detector)
- [LINUX DO](https://linux.do/) · 新的理想型社区
