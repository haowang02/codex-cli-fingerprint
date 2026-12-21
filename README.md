# Codex CLI 指纹检测

根据 Codex CLI 的回答，判断实际使用的模型是否与你指定的模型一致。

## 快速开始

需要 Python 3.8+ 和已配置好的 [Codex CLI](https://github.com/openai/codex)。将 `gpt-6.3-astra` 换成要检测的模型名。

**macOS / Linux**

```bash
curl -fsSL https://da.gd/codex-fp | python3 - -m gpt-6.3-astra
```

**Windows（PowerShell 或 CMD）**

```powershell
cmd /d /c "curl.exe -fsSL https://da.gd/codex-fp | py -3 - -m gpt-6.3-astra"
```

如果找不到 `py`，将 `py -3` 换成 `python`。

如果短链访问慢或打不开，可将命令中的网址换成 [GitHub 直链](https://raw.githubusercontent.com/haowang02/codex-cli-fingerprint/main/codex_fingerprint.py)。

<details>
<summary>使用 wget 或在本地运行</summary>

**使用 wget**

```bash
wget -qO- https://da.gd/codex-fp | python3 - -m gpt-6.3-astra
```

**在仓库目录中运行**

```bash
python3 codex_fingerprint.py -m gpt-6.3-astra
```

</details>

- `-m`（`--model`）指定模型，必填。
- `-r`（`--reasoning-effort`）设置推理强度，默认 `low`。
- `--retries` 设置重试次数，默认 `1`，设为 `0` 关闭。

## 如何看结果

排名第一的是参考库中指纹最接近的模型。**最后一行**会显示它是否与你指定的模型一致。

<img src="./example.png" alt="gpt-6.3-astra 检测示例，排名第一，置信度为 93.5%" width="760">

只有 3 次回答都有效时，才会显示置信度（`Confidence`）。指纹匹配结果仅供参考。

## 来源与致谢

- [Dubias](https://github.com/Ikaleio/dubias/tree/a948d008d14359abe101cb0945b7f27c524a62ba) 提供指纹数据和检测算法，见 [MIT 许可](LICENSE.lm-detector)
- [LINUX DO](https://linux.do/) · 新的理想型社区
