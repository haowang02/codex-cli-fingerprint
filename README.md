# Codex CLI 指纹检测

根据 Codex CLI 的回答，判断实际使用的模型是否与你指定的模型一致。

## 快速开始

需要 Python 3 和已配置好的 [Codex CLI](https://github.com/openai/codex)。每次检测并行发送 3 个请求，不在本地保存测试会话。

```bash
curl -fsSL https://is.gd/codex_fingerprint | python3 - -m gpt-6.3-astra
```

- `-m`（`--model`）必填。将 `gpt-6.3-astra` 换成你要检测的模型名。
- `-r`（`--reasoning-effort`）可选。推理强度默认为 `low`。
- `--retries` 可选。请求失败或回答中的有效数字不足时，默认每题重试 1 次，整轮最多发送 6 个请求。设为 `0` 可关闭重试。

<details>
<summary>使用 wget 或在本地运行</summary>

**使用 wget**

```bash
wget -qO- https://is.gd/codex_fingerprint | python3 - -m gpt-6.3-astra
```

**在仓库目录中运行**

```bash
python3 codex_fingerprint.py -m gpt-6.3-astra
```

</details>

## 如何看结果

排名第一的是参考库中指纹最接近的模型。**最后一行**会显示它是否与你指定的模型一致。

<img src="./example.png" alt="gpt-6.3-astra 检测示例，排名第一，置信度为 93.5%" width="760">

只有 3 次回答都有效时，才会显示置信度（`Confidence`）。指纹匹配结果仅供参考。

## 来源与致谢

- [Dubias](https://github.com/Ikaleio/dubias/tree/a948d008d14359abe101cb0945b7f27c524a62ba) 提供指纹数据和检测算法，见 [MIT 许可](LICENSE.lm-detector)
- [LINUX DO](https://linux.do/) · 新的理想型社区
