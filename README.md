# Zero-DCE 低光照图像增强量化评测（LOL-v1 Eval15）

在 LOL-v1 Eval15 配对测试集（15 对低光/正常光图片，600×400）上，对比原始输入、Gamma 校正基线与 Zero-DCE 官方预训练模型的 PSNR / SSIM，并测量 CPU 推理耗时。所有数字均为本仓库脚本实测，未做任何修饰。

![低光输入 / Gamma 0.4 / Zero-DCE / 正常光参考对比](results/Zero-DCE%20%E5%AF%B9%E6%AF%94%E5%9B%BE.png)

## 结果（15 对，均值 ± 样本标准差，中位数）

| 方法 | PSNR (dB) ↑ | SSIM ↑ |
|---|---|---|
| 原始低光输入 | 7.773 ± 2.617（中位 6.817） | 0.191 ± 0.095（中位 0.187） |
| Gamma 校正 γ=0.4（预先设定的主基线） | 14.586 ± 4.342（中位 13.986） | 0.621 ± 0.116（中位 0.667） |
| Gamma 校正 γ=0.3（探索性扫描） | 16.658 ± 3.520（中位 16.354） | 0.642 ± 0.100（中位 0.685） |
| Gamma 校正 γ=0.5（探索性扫描） | 12.329 ± 4.056（中位 11.500） | 0.561 ± 0.135（中位 0.589） |
| Gamma 校正 γ=0.6（探索性扫描） | 10.671 ± 3.548（中位 9.764） | 0.477 ± 0.144（中位 0.488） |
| **Zero-DCE（官方预训练权重）** | **14.861 ± 4.422（中位 13.848）** | **0.563 ± 0.129（中位 0.600）** |

逐图结果见 `results/per_image.csv`，汇总见 `results/summary.json`，四联对比图（低光输入 / Gamma 0.4 / Zero-DCE / 正常光参考）见上图及 `results/Zero-DCE 对比图.png`。

### 如实结论

- Zero-DCE 相对原始输入大幅提升：PSNR +7.09 dB、SSIM +0.371，15 张图逐图全部优于输入。
- Zero-DCE 相对预先设定的 Gamma 0.4 基线**并不占优**：PSNR 仅高 0.27 dB（逐图 8/15 胜），SSIM 低 0.059（逐图仅 1/15 胜）。不能宣称“显著优于传统方法”。
- 探索性扫描中 γ=0.3 的 Gamma 在本测试集上指标更高，但参数是在看过测试集后比较的，属于事后调参，不能当作公平结论；若要报告经过调优的 Gamma 基线，应先在独立验证集上选 γ，再固定参数跑 Eval15。
- Zero-DCE 的价值不在本测试集的 PSNR/SSIM，而在于：零参考训练（不需要配对的正常光图像监督）、逐像素自适应曲线（同一张图不同区域提亮程度不同）、模型仅约 7.9 万参数。示例图可用于定性对照；本实验没有做盲评，不能据此宣称主观画质更好。

### 推理耗时

600×400 图片、CPU、PyTorch 4 线程、预热 3 次后逐张计时 15 张：均值 **0.996 s/张**，中位数 0.977 s/张，范围 0.817–1.217 s/张。环境为共享云端 CPU（Python 3.12.3、torch 2.5.1+cpu、Linux x86_64、4 核），历史计时包括模型前向和输出转为 NumPy，不包括输入转换与指标计算。新脚本另外报告纯模型前向耗时；不同机器的耗时不可直接比较。

## 方法

- **数据**：LOL-v1 Eval15，low/high 各 15 张，文件名一一对应，全部 600×400 RGB。来源为 [固定版本的 Hugging Face 镜像](https://huggingface.co/datasets/Erik-369/LOL/tree/3bd7873b561a54aaf4cc6d30ff4b0a7f9085461c/eval15)；每个文件的 SHA256 见 `eval15.sha256`。
- **权重**：官方仓库 https://github.com/Li-Chongyi/Zero-DCE 在 commit `e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd` 下的 `Zero-DCE_code/snapshots/Epoch99.pth`（320,017 字节，SHA256 `a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612`）。
- **实现**：不运行官方仓库代码。DCE-Net 结构按论文（Guo et al., CVPR 2020）在 `scripts/evaluate.py` 中自写：7 层 3×3 卷积、32 通道、对称跳跃拼接、tanh 输出 24 张逐像素参数图、8 轮曲线迭代 `I ← I + r·(I² − I)`。权重以 `torch.load(..., weights_only=True)` 加载已通过 SHA256 校验的权重，state_dict 共 14 个键，与自写结构键名和形状完全匹配（strict 加载成功），模型参数量 79,416。
- **指标**：scikit-image 的 PSNR / SSIM，`data_range=1.0`、`channel_axis=-1`，在 RGB float [0, 1] 数组上计算，参考为配对的正常光图片；输出在算指标前裁剪到 [0, 1]。
- **Gamma 基线**：`I^γ`，I 归一化到 [0, 1]。γ=0.4 为实验前设定的主基线；γ=0.3/0.5/0.6 为探索性扫描，单独标注。

## 复跑

使用 Python 3.12。Linux 上安装 PyTorch 官方 CPU 版，再单独安装 PyPI 依赖：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python scripts/evaluate.py --download --threads 4
```

Windows 可先用 `py -3.12 -m venv .venv`，然后把上述命令的解释器换成 `.venv\Scripts\python.exe`。

`--download` 下载缺失的 Eval15 图片和官方权重，运行前对已缓存文件也重新计算 SHA256。默认输出到 `results/rerun/`，不会覆盖仓库保留的历史结果；可通过 `--out-dir` 自选输出路径。重跑输出包括逐图 CSV、汇总 JSON 和四联对比图。新汇总用未经四舍五入的逐图分数计算指标，并报告与主基线 γ=0.4 的逐图差值均值及胜负数。CPU 耗时受硬件影响，不预期与历史值吻合。

运行本地回归测试（无需下载数据集或权重）：`.venv/bin/python -m unittest discover -s tests -v`。

## 许可证与使用范围

Zero-DCE 官方仓库声明代码与权重仅供学术研究、非商业使用（CC BY-NC 4.0）。本评测为个人学习与简历项目复现，属非商业学术用途；如需商用请联系原作者。LOL 数据集版权归原作者所有，本目录不包含数据集图片。

## 局限性

- Eval15 只有 15 对图片，样本量小，均值受个别图片影响大，结论不能推广到其他低光场景；标准差也如实报告了这一点。
- PSNR/SSIM 衡量的是与正常光参考的像素/结构接近程度，不完全代表视觉质量：提亮过头可能抬高 PSNR 却让画面发灰，这些指标不能判定色彩自然度。
- Gamma 参数扫描是在测试集上事后比较的（探索性），γ=0.3 的优势可能过拟合这 15 张图。
- 本评测使用官方预训练权重做推理复现，未重新训练；Zero-DCE 的零参考训练过程（空间一致性、曝光控制、颜色恒常、光照平滑四项损失）不在本次实测范围内。
- CPU 耗时来自共享云端环境，绝对值参考意义有限。
