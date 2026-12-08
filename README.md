# CrossLens · 跨镜头检索辅助工作台

审核人员上传一张目标图片后，CrossLens 会在多个摄像头的图库中检索外观相近的候选。审核人员可以缩小摄像头范围，逐张查看排序依据，标记需要跟进的候选，再从历史记录中找回复核备注。

[浏览真实运行截图](https://tzffm.github.io/CrossLens-ReID/) · [产品设计与评估记录](docs/AI_PRODUCT_CASE.md)

[![候选结果界面，展示模型检索返回的图片、来源摄像头、特征距离和人工复核控件](docs/search-results.png)](docs/search-results.png)

截图采集时，将 5 张公开样图接入本地工作台的图库，用项目权重检索一张撑伞行走的照片。模型返回的前三项都是同组连拍中的其他曝光帧，首位特征距离为 `0.036924`。样图缺少摄像头编号，界面显示 `UNKNOWN`。点击截图可放大查看候选与复核控件。

步行照片裁自 Eadweard Muybridge 的《Woman Opening Parasol》第 38 版，另外两张候选为 scikit-image 的 `astronaut` 和 `camera` 示例照片。[大都会艺术博物馆藏品原图](https://www.metmuseum.org/art/collection/search/268623) · [scikit-image 照片来源](https://scikit-image.org/docs/stable/api/skimage.data.html)

<details>
<summary>查看新建检索和复核记录截图</summary>

**新建检索**　选择目标图片、摄像头范围和候选数量。

[![新建检索页面，包含图片上传区与检索条件](docs/preview.png)](docs/preview.png)

**检索记录**　审核人员可以按复核状态筛选任务，打开详情回看候选与备注。

[![检索记录页面，展示本次运行产生的记录](docs/review-history.png)](docs/review-history.png)

</details>

下载或克隆仓库后，用浏览器打开 [docs/index.html](docs/index.html) 即可离线浏览这三张截图。要上传自己的图片、检索和复核，请按下方步骤启动工作台。

## 工作台能做什么

| 操作 | 界面行为 |
| --- | --- |
| 发起检索 | 上传 PNG、JPG、JPEG 或 BMP，选择摄像头范围及 Top 8、12、16 或 24。 |
| 阅读候选 | 模型按图像特征距离从小到大排序，展示来源摄像头和位次。距离越小表示外观特征越接近，身份判断仍需人工复核。 |
| 逐项复核 | 对单个候选选择确认、排除或继续复核，并填写备注。 |
| 回看记录 | 按复核状态筛选历史记录，查看当时的条件与候选，也可删除记录及对应上传图片。 |
| 查看流程说明 | 内置助手通过关键词回答筛选、隐私和复核流程问题。 |

## 在本地跑通一次检索

以下 PowerShell 命令在仓库根目录执行。体验上传和复核流程只需要 Python 3 与 Flask。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "Flask>=3,<4"
New-Item -ItemType Directory -Force front/static/gallery
```

1. 将几张有权使用的示例图片放进 `front/static/gallery/`，例如 `sample_c1_01.jpg`、`sample_c2_02.jpg`。文件名中的 `_c1`、`_c2` 用于识别摄像头。仓库不附行人图库。
2. 在同一窗口执行以下命令，启动本地工作台。

   ```powershell
   $env:CROSSLENS_DEMO_MODE = "1"
   .\.venv\Scripts\python.exe front/we.py
   ```

3. 打开 [本地工作台](http://127.0.0.1:8086)，上传查询图片，先选“全部摄像头”，发起检索。选一个候选填写复核备注，再打开检索记录查看结果。

模型不可用时，显式开启的演示模式会按文件名规则选出候选，界面标注“演示排序”。关闭演示模式后，模型加载失败会在界面显示“模型不可用”。如果项目同级已有 `market1501/gallery/`，程序会优先读取该目录。当前使用的演示图库为空时，候选数为零。

SQLite 将记录保存在 `front/data/search_records.db`，上传图片保存在 `front/static/query/`。Flask 开发服务默认监听本机回环地址，适合单用户体验。

## 接入真实模型

从仓库根目录用同一 Python 环境安装完整依赖。模型、训练数据和查询图片请按各自的使用条件单独准备。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

默认入口读取 Market1501 格式的数据和与该数据集匹配的 ResNet-50 检查点。目录布局如下，`REIDsystem/` 代表当前仓库目录，可使用其他名称。

```text
工作目录/
├── market1501/
│   ├── train/       # Market1501 的 bounding_box_train
│   ├── query/
│   └── gallery/     # Market1501 的 bounding_box_test
└── REIDsystem/
    └── front/log/best_model.pth.tar
```

停止演示服务后，运行以下命令。在网页上传一张查询图片，首次检索会加载权重并编码图库，后续请求复用当前进程中的特征缓存。

```powershell
$env:CROSSLENS_DEMO_MODE = "0"
.\.venv\Scripts\python.exe front/we.py
```

Web 检索使用 ResNet 输出的全局特征，归一化后按余弦距离排序。查询文件名包含摄像头标记时，模型会跳过同一摄像头的候选。数据集读取、模型加载和排序的实现见 [数据管理器](util/data_manager.py) 和 [检索入口](train_alignedreid.py)。

## 研究来源与许可

CrossLens 在 Hao Luo 等人的 AlignedReID++ 实现上增加了本地 Web 工作台和人工复核流程。原研究报告的基准结果、模型下载入口和实验设置可在作者仓库中查阅。[AlignedReID 上游仓库](https://github.com/michuanhaohao/AlignedReID)

- Hao Luo, Wei Jiang, Xuan Zhang, Xing Fan, Jingjing Qian, Chi Zhang. *AlignedReID++: Dynamically matching local information for person re-identification*. Pattern Recognition, 94, 53–61, 2019. [论文](https://doi.org/10.1016/j.patcog.2019.05.028)
- Xuan Zhang 等. *AlignedReID: Surpassing Human-Level Performance in Person Re-Identification*. 2017. [arXiv](https://arxiv.org/abs/1711.08184)

原始代码采用 MIT 许可，保留 Copyright © 2018 Hao Luo 署名。[LICENSE](LICENSE)
