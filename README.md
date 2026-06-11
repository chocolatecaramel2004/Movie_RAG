# Movie RAG — 电影问答系统

基于检索增强生成（RAG）技术的电影知识问答 Web 应用，使用 MovieQA 数据集、OpenAI API 和 Flask 构建。

---

## 功能特性

- **自由问答**：用自然语言提问任何关于电影的问题，系统从知识库中检索相关内容并生成回答。
- **测试模式**：随机抽取 MovieQA 数据集中的多选题，由 AI 作答并给出解析。
- **语义检索**：使用 OpenAI `text-embedding-3-small` 对知识库进行向量化，通过余弦相似度匹配最相关文档。
- **本地缓存**：向量索引构建后保存至本地，后续启动无需重新调用 Embedding API。
- **代理支持**：支持配置 HTTP 代理（适用于无法直连 OpenAI 的网络环境）。

---

## 技术栈

| 层级 | 技术 |
|---|---|
| 后端框架 | Flask 3.x |
| 前端模板 | Jinja2（无 npm） |
| 语言模型 | OpenAI `gpt-4o-mini` |
| 向量模型 | OpenAI `text-embedding-3-small` |
| 向量检索 | NumPy（余弦相似度） |
| 数据集 | MovieQA（`movies.json`、`qa.json`、`splits.json`） |
| 配置管理 | python-dotenv |

---

## 目录结构

```
Movie_RAG/
├── app.py              # Flask 应用入口，路由定义
├── rag.py              # RAG 引擎（索引构建、检索、生成）
├── ai_client.py        # OpenAI API 封装（聊天 + 嵌入）
├── config.py           # 配置读写、路径常量
├── requirements.txt    # Python 依赖
├── .env                # API Key 与代理配置（不纳入版本控制）
├── MovieQA/            # 数据集文件
│   ├── movies.json
│   ├── qa.json
│   └── splits.json
├── vector_store/       # 向量索引缓存（自动生成）
│   ├── embeddings.npy
│   └── metadata.json
├── templates/          # Jinja2 HTML 模板
│   ├── base.html
│   ├── index.html
│   ├── setup.html
│   ├── chat.html
│   └── quiz.html
└── static/             # 静态资源（CSS 等）
```

---

## 快速开始

### 1. 克隆项目并安装依赖

```bash
cd Movie_RAG
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. 准备数据集

将 MovieQA 数据集文件放入 `MovieQA/` 目录：

```
MovieQA/movies.json
MovieQA/qa.json
MovieQA/splits.json
```

### 3. 启动应用

```bash
python app.py
```

浏览器访问 [http://localhost](http://localhost)（端口 80）。

### 4. 初始化配置

首次访问时会跳转至配置页面：

1. 输入 OpenAI API Key（格式：`sk-...`）。
2. 如需代理，填写代理地址（例如 `http://127.0.0.1:10090`）。
3. 点击"保存并构建索引"，系统将调用 `text-embedding-3-small` 对知识库进行向量化（首次约需数分钟）。
4. 索引构建完成后即可使用问答和测试功能。

---

## 环境变量（`.env`）

```env
OPENAI_API_KEY=sk-...
OPENAI_PROXY=http://127.0.0.1:10090   # 可选，无需代理时留空
```

> `.env` 文件由应用自动创建和维护，也可手动编辑。请勿将其提交至版本控制。

---

## 注意事项

- 构建向量索引会消耗 OpenAI Embedding API 额度（费用取决于知识库文档数量）。
- 索引一旦缓存至 `vector_store/`，后续重启无需重新构建，除非手动删除缓存或点击"重建索引"。
- 应用运行在 **端口 80**，如有冲突请修改 `app.py` 末尾的 `port` 参数。
