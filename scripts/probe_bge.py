import torch
from transformers import AutoModel, AutoTokenizer

model_name = "BAAI/bge-small-zh-v1.5"

# 1. 加载模型
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

model.eval()

# 2. 准备文本
texts = [
    "张伟负责星河项目。",
    "星河项目的负责人是张伟。"
]

# 3. Tokenizer 转换
inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)

print("Token ID:")
print(inputs["input_ids"])

# 4. 模型推理
with torch.inference_mode():
    outputs = model(**inputs)

# 5. 提取 CLS 向量
vectors = outputs.last_hidden_state[:, 0]

print("模型输出维度：", outputs.last_hidden_state.shape)
print("CLS 向量维度：", vectors.shape)

# 6. L2 归一化
vectors = torch.nn.functional.normalize(
    vectors,
    p=2,
    dim=1
)

print("最终向量：")
print(vectors)

print("向量维度：", vectors.shape)