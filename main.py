import os
import pandas as pd
from zhipuai import ZhipuAI

# ===================== 1、配置API信息 =====================
API_KEY = os.getenv("ZHIPU_API_KEY", "")
client = ZhipuAI(api_key=API_KEY)

# ===================== 2、定义多套待对比的Prompt模板 =====================
prompt_templates = [
    {
        "prompt_name": "基础版Prompt",
        "content": """请阅读下面岗位描述，提取岗位需要的技能。
岗位描述：{question}
直接输出技能列表。"""
    },
    {
        "prompt_name": "优化版Prompt",
        "content": """#任务：岗位JD技能提取
##要求
1.仔细阅读岗位描述，精准提取岗位要求的技术技能、软技能；
2.输出格式为JSON数组，只输出JSON，不要多余解释；
3.不要编造不存在的技能；
4.只输出明确提到的技能。

岗位描述：{question}
输出："""
    }
]

# =====================3、测试问题集=====================
test_questions = [
    "岗位需要掌握Python、MySQL，会数据分析，有RAG项目经验优先，有良好沟通能力。",
    "需要熟练使用LangChain做应用开发，熟悉Prompt调优，了解向量数据库，本科在读。",
    "要求会pandas做数据清洗，了解大模型API调用，具备文档处理能力。"
]

expect_keywords = ["Python","MySQL","RAG","LangChain","Prompt","向量数据库","pandas"]
result_list = []

# =====================4、批量调用评测 =====================
print("=====开始批量Prompt评测=====")
for question in test_questions:
    for prompt_item in prompt_templates:
        current_prompt = prompt_item["content"].format(question=question)
        print(f"\n正在执行：问题={question[:25]}..., Prompt={prompt_item['prompt_name']}")
        try:
            response = client.chat.completions.create(
                model="glm-4-flash",  # 免费轻量模型，效果足够
                messages=[{"role": "user", "content": current_prompt}],
                temperature=0.1,
                max_tokens=512
            )
            model_output = response.choices[0].message.content
        except Exception as e:
            model_output = f"调用失败:{str(e)}"

        # 简单自动评测
        output_len = len(model_output)
        hit_count = sum(1 for kw in expect_keywords if kw in model_output)

        result_list.append({
            "测试问题": question,
            "Prompt版本": prompt_item["prompt_name"],
            "使用的Prompt": current_prompt,
            "模型输出": model_output,
            "输出字符长度": output_len,
            "命中关键词数量(得分)": hit_count
        })

# =====================5、保存结果 =====================
df_result = pd.DataFrame(result_list)
df_result.to_csv("eval_result.csv", encoding="utf_8_sig", index=False)
print("\n✅全部评测完成！结果已保存 eval_result.csv")
print(df_result[["测试问题","Prompt版本","命中关键词数量(得分)"]])
