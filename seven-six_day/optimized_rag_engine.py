# optimized_rag_engine.py
import time
from functools import lru_cache
import sys
import os

# 添加模块路径
sys.path.append(os.path.dirname(__file__))

from optimized_retriever import optimized_retriever
from three_day.database_fixed import db_manager
import json


class OptimizedRAGEngine:
    """优化版RAG引擎"""

    def __init__(self, openai_api_key=None):
        self.openai_api_key = openai_api_key
        self.use_openai = openai_api_key is not None

        if self.use_openai:
            import openai
            openai.api_key = openai_api_key
            print("🔗 OpenAI API 已配置")
        else:
            print("🤖 使用模拟模式")

        # 预初始化检索器
        print("🔄 预初始化RAG系统...")
        start_time = time.time()
        if optimized_retriever.initialize():
            init_time = time.time() - start_time
            print(f"✅ RAG系统就绪 ({init_time:.2f}s)")
        else:
            print("❌ RAG系统初始化失败")

    @lru_cache(maxsize=50)
    def chat_cached(self, user_question):
        """带缓存的聊天"""
        start_time = time.time()

        # 1. 知识检索（使用优化版）
        retrieved_knowledge = optimized_retriever.search(user_question, top_k=3)

        # 2. 生成回答
        if self.use_openai and retrieved_knowledge:
            answer = self._generate_with_openai(user_question, retrieved_knowledge)
            response_source = "openai"
        else:
            answer = self._generate_fallback(user_question, retrieved_knowledge)
            response_source = "fallback"

        processing_time = time.time() - start_time

        return {
            'question': user_question,
            'answer': answer,
            'sources': retrieved_knowledge,
            'source_count': len(retrieved_knowledge),
            'response_source': response_source,
            'processing_time': round(processing_time, 2)
        }

    def chat(self, user_question):
        """聊天接口（保持兼容性）"""
        return self.chat_cached(user_question)

    def _generate_with_openai(self, question, knowledge):
        """使用OpenAI生成回答"""
        try:
            import openai

            prompt = self._build_prompt(question, knowledge)

            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"OpenAI调用失败: {e}")
            return self._generate_fallback(question, knowledge)

    def _generate_fallback(self, question, knowledge):
        """生成备选回答"""
        if not knowledge:
            return f"关于'{question}'，我目前没有足够的相关故障诊断知识。建议提供更详细的振动信号特征进行分析。"

        primary_fault = knowledge[0]

        answer = f"基于知识库分析，您的问题可能与【{primary_fault['fault_type']}】相关（相似度: {primary_fault['similarity_score']:.3f}）。\n\n"
        answer += f"🔍 典型症状:\n{primary_fault['symptom_description']}\n\n"

        if primary_fault.get('possible_causes'):
            answer += f"🛠️ 可能原因:\n{primary_fault['possible_causes']}\n\n"

        if primary_fault.get('solution'):
            answer += f"💡 建议措施:\n{primary_fault['solution']}\n\n"

        answer += "📝 注：此为基于知识检索的初步分析，请结合具体设备情况进一步确认。"

        return answer

    def _build_prompt(self, question, knowledge):
        """构建提示词"""
        context = "你是一个专业的机械故障诊断专家。请根据以下知识库信息回答用户问题：\n\n"

        for i, item in enumerate(knowledge, 1):
            context += f"【知识{i}】\n"
            context += f"故障类型: {item['fault_type']}\n"
            context += f"症状描述: {item['symptom_description']}\n"
            if item.get('frequency_domain_features'):
                context += f"频域特征: {item['frequency_domain_features']}\n"
            if item.get('time_domain_features'):
                context += f"时域特征: {item['time_domain_features']}\n"
            if item.get('possible_causes'):
                context += f"可能原因: {item['possible_causes']}\n"
            if item.get('solution'):
                context += f"解决方案: {item['solution']}\n"
            context += f"相关度: {item.get('similarity_score', 0):.3f}\n\n"

        context += f"用户问题: {question}\n\n"
        context += "请基于以上知识给出专业、准确的回答。"

        return context