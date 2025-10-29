# optimized_retriever.py
import numpy as np
import time
from functools import lru_cache
import sys
import os

# 添加第三天模块路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'three_day'))
from three_day.database_fixed import db_manager

# 导入优化版模型加载器
from optimized_model_loader import model_loader


class OptimizedKnowledgeRetriever:
    """优化版知识检索器"""

    def __init__(self):
        self.knowledge_cache = None
        self.embeddings_cache = None
        self.is_initialized = False
        self.initialization_time = None

    def initialize(self):
        """初始化检索器（只执行一次）"""
        if self.is_initialized:
            return True

        print("📚 初始化知识检索系统...")
        start_time = time.time()

        # 1. 加载知识库
        if not self._load_knowledge_base():
            return False

        # 2. 预生成嵌入向量
        if not self._precompute_embeddings():
            return False

        self.is_initialized = True
        self.initialization_time = time.time() - start_time
        print(f"✅ 知识检索系统初始化完成 ({self.initialization_time:.2f}s)")
        return True

    def _load_knowledge_base(self):
        """加载知识库"""
        print("  从数据库加载知识...")

        try:
            query = """
            SELECT id, fault_type, symptom_description, frequency_domain_features, 
                   time_domain_features, possible_causes, solution, severity_level
            FROM fault_knowledge
            """
            results = db_manager.execute_query(query)

            if not results:
                print("⚠️ 知识库为空")
                return False

            self.knowledge_cache = results
            print(f"   ✅ 加载 {len(self.knowledge_cache)} 条知识记录")
            return True

        except Exception as e:
            print(f"❌ 知识库加载失败: {e}")
            return False

    def _precompute_embeddings(self):
        """预计算嵌入向量"""
        print("  预计算文本嵌入向量...")

        model = model_loader.get_model()
        if model is None:
            return False

        try:
            texts = [item['symptom_description'] for item in self.knowledge_cache]
            self.embeddings_cache = model.encode(texts)
            print(f"   ✅ 预计算 {len(self.embeddings_cache)} 个嵌入向量")
            return True
        except Exception as e:
            print(f"❌ 嵌入向量计算失败: {e}")
            return False

    @lru_cache(maxsize=100)
    def search_cached(self, query, top_k=3, threshold=0.3):
        """带缓存的搜索"""
        if not self.is_initialized:
            if not self.initialize():
                return []

        # 生成查询向量（使用缓存）
        query_embedding = model_loader.encode_cached(query)
        if query_embedding is None:
            return []

        # 批量计算相似度（优化版）
        similarities = self._batch_cosine_similarity(query_embedding, self.embeddings_cache)

        # 获取top_k结果
        top_indices = np.argpartition(similarities, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]

        results = []
        for idx in top_indices:
            if similarities[idx] >= threshold:
                knowledge_item = self.knowledge_cache[idx].copy()
                knowledge_item['similarity_score'] = float(similarities[idx])
                results.append(knowledge_item)

        return results

    def _batch_cosine_similarity(self, query_embedding, knowledge_embeddings):
        """批量计算余弦相似度（优化版）"""
        # 归一化向量
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        knowledge_norms = knowledge_embeddings / np.linalg.norm(knowledge_embeddings, axis=1, keepdims=True)

        # 批量点积
        similarities = np.dot(knowledge_norms, query_norm)
        return similarities

    def search(self, query, top_k=3, threshold=0.3):
        """搜索接口（保持兼容性）"""
        return self.search_cached(query, top_k, threshold)


# 全局实例
optimized_retriever = OptimizedKnowledgeRetriever()