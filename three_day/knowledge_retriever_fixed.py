# knowledge_retriever_fixed.py
import numpy as np
from database_fixed import db_manager  # 使用修复的数据库管理器
import os
import logging
import time

# 配置离线环境
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)


class ModelLoader:
    """模型加载器"""

    def __init__(self):
        self.model = None
        self.model_name = 'paraphrase-multilingual-MiniLM-L12-v2'

    def get_model(self):
        if self.model is not None:
            return self.model

        print(f"🚀 加载模型: {self.model_name}")
        start_time = time.time()

        try:
            # 屏蔽网络请求
            import requests
            original_get = requests.get
            requests.get = lambda *args, **kwargs: None

            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)

            # 恢复网络
            requests.get = original_get

            load_time = time.time() - start_time
            print(f"✅ 模型加载成功 ({load_time:.2f}s)")
            print(f"   设备: {next(self.model.parameters()).device}")

            return self.model

        except Exception as e:
            import requests
            requests.get = original_get
            print(f"⚠️ 加载异常: {e}")
            return None


class KnowledgeRetriever:
    """知识检索器"""

    def __init__(self):
        self.model_loader = ModelLoader()
        self.knowledge_cache = None
        self.embeddings_cache = None
        self.is_initialized = False

    def initialize(self):
        """初始化检索器"""
        if self.is_initialized:
            return True

        print("📚 初始化知识检索系统...")

        # 1. 检查数据库连接
        if not db_manager.test_connection():
            print("❌ 数据库连接失败")
            return False

        # 2. 加载知识库
        if not self._load_knowledge_base():
            return False

        # 3. 加载模型
        model = self.model_loader.get_model()
        if model is None:
            print("❌ 模型加载失败")
            return False

        # 4. 生成嵌入向量
        if not self._generate_embeddings(model):
            return False

        self.is_initialized = True
        print("✅ 知识检索系统初始化完成")
        return True

    def _load_knowledge_base(self):
        """从数据库加载知识库"""
        print("  从数据库加载知识...")

        try:
            query = """
            SELECT id, fault_type, symptom_description, frequency_domain_features, 
                   time_domain_features, possible_causes, solution, severity_level
            FROM fault_knowledge
            """
            results = db_manager.execute_query(query)

            if not results:
                print("⚠️ 知识库为空，创建示例数据...")
                self._create_sample_data()
                # 重新查询
                results = db_manager.execute_query(query)
                if not results:
                    print("❌ 无法获取知识数据")
                    return False

            self.knowledge_cache = results
            print(f"   ✅ 加载 {len(self.knowledge_cache)} 条知识记录")
            return True

        except Exception as e:
            print(f"❌ 知识库加载失败: {e}")
            return False

    def _create_sample_data(self):
        """创建示例数据"""
        print("   创建示例故障知识数据...")

        sample_data = [
            ("轴承内圈故障", "振动信号在1kHz频率附近出现高能量成分，时域波形有周期性冲击特征",
             "在轴承内圈故障特征频率处出现明显峰值", "波形呈现周期性冲击，峰值因子升高",
             "安装不当、润滑不良", "更换轴承，改善润滑", "high"),
            ("轴承外圈故障", "振动能量在轴承外圈故障特征频率处集中，振动信号相对稳定",
             "在轴承外圈故障特征频率处出现峰值", "冲击幅值相对较小，但周期性明显",
             "配合过紧、异物侵入", "更换轴承，清洁安装环境", "medium"),
            ("滚动体故障", "振动信号在滚动体故障特征频率处有峰值，常伴有通过频率的边带",
             "滚动体故障频率处出现峰值，存在边带", "冲击周期对应滚动体通过频率",
             "润滑不良、材质缺陷", "更换轴承，检查润滑系统", "medium")
        ]

        insert_sql = """
        INSERT INTO fault_knowledge 
        (fault_type, symptom_description, frequency_domain_features, time_domain_features, possible_causes, solution, severity_level)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """

        for data in sample_data:
            db_manager.execute_query(insert_sql, data)

    def _generate_embeddings(self, model):
        """生成文本嵌入向量"""
        print("  生成文本嵌入向量...")

        try:
            texts = [item['symptom_description'] for item in self.knowledge_cache]
            self.embeddings_cache = model.encode(texts)
            print(f"   ✅ 生成 {len(self.embeddings_cache)} 个嵌入向量")
            return True
        except Exception as e:
            print(f"❌ 嵌入向量生成失败: {e}")
            return False

    def search(self, query, top_k=3, similarity_threshold=0.3):
        """搜索相关知识"""
        if not self.is_initialized:
            if not self.initialize():
                return []

        model = self.model_loader.get_model()
        if model is None:
            return []

        # 生成查询向量
        query_embedding = model.encode([query])[0]

        # 计算相似度
        similarities = []
        for i, knowledge_embedding in enumerate(self.embeddings_cache):
            similarity = self._cosine_similarity(query_embedding, knowledge_embedding)
            similarities.append((similarity, i))

        # 排序和过滤
        similarities.sort(key=lambda x: x[0], reverse=True)

        results = []
        for similarity, idx in similarities[:top_k]:
            if similarity >= similarity_threshold:
                knowledge_item = self.knowledge_cache[idx].copy()
                knowledge_item['similarity_score'] = float(similarity)
                results.append(knowledge_item)

        return results

    def _cosine_similarity(self, vec1, vec2):
        """计算余弦相似度"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)


# 创建全局实例
knowledge_retriever = KnowledgeRetriever()