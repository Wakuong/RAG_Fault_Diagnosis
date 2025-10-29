# optimized_model_loader.py
import time
from sentence_transformers import SentenceTransformer
import os
import logging
from functools import lru_cache

# 配置离线环境
os.environ['TRANSFORMERS_OFFLINE'] = '1'
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)


class OptimizedModelLoader:
    """优化版模型加载器 - 单例模式 + 缓存"""

    _instance = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(OptimizedModelLoader, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, '_initialized'):
            self.model_name = 'paraphrase-multilingual-MiniLM-L12-v2'
            self._initialized = True

    def get_model(self):
        """获取模型（单例）"""
        if self._model is None:
            print(f"🚀 首次加载模型: {self.model_name}")
            start_time = time.time()

            try:
                # 屏蔽网络请求
                import requests
                original_get = requests.get
                requests.get = lambda *args, **kwargs: None

                self._model = SentenceTransformer(self.model_name)

                # 恢复网络
                requests.get = original_get

                load_time = time.time() - start_time
                print(f"✅ 模型加载完成 ({load_time:.2f}s)")
                if self._model is not None:
                    print(f"   设备: {next(self._model.parameters()).device}")
                    print(f"   维度: {self._model.get_sentence_embedding_dimension()}D")

            except Exception as e:
                print(f"❌ 模型加载失败: {e}")
                # 尝试小型模型
                try:
                    self._model = SentenceTransformer('paraphrase-MiniLM-L3-v2')
                    print("✅ 备选模型加载成功")
                except Exception as e2:
                    print(f"❌ 备选模型也失败: {e2}")

        return self._model

    @lru_cache(maxsize=100)
    def encode_cached(self, text):
        """带缓存的文本编码"""
        model = self.get_model()
        if model is None:
            return None
        return model.encode([text])[0]


# 全局单例实例
model_loader = OptimizedModelLoader()