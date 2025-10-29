# app_optimized.py
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import datetime
import sys
import os
import time
from sixth_day.inference_engine import CNNInferenceEngine
# 添加模块路径
sys.path.append(os.path.dirname(__file__))

try:
    from optimized_rag_engine import OptimizedRAGEngine
    from three_day.database_fixed import db_manager

    print("✅ 优化版模块导入成功")
except ImportError as e:
    print(f"❌ 模块导入失败: {e}")
    # 回退到原版本
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'three_day'))
    from three_day.rag_engine_fixed import RAGEngine

    print("⚠️ 使用原版RAG引擎")


class OptimizedFaultDiagnosisApp:
    """优化版故障诊断Web应用"""

    def __init__(self):
        # 测量初始化时间
        start_time = time.time()
        try:
            self.rag_engine = OptimizedRAGEngine()
        except:
            # 回退到原版本
            self.rag_engine = RAGEngine()
        init_time = time.time() - start_time
        print(f"🚀 应用初始化完成 ({init_time:.2f}s)")
        self.cnn_engine = CNNInferenceEngine()
        # 查询统计
        self.query_count = 0
        self.total_response_time = 0

    def create_optimized_interface(self):
        """创建优化界面"""
        with gr.Blocks(
                title="智能机械故障诊断系统 - 优化版",
                theme=gr.themes.Soft()
        ) as demo:
            gr.Markdown("# 🏭 智能机械故障诊断系统")
            gr.Markdown("**优化版 - 快速响应**")

            with gr.Tab("💬 智能问答"):
                self.create_chat_tab()

            with gr.Tab("🔍 故障诊断"):
                self.create_diagnosis_tab()

            with gr.Tab("📊 知识库"):
                self.create_knowledge_tab()

            with gr.Tab("📈 性能监控"):
                self.create_monitor_tab()

        return demo

    def create_chat_tab(self):
        """创建问答标签页"""
        with gr.Row():
            with gr.Column(scale=1):
                question = gr.Textbox(
                    label="输入故障诊断问题",
                    placeholder="例如：轴承内圈故障有什么特征？",
                    lines=3
                )
                ask_btn = gr.Button("快速提问", variant="primary")

                # 性能提示
                gr.Markdown("💡 **优化特性:**\n- 模型预加载\n- 查询缓存\n- 向量计算优化")

                gr.Examples(
                    examples=[
                        "轴承内圈故障的振动特征是什么？",
                        "设备振动大且频谱中有2倍转频怎么处理？",
                        "滚动体故障有哪些典型症状？"
                    ],
                    inputs=question
                )

            with gr.Column(scale=2):
                answer = gr.Textbox(
                    label="AI分析结果",
                    lines=8,
                    max_lines=12
                )

                # 性能统计
                with gr.Row():
                    response_time = gr.Textbox(
                        label="响应时间",
                        interactive=False
                    )
                    query_count = gr.Textbox(
                        label="查询次数",
                        interactive=False
                    )

        def optimized_chat(question):
            """优化版聊天处理"""
            if not question.strip():
                return "请输入问题", "0.00s", f"{self.query_count}"

            start_time = time.time()
            response = self.rag_engine.chat(question)
            processing_time = time.time() - start_time

            # 更新统计
            self.query_count += 1
            self.total_response_time += processing_time

            # 格式化回答
            answer_text = f"💡 AI分析结果 (响应: {response['processing_time']}s):\n\n{response['answer']}"

            return answer_text, f"{processing_time:.2f}s", f"{self.query_count}"

        ask_btn.click(
            optimized_chat,
            inputs=[question],
            outputs=[answer, response_time, query_count]
        )

    def create_diagnosis_tab(self):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 🔧 上传振动信号文件")
                file_input = gr.File(label="请上传 .mat 文件", file_types=[".mat"])
                diagnose_btn = gr.Button("开始诊断", variant="primary")
            with gr.Column(scale=2):
                diagnosis_result = gr.Textbox(label="诊断结果", lines=10)
        diagnose_btn.click(self.real_diagnosis, inputs=[file_input], outputs=[diagnosis_result])

    def create_knowledge_tab(self):
        """创建知识库标签页"""
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 知识库")
                knowledge_table = gr.Dataframe(
                    label="故障知识",
                    interactive=False
                )
                refresh_btn = gr.Button("刷新")

        refresh_btn.click(
            self.load_knowledge,
            outputs=[knowledge_table]
        )

    def create_monitor_tab(self):
        """创建性能监控标签页"""
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 系统性能")

                performance_stats = gr.Textbox(
                    label="性能统计",
                    lines=6,
                    value="等待数据..."
                )

                refresh_stats_btn = gr.Button("刷新统计")

            with gr.Column():
                gr.Markdown("### 优化效果")

                optimization_info = gr.Markdown("""
                **优化措施:**
                - ✅ 模型单例模式
                - ✅ 查询结果缓存  
                - ✅ 向量预计算
                - ✅ 批量相似度计算
                - ✅ 数据库连接优化

                **预期效果:**
                - 首次查询: 3-5秒
                - 后续查询: 0.1-0.5秒
                - 缓存命中: 90%+
                """)

        refresh_stats_btn.click(
            self.get_performance_stats,
            outputs=[performance_stats]
        )

    def real_diagnosis(self, file):
        if file is None:
            return "请上传一个 .mat 文件"
        try:
            result = self.cnn_engine.predict(file.name)
            return f"""🔍 CNN故障诊断结果
    📁 文件名: {os.path.basename(file.name)}
    🔎 预测故障类型: {result['预测故障类型']}
    🎯 置信度: {result['置信度']}
    🧠 模型: 1D-CNN（训练自CWRU数据集）
    """
        except Exception as e:
            return f"❌ 诊断失败: {str(e)}"

    def load_knowledge(self):
        """加载知识库"""
        try:
            results = db_manager.execute_query("""
                SELECT fault_type, symptom_description, possible_causes, solution
                FROM fault_knowledge 
                ORDER BY created_at DESC
                LIMIT 20
            """)

            if results:
                return pd.DataFrame(results)
            else:
                return pd.DataFrame(columns=['fault_type', 'symptom_description', 'possible_causes', 'solution'])

        except Exception as e:
            print(f"加载知识库失败: {e}")
            return pd.DataFrame(columns=['fault_type', 'symptom_description', 'possible_causes', 'solution'])

    def get_performance_stats(self):
        """获取性能统计"""
        avg_response_time = self.total_response_time / max(self.query_count, 1)

        stats = f"""📊 性能统计报告
统计时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

📈 查询统计:
• 总查询次数: {self.query_count}
• 总响应时间: {self.total_response_time:.2f}s
• 平均响应时间: {avg_response_time:.2f}s

🎯 优化效果:
• 模型加载: 一次性
• 向量计算: 预计算
• 查询缓存: 已启用
• 相似度计算: 批量优化

💡 系统状态: {'🟢 运行正常' if self.query_count > 0 else '🟡 等待查询'}
"""
        return stats


def main():
    """启动优化版应用"""
    print("=" * 50)
    print("🚀 启动优化版故障诊断系统")
    print("=" * 50)

    app = OptimizedFaultDiagnosisApp()
    demo = app.create_optimized_interface()

    # 优化启动配置
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=True,
        inbrowser=True
    )


if __name__ == "__main__":
    main()