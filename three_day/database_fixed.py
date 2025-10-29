# database_fixed.py
import pymysql
from pymysql import Error
import time
import logging

# 设置日志
logging.getLogger("pymysql").setLevel(logging.WARNING)


class FixedDatabaseManager:
    def __init__(self, host="localhost", user="root", password="NIUBI666!@#", database="fault_diagnosis"):
        self.host = host
        self.user = user
        self.password = password
        self.database = database
        self.connection = None

    def connect(self, max_retries=3):
        """建立数据库连接"""
        for attempt in range(max_retries):
            try:
                self.connection = pymysql.connect(
                    host=self.host,
                    user=self.user,
                    password=self.password,
                    database=self.database,
                    connect_timeout=10,
                    charset='utf8mb4',
                    autocommit=True  # 自动提交
                )
                print("✅ 数据库连接成功")
                return True

            except Error as e:
                print(f"❌ 连接尝试 {attempt + 1} 失败: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)

        return False

    def execute_query(self, query, params=None):
        """执行SQL查询"""
        if not self.connection or self.connection.open == False:
            if not self.connect():
                return None

        try:
            with self.connection.cursor() as cursor:
                cursor.execute(query, params or ())

                if query.strip().upper().startswith('SELECT'):
                    result = cursor.fetchall()
                    columns = [desc[0] for desc in cursor.description] if cursor.description else []
                    if columns:
                        return [dict(zip(columns, row)) for row in result]
                    else:
                        return []
                else:
                    self.connection.commit()
                    return cursor.rowcount

        except Error as e:
            print(f"❌ 查询执行错误: {e}")
            return None

    def test_connection(self):
        """测试连接是否正常"""
        try:
            result = self.execute_query("SELECT 1 as test_value")
            return result is not None and len(result) > 0 and result[0]['test_value'] == 1
        except:
            return False

    def close(self):
        """关闭连接"""
        try:
            if self.connection and self.connection.open:
                self.connection.close()
                print("🔌 数据库连接已关闭")
        except:
            pass


# 创建全局实例
db_manager = FixedDatabaseManager()