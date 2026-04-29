import os
import time
import urllib.request
from huggingface_hub import snapshot_download

# ==========================================
# 1. 网络与环境配置
# ==========================================
# 强制走国内镜像源
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 【重要】：关闭底层加速库，恢复默认的带百分比、带网速的进度条！
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

# 【网络急救箱】：如果你们服务器必须走代理才能上网，请把下面两行的 # 号删掉，并填上你们真实的代理 IP 和端口！
# os.environ["http_proxy"] = "http://127.0.0.1:7890"
# os.environ["https_proxy"] = "http://127.0.0.1:7890"

# ==========================================
# 2. 检查网络连通性
# ==========================================
def check_network():
    print("正在测试与 hf-mirror.com 的网络连接...")
    try:
        urllib.request.urlopen("https://hf-mirror.com", timeout=5)
        print("✅ 网络通畅，可以连接到镜像站！\n")
    except Exception as e:
        print(f"❌ 警告：无法连接到 hf-mirror.com！(错误: {e})")
        print("这说明你当前的服务器网络是不通的。请检查：")
        print("1. 服务器是否欠费/断网？")
        print("2. 是否需要配置代理？(如果是，请修改脚本第16-17行的代理设置)")
        print("即将强行尝试下载，但大概率会失败...\n")
        time.sleep(3)

# ==========================================
# 3. 定义下载任务与重试逻辑
# ==========================================
MODELS_TO_DOWNLOAD = [
    {
        "repo_id": "Qwen/Qwen2.5-14B-Instruct-1M",
        "local_dir": "/shared/models/Qwen"
    },
    {
        "repo_id": "gradientai/Llama-3-8B-Instruct-Gradient-1048k",
        "local_dir": "/shared/models/llama"
    }
]

def download_with_retry(repo_id, local_dir):
    print(f"==========================================")
    print(f"🚀 正在下载: {repo_id}")
    print(f"📂 存储路径: {local_dir}")
    print(f"==========================================")
    
    while True:
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir,
                resume_download=True,          # 断点续传
                local_dir_use_symlinks=False   # 直接下载实体文件
            )
            print(f"\n✅ {repo_id} 下载完成！\n")
            break  # 成功则跳出循环
            
        except Exception as e:
            err_msg = str(e)
            if "timed out" in err_msg.lower():
                print(f"\n❌ 致命网络错误：连接超时 (Connection timed out)。")
                print("服务器网络彻底被墙或断开，脚本将在 10 秒后重试...")
                time.sleep(10)
            else:
                print(f"\n⚠️ 发生异常: {err_msg[:100]}...")
                print("⏳ 3秒后自动重试...")
                time.sleep(3)

if __name__ == "__main__":
    check_network()
    for model in MODELS_TO_DOWNLOAD:
        download_with_retry(model["repo_id"], model["local_dir"])
    print("\n🎉 全部任务执行完毕！")