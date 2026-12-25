import swanlab

def run():
    run = swanlab.init(
        project="diy-llm-sft",              # 项目名
        experiment_name="qwen-sft-v2",      # 可读的实验名
        description="SFT 第一轮，对比不同学习率",
        mode="local",
        # 不向云端上传
        # swanlab watch ./swanlog
        # http://127.0.0.1:5092
        # swanlab sync ./swanlog/run-xxx
        logdir="./swanlog",    # 日志目录，默认就是 swanlog
        tags=["sft", "baseline"],
        config={
            "model": "Qwen2.5-Math-1.5B",
            "batch_size": 64,
            "learning_rate": 2e-5,
            "max_examples": 1000,
            "seed": 2026,
        },
    )

if __name__ == '__main__':
    run()
