import yaml
import subprocess
from itertools import product

from lib.db import save_failed_experiment

# ベースとなる設定を読み込み
params = yaml.load(open("config.yaml"), Loader=yaml.FullLoader)

# 変更したいパラメータの組み合わせ
change_params = {
    "normalize_method": ["min-max", "z-score", "delete"],
    "n_sampling": [10, 20, 30, 40, 50, "all"],
    "clustering_method": ["dbscan", "kmeans"],
}

# 全ての組み合わせを生成
param_names = list(change_params.keys())
param_values = list(change_params.values())
combinations = list(product(*param_values))

print(f"総組み合わせ数: {len(combinations)}")
print("=" * 80)

# 各組み合わせに対して実行
for idx, combination in enumerate(combinations, 1):
    # パラメータを更新
    current_params = params.copy()
    for param_name, param_value in zip(param_names, combination):
        current_params[param_name] = param_value
    
    print(f"\n[{idx}/{len(combinations)}] 実行中:")
    for param_name, param_value in zip(param_names, combination):
        print(f"  {param_name}: {param_value}")
    print("-" * 80)
    
    # config.yamlに書き込み
    with open("config.yaml", "w") as f:
        yaml.dump(current_params, f, default_flow_style=False, allow_unicode=True)
    
    # main.pyを実行
    try:
        subprocess.run(["uv", "run", "main.py"], check=True)
        print(f"✓ [{idx}/{len(combinations)}] 完了\n")
    except subprocess.CalledProcessError as e:
        print(f"✗ [{idx}/{len(combinations)}] エラー: {e}\n")

        # 失敗した実験を DB に保存
        save_failed_experiment(
            config_dict=current_params,
            returncode=e.returncode,
            error_message=str(e),
        )
        continue

print("=" * 80)
print("全ての組み合わせの実行が完了しました")