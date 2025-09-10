import json

def calculate_pool(rank_file, pool_size, shots_count):
    with open(rank_file, 'r') as f:
        ranks = json.load(f)

    sum_rank = {}
    calculate_process = {}

    for a in ranks:
        for k, similarity_info in enumerate(a['rank']):
            b_index = similarity_info['paragraph_index']

            # 初始化 b_index 的 sum_rank 和 calculate_process
            if b_index not in sum_rank:
                sum_rank[b_index] = 0
                calculate_process[b_index] = []

            # 累加计算规则，仅针对 rank 字典中的匹配段落（训练数据点）
            if k < shots_count:  # 使用 shots_count 来确定前几名
                sum_rank[b_index] += 1
                calculate_process[b_index].append("1")
            elif shots_count <= k < pool_size:
                sum_rank[b_index] += 1 / (k - (shots_count - 2))
                calculate_process[b_index].append(f"1/{k - (shots_count - 2)}")
            # k >= pool_size: do nothing

    # Generate pool_json
    pool_json = [
        {
            "paragraph_index": i,
            "sum_rank": sum_rank[i],
            "calculate_process": " + ".join(calculate_process[i])
        }
        for i in sum_rank
    ]

    return pool_json

# Example usage
pool_size = 12  # Set your desired pool size in uncertainty sampling stage(Stage3)
shots_count = 3  # Set your desired shots count
pool_json = calculate_pool('CSD_dataset/SFTLLMs_phase_2_rank_cleaned.json', pool_size, shots_count)

# Save the output
with open(f'CSD_dataset/SFTLLMs_phase_2_pool_construction.json', 'w') as f:
    json.dump(pool_json, f, indent=4)
